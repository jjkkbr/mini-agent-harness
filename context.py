"""
context.py — 上下文组装、Token 预算估算与自动压缩（Compaction）

负责：
1. 估算当前会话消息占用的 Token 数量；
2. 当逼近模型窗口上限（max_tokens - reserve_tokens）时触发压缩；
3. 将早期历史总结为结构化检查点（Objective / Decisions / Work State / Evidence），
   同时完整保留最近几条原始消息（且保证不会把 assistant(tool_calls) 与它的 tool 结果拆散）。
"""

from __future__ import annotations

import json
import math
from typing import Any, Callable


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """
    轻量级 Token 估算器（无需第三方分词库）：
    中文与英文混合场景下，按 UTF-8 字节长度 / 2.2 粗略估算，并加上消息头开销。
    """
    total = 0
    for msg in messages:
        serialized = json.dumps(msg, ensure_ascii=False)
        total += math.ceil(len(serialized.encode("utf-8")) / 2.2) + 8
    return total


def default_summarizer(older_messages: list[dict[str, Any]]) -> str:
    """
    无外部模型时使用的确定性摘要生成函数（真实接入时可传入调用 LLM 的 summarizer）。
    提取关键目标、已调用工具和路径/订单等证据线索。
    """
    user_goals: list[str] = []
    tool_actions: list[str] = []
    evidence: list[str] = []

    for msg in older_messages:
        role = msg.get("role")
        content = str(msg.get("content") or "").strip()
        if role == "user" and content:
            user_goals.append(content[:120])
        elif role == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                tool_actions.append(f"{tc.get('name')}({json.dumps(tc.get('args', {}), ensure_ascii=False)})")
        elif role == "tool" and content:
            tool_actions.append(f"-> {msg.get('name')} 返回: {content[:100]}")
            if "evidence_path" in content:
                evidence.append(content[:160])

    lines = [
        "## Objective",
        f"- {user_goals[0]}" if user_goals else "- 继续完成当前用户任务",
        "",
        "## Work State",
    ]
    if tool_actions:
        lines.extend(f"- {act}" for act in tool_actions[-8:])
    else:
        lines.append("- 已完成前期多轮对话")
    lines.extend(["", "## Evidence"])
    if evidence:
        lines.extend(f"- {ev}" for ev in evidence[-4:])
    else:
        lines.append("- 无额外落盘证据文件")
    return "\n".join(lines)


class ContextManager:
    """管理上下文预算、组装与摘要压缩。"""

    def __init__(
        self,
        max_tokens: int = 3000,
        reserve_tokens: int = 600,
        keep_recent: int = 4,
    ) -> None:
        self.max_tokens = max_tokens
        self.reserve_tokens = reserve_tokens
        self.keep_recent = keep_recent

    @property
    def ceiling(self) -> int:
        return max(200, self.max_tokens - self.reserve_tokens)

    def needs_compaction(self, messages: list[dict[str, Any]]) -> bool:
        """只有消息数足够切分且估算 Token 超过安全水位时才压缩。"""
        if len(messages) <= self.keep_recent:
            return False
        return estimate_tokens(messages) >= self.ceiling

    def compact(
        self,
        messages: list[dict[str, Any]],
        summarizer: Callable[[list[dict[str, Any]]], str] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """
        将 messages 切分为 (older, recent)：
        - 对 older 生成结构化摘要；
        - 保证 recent 的起点不会是孤立的 role='tool' 消息（避免发给模型时协议报错）。
        """
        if len(messages) <= self.keep_recent:
            return "", list(messages)

        split_idx = len(messages) - self.keep_recent
        # 若切分点正好落在 tool 消息上，往前退到对应的 assistant(tool_calls) 处
        while split_idx > 0 and messages[split_idx].get("role") == "tool":
            split_idx -= 1

        if split_idx == 0:
            # 极端情况：整段都是单次工具调用链，保底只压缩最早一条之外的部分或直接总结前文
            split_idx = max(1, len(messages) - self.keep_recent)

        older = messages[:split_idx]
        recent = messages[split_idx:]
        fn = summarizer or default_summarizer
        summary = fn(older)
        return summary, recent

    def assemble(self, system_prompt: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """组装最终发送给模型的消息数组。"""
        return [{"role": "system", "content": system_prompt}, *messages]
