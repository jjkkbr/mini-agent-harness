"""
loop.py — Agent 主循环与运行调度引擎（Agent Loop / 熔断控制 / 崩溃恢复 / OpenAI 兼容客户端）

核心职责：
1. 控制循环：多轮调用 LLM 与工具，直到模型输出最终答案或命中停止条件；
2. 工程熔断：最大步数（max_steps）、费用预算（max_cost_usd）、相同错误重复死循环检测（max_repeat_failures）；
3. 崩溃恢复：resume() 扫描未完成工具调用并通过幂等账本结算，防重复副作用，且限制最大恢复次数防崩溃循环。
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from context import ContextManager
from store import SessionStore
from tools import ToolExecutor


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class LLMClient(Protocol):
    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse: ...


class OpenAICompatibleLLM:
    """零第三方依赖的 OpenAI 兼容客户端（可直接对接 DeepSeek / Qwen / OpenAI）。"""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        price_per_1k_input: float = 0.0005,
        price_per_1k_output: float = 0.001,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.price_in = price_per_1k_input
        self.price_out = price_per_1k_output

    @staticmethod
    def _format_messages_for_api(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """将内部事件回放消息转换为 OpenAI / DeepSeek Chat Completions 标准协议格式。"""
        formatted: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            if role == "assistant" and msg.get("tool_calls"):
                wire_calls = []
                for tc in msg["tool_calls"]:
                    if "function" in tc:
                        wire_calls.append(tc)
                    else:
                        wire_calls.append(
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": json.dumps(tc.get("args", {}), ensure_ascii=False),
                                },
                            }
                        )
                content = msg.get("content")
                formatted.append(
                    {
                        "role": "assistant",
                        "content": content if content else None,
                        "tool_calls": wire_calls,
                    }
                )
            elif role == "tool":
                formatted.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg["tool_call_id"],
                        "content": str(msg.get("content", "")),
                    }
                )
            else:
                formatted.append({"role": role, "content": msg.get("content", "")})
        return formatted

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._format_messages_for_api(messages),
        }
        if tools:
            payload["tools"] = tools

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM API HTTP {exc.code}: {detail}") from exc

        choice = data["choices"][0]["message"]
        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        cost = (in_tok / 1000.0) * self.price_in + (out_tok / 1000.0) * self.price_out

        parsed_calls: list[dict[str, Any]] = []
        for tc in choice.get("tool_calls") or []:
            raw_args = tc["function"].get("arguments") or "{}"
            parsed_calls.append(
                {
                    "id": tc["id"],
                    "name": tc["function"]["name"],
                    "args": json.loads(raw_args) if isinstance(raw_args, str) else raw_args,
                }
            )
        return LLMResponse(
            content=choice.get("content") or "",
            tool_calls=parsed_calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
        )


@dataclass
class RunTrace:
    session_id: str
    status: str
    steps: int
    total_tokens: int
    total_cost_usd: float
    final_answer: str = ""
    stop_reason: str = ""
    compacted_count: int = 0
    tool_events: list[dict[str, Any]] = field(default_factory=list)


DEFAULT_SYSTEM_PROMPT = (
    "你是电商运营与财务助理。只基于工具返回的数据作答；"
    "若工具输出已被 Offload 到本地文件，请明确引用 evidence_path 证据路径。"
)


class AgentHarness:
    """围绕大模型构建的工程调度外壳（Harness）。"""

    def __init__(
        self,
        llm: LLMClient,
        store: SessionStore,
        tools: ToolExecutor,
        context_mgr: ContextManager,
        max_steps: int = 8,
        max_cost_usd: float = 0.05,
        max_repeat_failures: int = 3,
        max_resume_attempts: int = 3,
    ) -> None:
        self.llm = llm
        self.store = store
        self.tools = tools
        self.context_mgr = context_mgr
        self.max_steps = max_steps
        self.max_cost_usd = max_cost_usd
        self.max_repeat_failures = max_repeat_failures
        self.max_resume_attempts = max_resume_attempts

    def _find_unsettled_tool_calls(self, session_id: str) -> list[dict[str, Any]]:
        """查找已写入 assistant(tool_calls) 但尚未记录 tool_result 的未收尾调用。"""
        events = self.store.load_events(session_id)
        done_ids = {
            ev["payload"]["tool_call_id"]
            for ev in events
            if ev["event_type"] == "tool_result"
        }
        unsettled: list[dict[str, Any]] = []
        for ev in events:
            if ev["event_type"] == "assistant":
                for tc in ev["payload"].get("tool_calls") or []:
                    if tc["id"] not in done_ids:
                        unsettled.append(tc)
        return unsettled

    def _settle_unsettled(
        self,
        session_id: str,
        approved_calls: set[str],
        tool_events_log: list[dict[str, Any]],
    ) -> str | None:
        """
        恢复时先结算崩溃/挂起遗留的 tool_call：
        - 若写工具已 COMMITTED，则直接命中幂等账本缓存返回（deduplicated=True），绝不重复执行；
        - 若仍需人工审批，则返回 'waiting_approval'。
        """
        for tc in self._find_unsettled_tool_calls(session_id):
            result = self.tools.execute(
                session_id=session_id,
                tool_call_id=tc["id"],
                name=tc["name"],
                args=tc.get("args", {}),
                approved=tc["id"] in approved_calls,
            )
            if result.get("status") == "needs_approval":
                return "waiting_approval"
            payload = {
                "tool_call_id": tc["id"],
                "name": tc["name"],
                "content": json.dumps(result, ensure_ascii=False),
                "result": result,
            }
            self.store.append_event(session_id, "tool_result", payload)
            tool_events_log.append(payload)
        return None

    def _build_trace(
        self,
        session_id: str,
        status: str,
        steps: int,
        final_answer: str = "",
        stop_reason: str = "",
        compacted_count: int = 0,
        tool_events: list[dict[str, Any]] | None = None,
    ) -> RunTrace:
        sess = self.store.get_session(session_id) or {}
        return RunTrace(
            session_id=session_id,
            status=status,
            steps=steps,
            total_tokens=int(sess.get("total_tokens", 0)),
            total_cost_usd=float(sess.get("total_cost_usd", 0.0)),
            final_answer=final_answer,
            stop_reason=stop_reason,
            compacted_count=compacted_count,
            tool_events=tool_events or [],
        )

    def run(
        self,
        session_id: str,
        user_input: str | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        approved_calls: set[str] | None = None,
        crash_after_write_tool: bool = False,
    ) -> RunTrace:
        approved = approved_calls or set()
        self.store.ensure_session(session_id)
        self.store.claim(session_id)

        tool_events_log: list[dict[str, Any]] = []
        compacted_count = 0
        repeat_failures: dict[str, int] = {}

        # 若存在上次崩溃/审批挂起未收尾的工具调用，先通过幂等账本结算
        if self._find_unsettled_tool_calls(session_id):
            pause_status = self._settle_unsettled(session_id, approved, tool_events_log)
            if pause_status == "waiting_approval":
                return self._build_trace(session_id, "waiting_approval", 0, stop_reason="approval_required", tool_events=tool_events_log)

        if user_input is not None:
            self.store.append_event(session_id, "user", {"content": user_input})

        steps_done = 0
        for step in range(1, self.max_steps + 1):
            steps_done = step
            messages = self.store.replay_messages(session_id)

            # 1. 上下文预算检查与自动压缩
            if self.context_mgr.needs_compaction(messages):
                summary, kept = self.context_mgr.compact(messages)
                self.store.append_event(
                    session_id,
                    "compaction",
                    {"summary": summary, "kept_messages": kept},
                )
                compacted_count += 1
                messages = self.store.replay_messages(session_id)

            # 2. 调用大模型并累计预算
            prompt_messages = self.context_mgr.assemble(system_prompt, messages)
            resp = self.llm.chat(prompt_messages, self.tools.schemas())
            self.store.add_usage(session_id, resp.input_tokens + resp.output_tokens, resp.cost_usd)

            sess = self.store.get_session(session_id) or {}
            if float(sess.get("total_cost_usd", 0.0)) > self.max_cost_usd:
                self.store.append_event(
                    session_id,
                    "stopped",
                    {"reason": "budget_exceeded", "cost_usd": sess.get("total_cost_usd")},
                )
                self.store.release(session_id, "stopped_budget")
                return self._build_trace(
                    session_id,
                    status="stopped_budget",
                    steps=steps_done,
                    stop_reason="budget_exceeded",
                    compacted_count=compacted_count,
                    tool_events=tool_events_log,
                )

            # 3. 持久化模型输出事件
            self.store.append_event(
                session_id,
                "assistant",
                {"content": resp.content, "tool_calls": resp.tool_calls},
            )

            # 无工具调用 -> 正常结束本轮 Turn
            if not resp.tool_calls:
                self.store.release(session_id, "completed")
                return self._build_trace(
                    session_id,
                    status="completed",
                    steps=steps_done,
                    final_answer=resp.content,
                    stop_reason="natural_stop",
                    compacted_count=compacted_count,
                    tool_events=tool_events_log,
                )

            # 4. 逐个调度工具调用
            for tc in resp.tool_calls:
                tc_id = tc["id"]
                tc_name = tc["name"]
                tc_args = tc.get("args", {})
                result = self.tools.execute(
                    session_id=session_id,
                    tool_call_id=tc_id,
                    name=tc_name,
                    args=tc_args,
                    approved=tc_id in approved,
                )

                # 命中人工审批门控：保持 claim 挂起等待审批
                if result.get("status") == "needs_approval":
                    self.store.append_event(
                        session_id,
                        "approval_requested",
                        {"tool_call_id": tc_id, "name": tc_name, "args": tc_args},
                    )
                    return self._build_trace(
                        session_id,
                        status="waiting_approval",
                        steps=steps_done,
                        stop_reason="approval_required",
                        compacted_count=compacted_count,
                        tool_events=tool_events_log,
                    )

                # 演示/测试专用：模拟外部写操作已成功提交，但本地还没写 tool_result 就断电崩溃
                if crash_after_write_tool and result.get("ok") and tc_name == "issue_invoice":
                    raise RuntimeError("模拟进程崩溃：外部写接口已执行完毕，本地尚未写入 tool_result！")

                payload = {
                    "tool_call_id": tc_id,
                    "name": tc_name,
                    "content": json.dumps(result, ensure_ascii=False),
                    "result": result,
                }
                self.store.append_event(session_id, "tool_result", payload)
                tool_events_log.append(payload)

                # 5. 连续相同失败参数死循环检测
                fail_key = f"{tc_name}:{ToolExecutor.args_hash(tc_args)}"
                if not result.get("ok"):
                    repeat_failures[fail_key] = repeat_failures.get(fail_key, 0) + 1
                    if repeat_failures[fail_key] >= self.max_repeat_failures:
                        self.store.append_event(
                            session_id,
                            "stopped",
                            {"reason": "loop_detected", "tool": tc_name, "failures": repeat_failures[fail_key]},
                        )
                        self.store.release(session_id, "stopped_loop")
                        return self._build_trace(
                            session_id,
                            status="stopped_loop",
                            steps=steps_done,
                            stop_reason="loop_detected",
                            compacted_count=compacted_count,
                            tool_events=tool_events_log,
                        )
                else:
                    repeat_failures.pop(fail_key, None)

        # 6. 步数上限熔断
        self.store.append_event(session_id, "stopped", {"reason": "max_steps", "max_steps": self.max_steps})
        self.store.release(session_id, "stopped_max_steps")
        return self._build_trace(
            session_id,
            status="stopped_max_steps",
            steps=steps_done,
            stop_reason="max_steps",
            compacted_count=compacted_count,
            tool_events=tool_events_log,
        )

    def resume(
        self,
        session_id: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        approved_calls: set[str] | None = None,
    ) -> RunTrace:
        """重启后恢复未完成会话：带恢复次数上限保护与幂等结算。"""
        attempts = self.store.increment_resume(session_id)
        if attempts is None:
            raise ValueError(f"会话不存在: {session_id}")
        if attempts > self.max_resume_attempts:
            self.store.append_event(
                session_id,
                "stopped",
                {"reason": "resume_exhausted", "attempts": attempts},
            )
            self.store.release(session_id, "failed_resume_exhausted")
            return self._build_trace(session_id, status="failed_resume_exhausted", steps=0, stop_reason="resume_exhausted")

        # 若未挂起人工审批，再运行续跑；run() 内部会先结算未完成的 tool_call
        approved = approved_calls or set()
        tool_events_log: list[dict[str, Any]] = []
        if self._find_unsettled_tool_calls(session_id):
            pause_status = self._settle_unsettled(session_id, approved, tool_events_log)
            if pause_status == "waiting_approval":
                return self._build_trace(
                    session_id,
                    status="waiting_approval",
                    steps=0,
                    stop_reason="approval_required",
                    tool_events=tool_events_log,
                )

        self.store.append_event(
            session_id,
            "user",
            {"content": "系统提示：进程已恢复，请基于已有工具记录继续完成剩余工作，不要重复已完成操作。"},
        )
        trace = self.run(
            session_id=session_id,
            user_input=None,
            system_prompt=system_prompt,
            approved_calls=approved,
        )
        # 合并恢复阶段结算的工具事件方便观察 Trace
        trace.tool_events = tool_events_log + trace.tool_events
        return trace
