r"""
run_deepseek.py — 真实 DeepSeek API 运行脚本（体验 Tool Calling + Offload + HITL 人工审批）

使用前在 PowerShell 设置环境变量即可：
    $env:DEEPSEEK_API_KEY = "sk-你的DeepSeek密钥"
    & "D:\ShadowBot\shadowbot-6.3.39\python310\python.exe" C:\Users\demo\.gemini\antigravity\scratch\mini-agent-harness\run_deepseek.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

from context import ContextManager
from loop import AgentHarness, OpenAICompatibleLLM
from store import SessionStore
from tools import ToolExecutor, create_ecommerce_demo_tools


def main() -> int:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        print("未检测到环境变量 DEEPSEEK_API_KEY。")
        print("请先在 PowerShell 中运行以下两条命令：")
        print('  $env:DEEPSEEK_API_KEY = "sk-你的密钥"')
        print(
            '  & "D:\\ShadowBot\\shadowbot-6.3.39\\python310\\python.exe" '
            + str(Path(__file__).resolve())
        )
        return 1

    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    model = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
    prompt = (
        " ".join(sys.argv[1:]).strip()
        or "帮我查一下 SHOP-088 的大批量未开票订单报表（large_report=true），顺便帮我给 ORD-1001 开具电子发票。"
    )

    root = Path(__file__).resolve().parent / "runs"
    store = SessionStore(root / "deepseek_demo.db")
    state: dict[str, Any] = {"invoices_issued": 0, "require_invoice_approval": True}
    tools = ToolExecutor(store, root / "offload", max_inline_chars=1200)
    for spec in create_ecommerce_demo_tools(state):
        tools.register(spec)

    llm = OpenAICompatibleLLM(api_key=api_key, base_url=base_url, model=model)
    harness = AgentHarness(
        llm=llm,
        store=store,
        tools=tools,
        context_mgr=ContextManager(max_tokens=16000, reserve_tokens=2000, keep_recent=6),
        max_steps=8,
        max_cost_usd=0.20,
    )

    session_id = f"deepseek_{int(time.time())}"
    print(f"=== 启动真实 DeepSeek 运行 (model={model}, session={session_id}) ===")
    print(f"用户问题: {prompt}\n")

    trace = harness.run(session_id, prompt)
    while trace.status == "waiting_approval":
        pending = harness._find_unsettled_tool_calls(session_id)
        print("[HITL 人工审批门控触发] 模型请求执行以下写操作：")
        for tc in pending:
            print(f"  - call_id={tc['id']} | tool={tc['name']} | args={tc.get('args')}")
        answer = input("是否批准执行以上写操作? [y/N]: ").strip().lower()
        if answer not in ("y", "yes"):
            print("已拒绝写操作，本次会话保持挂起状态。")
            store.close()
            return 0
        approved_ids = {tc["id"] for tc in pending}
        trace = harness.resume(session_id, approved_calls=approved_ids)

    print("\n=== 运行 Trace 汇总 ===")
    print(f"状态: {trace.status} | 停止原因: {trace.stop_reason} | 步数: {trace.steps}")
    print(f"累计 Token: {trace.total_tokens} | 估算费用: ${trace.total_cost_usd:.5f} | 实际开票次数: {state['invoices_issued']}")
    for idx, ev in enumerate(trace.tool_events, 1):
        res = ev.get("result", {})
        extra = f" -> evidence_path={res['evidence_path']}" if res.get("offloaded") else ""
        print(f"  工具#{idx}: {ev['name']} (ok={res.get('ok')}){extra}")
    print(f"\n模型最终回复:\n{trace.final_answer}")
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
