"""
demo.py — 离线 Trace 对比演示脚本（无需真实 API Key）

演示 4 个核心生产级 Harness 场景：
1. 超大工具输出 Offload 落盘 + 保留证据指针（对比原始字符数 vs 上下文保留字符数）；
2. 连续相同报错死循环检测 + 费用预算熔断；
3. 模拟外部写操作（开票）后断电崩溃 -> resume() 恢复并命中幂等账本（保证只开票 1 次）；
4. 长对话自动触发 Compaction 压缩，显著降低回放 Token。
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from context import ContextManager, estimate_tokens
from loop import AgentHarness, LLMResponse
from store import SessionStore
from tools import ToolExecutor, create_ecommerce_demo_tools


class ScriptedMockLLM:
    """可编程的离线模拟大模型，用于稳定复现各种生产边界场景。"""

    def __init__(self, handler) -> None:
        self.handler = handler
        self.calls = 0

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        self.calls += 1
        return self.handler(self.calls, messages, tools)


def demo_1_offload(work_dir: Path) -> None:
    print("\n=== [场景 1] 超大工具输出 Offload + 证据指针 ===")
    store = SessionStore(work_dir / "demo1.db")
    state: dict[str, Any] = {}
    executor = ToolExecutor(store, work_dir / "offload", max_inline_chars=1200)
    for spec in create_ecommerce_demo_tools(state):
        executor.register(spec)

    def llm_fn(call_idx: int, messages: list[dict[str, Any]], _tools):
        if call_idx == 1:
            return LLMResponse(
                tool_calls=[{"id": "call_big_1", "name": "query_store_orders", "args": {"shop_id": "SHOP-088", "large_report": True}}],
                input_tokens=120,
                output_tokens=30,
                cost_usd=0.0002,
            )
        tool_msg = json.loads(messages[-1]["content"])
        return LLMResponse(
            content=f"已汇总 SHOP-088 报表，原始大小 {tool_msg['total_chars']} 字符，完整证据已存至 {tool_msg['evidence_path']}。",
            input_tokens=450,
            output_tokens=40,
            cost_usd=0.0004,
        )

    harness = AgentHarness(ScriptedMockLLM(llm_fn), store, executor, ContextManager())
    trace = harness.run("s_offload", "拉取 SHOP-088 大批量未开票订单报表")
    ev = trace.tool_events[0]["result"]
    inline_chars = len(trace.tool_events[0]["content"])
    print(f"状态: {trace.status} | 步数: {trace.steps} | 原始字符: {ev['total_chars']} -> 入上下文字符: {inline_chars}")
    print(f"证据指针: {ev['evidence_path']} (文件存在={Path(ev['evidence_path']).exists()})")
    print(f"最终回复: {trace.final_answer}")
    store.close()


def demo_2_loop_and_budget(work_dir: Path) -> None:
    print("\n=== [场景 2] 连续报错死循环检测 & 费用预算熔断 ===")
    store = SessionStore(work_dir / "demo2.db")
    state = {"force_erp_error": True}
    executor = ToolExecutor(store, work_dir / "offload")
    for spec in create_ecommerce_demo_tools(state):
        executor.register(spec)

    def loop_llm(call_idx: int, _messages, _tools):
        return LLMResponse(
            tool_calls=[{"id": f"call_erp_{call_idx}", "name": "sync_erp_inventory", "args": {"sku": "SKU-999"}}],
            input_tokens=150,
            output_tokens=20,
            cost_usd=0.001,
        )

    harness = AgentHarness(ScriptedMockLLM(loop_llm), store, executor, ContextManager(), max_repeat_failures=3)
    t_loop = harness.run("s_loop", "把 SKU-999 同步到聚水潭")
    print(f"[死循环熔断] status={t_loop.status}, reason={t_loop.stop_reason}, steps={t_loop.steps}")

    def expensive_llm(call_idx: int, _messages, _tools):
        return LLMResponse(
            tool_calls=[{"id": f"call_q_{call_idx}", "name": "query_store_orders", "args": {"shop_id": "SHOP-001"}}],
            input_tokens=8000,
            output_tokens=2000,
            cost_usd=0.06,
        )

    harness_budget = AgentHarness(ScriptedMockLLM(expensive_llm), store, executor, ContextManager(), max_cost_usd=0.05)
    t_budget = harness_budget.run("s_budget", "查询订单")
    print(f"[费用预算熔断] status={t_budget.status}, reason={t_budget.stop_reason}, cost=${t_budget.total_cost_usd:.4f}")
    store.close()


def demo_3_crash_and_idempotent_resume(work_dir: Path) -> None:
    print("\n=== [场景 3] 写操作后崩溃 -> 重启恢复幂等去重 ===")
    db_path = work_dir / "demo3.db"
    store = SessionStore(db_path)
    state: dict[str, Any] = {"invoices_issued": 0}
    executor = ToolExecutor(store, work_dir / "offload")
    for spec in create_ecommerce_demo_tools(state):
        executor.register(spec)

    def invoice_llm(call_idx: int, messages: list[dict[str, Any]], _tools):
        # 第一轮发起开票；重启恢复后（已有 tool_result）直接输出确认结论
        has_tool_result = any(m.get("role") == "tool" for m in messages)
        if not has_tool_result:
            return LLMResponse(
                tool_calls=[{"id": "call_inv_1", "name": "issue_invoice", "args": {"order_id": "ORD-1001"}}],
                input_tokens=180,
                output_tokens=30,
                cost_usd=0.0002,
            )
        return LLMResponse(content="ORD-1001 发票已确认开具（幂等账本已防重）。", input_tokens=220, output_tokens=25, cost_usd=0.0002)

    harness = AgentHarness(ScriptedMockLLM(invoice_llm), store, executor, ContextManager())
    try:
        harness.run("s_crash", "给 ORD-1001 开具发票", crash_after_write_tool=True)
    except RuntimeError as exc:
        print(f"捕获模拟崩溃: {exc}")

    print(f"崩溃后巡检未释放占位会话: {store.list_suspended()}")
    resumed = harness.resume("s_crash")
    dedup = resumed.tool_events[0]["result"].get("deduplicated", False)
    print(f"恢复后状态: {resumed.status} | 命中幂等去重(deduplicated): {dedup} | 实际开票次数: {state['invoices_issued']}")
    print(f"最终回复: {resumed.final_answer}")
    store.close()


def demo_4_compaction(work_dir: Path) -> None:
    print("\n=== [场景 4] 长上下文自动 Compaction 压缩 ===")
    store = SessionStore(work_dir / "demo4.db")
    state: dict[str, Any] = {}
    executor = ToolExecutor(store, work_dir / "offload")
    for spec in create_ecommerce_demo_tools(state):
        executor.register(spec)

    # 预先写入多轮长历史，逼近 ContextManager 上限
    for i in range(6):
        store.append_event("s_compact", "user", {"content": f"第{i+1}轮：核对店铺 SHOP-{i:03d} 的结算明细。" + ("详情数据 " * 35)})
        store.append_event("s_compact", "assistant", {"content": f"已核对 SHOP-{i:03d}，账期无误。" + ("记录摘要 " * 35), "tool_calls": []})

    before_tokens = estimate_tokens(store.replay_messages("s_compact"))

    def final_llm(_idx: int, _messages, _tools):
        return LLMResponse(content="已完成上下文压缩并给出最终总结。", input_tokens=300, output_tokens=20, cost_usd=0.0003)

    ctx_mgr = ContextManager(max_tokens=1600, reserve_tokens=400, keep_recent=2)
    harness = AgentHarness(ScriptedMockLLM(final_llm), store, executor, ctx_mgr)
    trace = harness.run("s_compact", "请给出最终核对总结")
    after_tokens = estimate_tokens(store.replay_messages("s_compact"))
    print(f"压缩触发次数: {trace.compacted_count} | 压缩前估算 Token: {before_tokens} -> 压缩后回放 Token: {after_tokens}")
    store.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        demo_1_offload(root)
        demo_2_loop_and_budget(root)
        demo_3_crash_and_idempotent_resume(root)
        demo_4_compaction(root)
