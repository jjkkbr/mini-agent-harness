"""
test_harness.py — Mini Agent Harness 自动化回归测试套件（基于标准库 unittest）
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from context import ContextManager, estimate_tokens
from loop import AgentHarness, LLMResponse, OpenAICompatibleLLM
from store import SessionStore
from tools import ToolExecutor, create_ecommerce_demo_tools


class ScriptedMockLLM:
    def __init__(self, fn) -> None:
        self.fn = fn
        self.calls = 0

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        self.calls += 1
        return self.fn(self.calls, messages, tools)


class MiniHarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = SessionStore(self.root / "test.db")
        self.state: dict[str, Any] = {"invoices_issued": 0}
        self.tools = ToolExecutor(self.store, self.root / "offload", max_inline_chars=1200)
        for spec in create_ecommerce_demo_tools(self.state):
            self.tools.register(spec)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_1_normal_read_tool_and_final_answer(self) -> None:
        def llm_fn(idx: int, _msgs, _tools):
            if idx == 1:
                return LLMResponse(
                    tool_calls=[{"id": "c1", "name": "query_store_orders", "args": {"shop_id": "SHOP-1"}}],
                    input_tokens=100,
                    output_tokens=20,
                    cost_usd=0.001,
                )
            return LLMResponse(content="查到 1 笔未开票订单 ORD-1001。", input_tokens=120, output_tokens=20, cost_usd=0.001)

        harness = AgentHarness(ScriptedMockLLM(llm_fn), self.store, self.tools, ContextManager())
        trace = harness.run("s1", "查一下 SHOP-1 订单")
        self.assertEqual(trace.status, "completed")
        self.assertEqual(trace.steps, 2)
        self.assertIn("ORD-1001", trace.final_answer)

    def test_2_large_tool_output_offload_creates_evidence_file(self) -> None:
        def llm_fn(idx: int, _msgs, _tools):
            if idx == 1:
                return LLMResponse(
                    tool_calls=[{"id": "c_big", "name": "query_store_orders", "args": {"shop_id": "SHOP-2", "large_report": True}}],
                    input_tokens=100,
                    output_tokens=20,
                    cost_usd=0.001,
                )
            return LLMResponse(content="报表已落盘。", input_tokens=100, output_tokens=15, cost_usd=0.001)

        harness = AgentHarness(ScriptedMockLLM(llm_fn), self.store, self.tools, ContextManager())
        trace = harness.run("s2", "导出大报表")
        res = trace.tool_events[0]["result"]
        self.assertTrue(res["offloaded"])
        self.assertGreater(res["total_chars"], 1200)
        evidence_path = Path(res["evidence_path"])
        self.assertTrue(evidence_path.exists())
        self.assertIn("ORD-00119", evidence_path.read_text(encoding="utf-8"))

    def test_3_consecutive_identical_failures_trigger_loop_fuse(self) -> None:
        self.state["force_erp_error"] = True

        def llm_fn(idx: int, _msgs, _tools):
            return LLMResponse(
                tool_calls=[{"id": f"c_{idx}", "name": "sync_erp_inventory", "args": {"sku": "SKU-X"}}],
                input_tokens=80,
                output_tokens=15,
                cost_usd=0.001,
            )

        harness = AgentHarness(ScriptedMockLLM(llm_fn), self.store, self.tools, ContextManager(), max_repeat_failures=3)
        trace = harness.run("s3", "同步 SKU-X")
        self.assertEqual(trace.status, "stopped_loop")
        self.assertEqual(trace.stop_reason, "loop_detected")
        self.assertEqual(trace.steps, 3)

    def test_4_budget_exceeded_triggers_stop(self) -> None:
        def llm_fn(_idx: int, _msgs, _tools):
            return LLMResponse(content="ok", input_tokens=5000, output_tokens=1000, cost_usd=0.08)

        harness = AgentHarness(ScriptedMockLLM(llm_fn), self.store, self.tools, ContextManager(), max_cost_usd=0.05)
        trace = harness.run("s4", "跑一个很贵的请求")
        self.assertEqual(trace.status, "stopped_budget")
        self.assertEqual(trace.stop_reason, "budget_exceeded")

    def test_5_crash_after_write_and_resume_is_idempotent(self) -> None:
        def llm_fn(_idx: int, msgs, _tools):
            if not any(m.get("role") == "tool" for m in msgs):
                return LLMResponse(
                    tool_calls=[{"id": "c_inv", "name": "issue_invoice", "args": {"order_id": "ORD-1001"}}],
                    input_tokens=100,
                    output_tokens=20,
                    cost_usd=0.001,
                )
            return LLMResponse(content="已完成开票，未重复执行。", input_tokens=120, output_tokens=20, cost_usd=0.001)

        harness = AgentHarness(ScriptedMockLLM(llm_fn), self.store, self.tools, ContextManager())
        with self.assertRaises(RuntimeError):
            harness.run("s5", "给 ORD-1001 开票", crash_after_write_tool=True)

        self.assertIn("s5", self.store.list_suspended())
        self.assertEqual(self.state["invoices_issued"], 1)

        resumed = harness.resume("s5")
        self.assertEqual(resumed.status, "completed")
        self.assertEqual(self.state["invoices_issued"], 1)
        self.assertTrue(resumed.tool_events[0]["result"].get("deduplicated"))
        self.assertNotIn("s5", self.store.list_suspended())

    def test_6_hitl_approval_gate_pauses_and_resumes(self) -> None:
        self.state["require_invoice_approval"] = True
        tools = ToolExecutor(self.store, self.root / "offload2")
        for spec in create_ecommerce_demo_tools(self.state):
            tools.register(spec)

        def llm_fn(_idx: int, msgs, _tools):
            if not any(m.get("role") == "tool" for m in msgs):
                return LLMResponse(
                    tool_calls=[{"id": "c_hitl", "name": "issue_invoice", "args": {"order_id": "ORD-2002"}}],
                    input_tokens=100,
                    output_tokens=20,
                    cost_usd=0.001,
                )
            return LLMResponse(content="人工审批通过，已开票 ORD-2002。", input_tokens=120, output_tokens=20, cost_usd=0.001)

        harness = AgentHarness(ScriptedMockLLM(llm_fn), self.store, tools, ContextManager())
        paused = harness.run("s6", "帮 ORD-2002 开票")
        self.assertEqual(paused.status, "waiting_approval")
        self.assertEqual(self.state["invoices_issued"], 0)

        resumed = harness.resume("s6", approved_calls={"c_hitl"})
        self.assertEqual(resumed.status, "completed")
        self.assertEqual(self.state["invoices_issued"], 1)

    def test_7_compaction_triggers_on_long_history(self) -> None:
        for i in range(6):
            self.store.append_event("s7", "user", {"content": f"问题 {i}: " + ("长文本 " * 40)})
            self.store.append_event("s7", "assistant", {"content": f"回复 {i}: " + ("分析内容 " * 40), "tool_calls": []})

        before = estimate_tokens(self.store.replay_messages("s7"))

        def llm_fn(_idx: int, _msgs, _tools):
            return LLMResponse(content="总结完成。", input_tokens=150, output_tokens=15, cost_usd=0.001)

        ctx = ContextManager(max_tokens=1500, reserve_tokens=400, keep_recent=2)
        harness = AgentHarness(ScriptedMockLLM(llm_fn), self.store, self.tools, ctx)
        trace = harness.run("s7", "汇总以上内容")
        after = estimate_tokens(self.store.replay_messages("s7"))

        self.assertEqual(trace.status, "completed")
        self.assertGreaterEqual(trace.compacted_count, 1)
        self.assertLess(after, before)

    def test_8_openai_wire_format_serializes_tool_calls(self) -> None:
        raw_messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "查单"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_1", "name": "query_store_orders", "args": {"shop_id": "SHOP-1"}}],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "query_store_orders",
                "content": '{"ok": true}',
            },
        ]
        wire = OpenAICompatibleLLM._format_messages_for_api(raw_messages)
        self.assertIsNone(wire[2]["content"])
        self.assertEqual(wire[2]["tool_calls"][0]["type"], "function")
        self.assertEqual(wire[2]["tool_calls"][0]["function"]["name"], "query_store_orders")
        self.assertIn('"shop_id": "SHOP-1"', wire[2]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(wire[3], {"role": "tool", "tool_call_id": "call_1", "content": '{"ok": true}'})


if __name__ == "__main__":
    unittest.main()
