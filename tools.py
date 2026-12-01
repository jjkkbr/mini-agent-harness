"""
tools.py — 工具调度器（Schema 注册、超大输出 Offload 落盘、写工具幂等防重、人工审批门控）

核心机制：
1. 超大返回 Offload：结果超过阈值时写入本地文件，上下文仅保留头尾预览 + evidence_path 证据指针；
2. 写工具幂等账本：基于 session_id + tool_call_id + name + args 生成确定性幂等键，
   防止崩溃重启或重试时重复执行扣款/开票等外部副作用；
3. 人工审批（HITL）：敏感写工具未获批准时返回 needs_approval 状态挂起执行。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from store import SessionStore


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]
    is_write: bool = False
    requires_approval: bool = False


class ToolExecutor:
    """统一管理工作流工具注册、校验、幂等防重与结果 Offload。"""

    def __init__(
        self,
        store: SessionStore,
        offload_dir: str | Path,
        max_inline_chars: int = 1200,
    ) -> None:
        self.store = store
        self.offload_dir = Path(offload_dir)
        self.max_inline_chars = max_inline_chars
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def schemas(self) -> list[dict[str, Any]]:
        """导出 OpenAI Tool Calling 标准格式的 Schema 列表。"""
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self._tools.values()
        ]

    @staticmethod
    def args_hash(args: dict[str, Any]) -> str:
        canonical = json.dumps(args or {}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def make_idempotency_key(
        cls,
        session_id: str,
        tool_call_id: str,
        name: str,
        args: dict[str, Any],
    ) -> str:
        """确定性幂等键：确保同一会话内同一 tool_call 在崩溃恢复后命中同一条账本记录。"""
        raw = f"{session_id}:{tool_call_id}:{name}:{cls.args_hash(args)}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _maybe_offload(self, session_id: str, tool_call_id: str, result: dict[str, Any]) -> dict[str, Any]:
        """若工具输出过长，则完整落盘，只把头尾摘要与证据路径留在上下文中。"""
        serialized = json.dumps(result, ensure_ascii=False)
        if len(serialized) <= self.max_inline_chars:
            return result

        target_dir = self.offload_dir / session_id
        target_dir.mkdir(parents=True, exist_ok=True)
        safe_id = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in tool_call_id)
        evidence_path = target_dir / f"{safe_id}.txt"
        evidence_path.write_text(serialized, encoding="utf-8")

        return {
            "ok": result.get("ok", True),
            "offloaded": True,
            "total_chars": len(serialized),
            "evidence_path": str(evidence_path),
            "preview_head": serialized[:400],
            "preview_tail": serialized[-200:],
            "hint": "完整返回已落盘至 evidence_path，可按需分段读取或基于预览继续处理。",
        }

    def execute(
        self,
        session_id: str,
        tool_call_id: str,
        name: str,
        args: dict[str, Any],
        approved: bool = False,
    ) -> dict[str, Any]:
        spec = self._tools.get(name)
        if spec is None:
            return {"ok": False, "error": f"未知工具: {name}"}

        # 1. 人工审批拦截（HITL）
        if spec.requires_approval and not approved:
            return {
                "ok": False,
                "status": "needs_approval",
                "tool": name,
                "tool_call_id": tool_call_id,
                "args": args,
                "message": f"写操作工具 {name} 需要人工审批确认后方可执行。",
            }

        # 2. 写操作强制幂等检查（WAL + 本地去重账本）
        idem_key = self.make_idempotency_key(session_id, tool_call_id, name, args)
        if spec.is_write:
            existing = self.store.get_ledger(idem_key)
            if existing:
                if existing["status"] == "COMMITTED":
                    cached = dict(existing["output"] or {})
                    cached["deduplicated"] = True
                    return cached
                if existing["status"] == "PENDING":
                    return {
                        "ok": False,
                        "status": "needs_reconciliation",
                        "error": f"工具 {name} 上次执行处于 PENDING 未确认状态，请先调用查询接口对账后再决定是否重发。",
                    }
            self.store.mark_tool_pending(idem_key, session_id, name)

        # 3. 真正调用业务函数并捕获所有异常
        try:
            raw = spec.handler(args)
            result = raw if isinstance(raw, dict) else {"ok": True, "data": raw}
            if "ok" not in result:
                result["ok"] = True
        except Exception as exc:
            # 若写操作抛异常，保持或标记错误（实际生产可结合状态查询对账，这里返回明确错误供模型/人工判断）
            return {"ok": False, "error": str(exc)}

        # 4. 超大结果 Offload（先对输出做 Offload，再记账或缓存统一视图）
        final_result = self._maybe_offload(session_id, tool_call_id, result)
        if spec.is_write:
            self.store.mark_tool_committed(idem_key, final_result)
        return final_result


def create_ecommerce_demo_tools(state: dict[str, Any]) -> list[ToolSpec]:
    """
    构造贴合电商垂类业务的 3 个正交工具：
    - query_store_orders：只读查单（可模拟超大账单/订单日志返回触发 Offload）
    - issue_invoice：外部写操作——给订单开具发票（受幂等账本保护，可选人工审批）
    - sync_erp_inventory：模拟 ERP 同步（可开关强制报错，用于测试死循环熔断）
    """

    def handle_query_orders(args: dict[str, Any]) -> dict[str, Any]:
        shop_id = args.get("shop_id", "SHOP-001")
        large_report = bool(args.get("large_report", False))
        if large_report:
            rows = [
                f"ORD-{i:05d} | 店铺={shop_id} | 金额={(i % 9 + 1) * 39.9:.2f} | 状态=未开票"
                for i in range(1, 120)
            ]
            return {"ok": True, "shop_id": shop_id, "count": len(rows), "orders_text": "\n".join(rows)}
        return {
            "ok": True,
            "shop_id": shop_id,
            "orders": [
                {"order_id": "ORD-1001", "amount": 199.0, "invoiced": False},
                {"order_id": "ORD-1002", "amount": 88.5, "invoiced": True},
            ],
        }

    def handle_issue_invoice(args: dict[str, Any]) -> dict[str, Any]:
        order_id = str(args.get("order_id", ""))
        if not order_id:
            raise ValueError("缺少 order_id")
        state["invoices_issued"] = state.get("invoices_issued", 0) + 1
        invoice_no = f"INV-{state['invoices_issued']:04d}-{order_id}"
        state.setdefault("issued_orders", []).append(order_id)
        return {"ok": True, "order_id": order_id, "invoice_no": invoice_no}

    def handle_sync_erp(args: dict[str, Any]) -> dict[str, Any]:
        if state.get("force_erp_error"):
            raise ConnectionError("聚水潭接口 504 Timeout：上游库存服务无响应")
        return {"ok": True, "synced_sku": args.get("sku", "SKU-001")}

    return [
        ToolSpec(
            name="query_store_orders",
            description="只读查询指定店铺的订单与开票状态。",
            parameters={
                "type": "object",
                "properties": {
                    "shop_id": {"type": "string"},
                    "large_report": {"type": "boolean"},
                },
                "required": ["shop_id"],
            },
            handler=handle_query_orders,
            is_write=False,
        ),
        ToolSpec(
            name="issue_invoice",
            description="为指定未开票订单开具电子发票（外部写操作）。",
            parameters={
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
            handler=handle_issue_invoice,
            is_write=True,
            requires_approval=bool(state.get("require_invoice_approval", False)),
        ),
        ToolSpec(
            name="sync_erp_inventory",
            description="同步指定 SKU 库存至 ERP。",
            parameters={
                "type": "object",
                "properties": {"sku": {"type": "string"}},
                "required": ["sku"],
            },
            handler=handle_sync_erp,
            is_write=False,
        ),
    ]
