"""
store.py — 持久化层（SQLite 事件溯源 + 写前占位锁 Claim + 写工具幂等账本）

负责三件事：
1. Session 状态与 WAL 占位锁（claim / release）：进程崩溃时 claim 不会释放，重启可扫描恢复。
2. 事件溯源（events 表）：每一步的用户输入、模型输出、工具结果、压缩摘要按序追加写入，崩溃后重放还原上下文。
3. 工具幂等账本（tool_ledger 表）：写工具执行前先记 PENDING，完成后记 COMMITTED 并缓存结果，防止恢复重跑造成重复副作用。
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any


class SessionStore:
    """基于 SQLite 的轻量级会话与事件存储。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL DEFAULT 'idle',
                    claim_active INTEGER NOT NULL DEFAULT 0,
                    resume_count INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    total_cost_usd REAL NOT NULL DEFAULT 0.0,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_events_session_seq
                    ON events(session_id, seq);

                CREATE TABLE IF NOT EXISTS tool_ledger (
                    idempotency_key TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    output_json TEXT,
                    updated_at REAL NOT NULL
                );
                """
            )

    def close(self) -> None:
        self.conn.close()

    # ── Session 与 WAL 占位管理 ────────────────────────────────────

    def ensure_session(self, session_id: str) -> None:
        now = time.time()
        with self.conn:
            self.conn.execute(
                """
                INSERT OR IGNORE INTO sessions (session_id, status, claim_active, resume_count, total_tokens, total_cost_usd, updated_at)
                VALUES (?, 'idle', 0, 0, 0, 0.0, ?)
                """,
                (session_id, now),
            )

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return dict(row) if row else None

    def claim(self, session_id: str) -> None:
        """写前占位：标记任务正在执行。若进程崩溃，该标记会保留至重启。"""
        self.ensure_session(session_id)
        with self.conn:
            self.conn.execute(
                """
                UPDATE sessions
                SET status = 'running', claim_active = 1, updated_at = ?
                WHERE session_id = ?
                """,
                (time.time(), session_id),
            )

    def release(self, session_id: str, status: str = "completed") -> None:
        """释放占位并记录终态，同时清零恢复计数。"""
        with self.conn:
            self.conn.execute(
                """
                UPDATE sessions
                SET status = ?, claim_active = 0, resume_count = 0, updated_at = ?
                WHERE session_id = ?
                """,
                (status, time.time(), session_id),
            )

    def list_suspended(self) -> list[str]:
        """扫描所有因崩溃或中断而未释放占位的会话。"""
        rows = self.conn.execute(
            "SELECT session_id FROM sessions WHERE claim_active = 1 ORDER BY updated_at ASC"
        ).fetchall()
        return [str(r["session_id"]) for r in rows]

    def increment_resume(self, session_id: str) -> int | None:
        """持久化累加恢复次数，防止崩溃死循环。"""
        with self.conn:
            cur = self.conn.execute(
                """
                UPDATE sessions
                SET resume_count = resume_count + 1, updated_at = ?
                WHERE session_id = ?
                """,
                (time.time(), session_id),
            )
            if cur.rowcount == 0:
                return None
        row = self.conn.execute(
            "SELECT resume_count FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return int(row["resume_count"]) if row else None

    def add_usage(self, session_id: str, tokens: int, cost_usd: float) -> None:
        with self.conn:
            self.conn.execute(
                """
                UPDATE sessions
                SET total_tokens = total_tokens + ?,
                    total_cost_usd = total_cost_usd + ?,
                    updated_at = ?
                WHERE session_id = ?
                """,
                (tokens, cost_usd, time.time(), session_id),
            )

    # ── 事件溯源与上下文回放 ──────────────────────────────────────

    def append_event(self, session_id: str, event_type: str, payload: dict[str, Any]) -> int:
        """追加不可变事件，返回自增序号 seq。"""
        self.ensure_session(session_id)
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO events (session_id, event_type, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, event_type, json.dumps(payload, ensure_ascii=False), time.time()),
            )
            return int(cur.lastrowid)

    def load_events(self, session_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT seq, event_type, payload_json, created_at
            FROM events
            WHERE session_id = ?
            ORDER BY seq ASC
            """,
            (session_id,),
        ).fetchall()
        return [
            {
                "seq": int(r["seq"]),
                "event_type": str(r["event_type"]),
                "payload": json.loads(r["payload_json"]),
                "created_at": float(r["created_at"]),
            }
            for r in rows
        ]

    def replay_messages(self, session_id: str) -> list[dict[str, Any]]:
        """
        从事件流重建发给大模型的消息列表。
        若历史中存在 compaction 检查点，则从最近一次压缩摘要 + 保留原文开始往后回放。
        """
        events = self.load_events(session_id)
        messages: list[dict[str, Any]] = []
        for ev in events:
            et = ev["event_type"]
            p = ev["payload"]
            if et == "compaction":
                messages = [
                    {
                        "role": "user",
                        "content": f"[历史上下文压缩摘要]\n{p['summary']}",
                    }
                ]
                messages.extend(p.get("kept_messages", []))
            elif et == "user":
                messages.append({"role": "user", "content": p["content"]})
            elif et == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": p.get("content", "")}
                if p.get("tool_calls"):
                    msg["tool_calls"] = p["tool_calls"]
                messages.append(msg)
            elif et == "tool_result":
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": p["tool_call_id"],
                        "name": p["name"],
                        "content": p["content"],
                    }
                )
        return messages

    # ── 写工具幂等账本（WAL: PENDING -> COMMITTED）────────────────

    def get_ledger(self, idempotency_key: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM tool_ledger WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if not row:
            return None
        data = dict(row)
        data["output"] = json.loads(data["output_json"]) if data["output_json"] else None
        return data

    def mark_tool_pending(self, idempotency_key: str, session_id: str, tool_name: str) -> None:
        """发起外部写操作前先落盘 PENDING。"""
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO tool_ledger (idempotency_key, session_id, tool_name, status, output_json, updated_at)
                VALUES (?, ?, ?, 'PENDING', NULL, ?)
                ON CONFLICT(idempotency_key) DO UPDATE SET
                    status = 'PENDING',
                    updated_at = excluded.updated_at
                """,
                (idempotency_key, session_id, tool_name, time.time()),
            )

    def mark_tool_committed(self, idempotency_key: str, output: dict[str, Any]) -> None:
        """写操作成功后更新为 COMMITTED 并缓存输出结果。"""
        with self.conn:
            self.conn.execute(
                """
                UPDATE tool_ledger
                SET status = 'COMMITTED', output_json = ?, updated_at = ?
                WHERE idempotency_key = ?
                """,
                (json.dumps(output, ensure_ascii=False), time.time(), idempotency_key),
            )
