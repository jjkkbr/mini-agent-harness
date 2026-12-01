# Mini Agent Harness（Python 4 文件轻量实现）

面向电商业务场景的自研 Agent 运行时底座（100% Python 3.10 标准库，零第三方依赖），完整覆盖 **Agent Loop、Tool Executor、事件溯源与崩溃幂等恢复、上下文预算与压缩** 四大核心工程能力。

## 文件结构

- [store.py](store.py)：SQLite 持久化层（`sessions` WAL 占位锁、`events` 事件溯源回放、`tool_ledger` 写工具 `PENDING -> COMMITTED` 幂等账本）。
- [context.py](context.py)：Token 估算、上下文预算检查与结构化压缩检查点（Compaction），并保护 `assistant(tool_calls) -> tool` 消息边界不被拆散。
- [tools.py](tools.py)：OpenAI 兼容工具 Schema 注册、超大输出自动 Offload 落盘（保留 `evidence_path` 证据指针）、写工具幂等去重、人工审批门控（HITL）。
- [loop.py](loop.py)：Agent 控制主循环、最大步数/费用预算/连续重复报错死循环熔断、`resume()` 崩溃恢复与次数上限保护、标准库 `OpenAICompatibleLLM` 客户端。
- [demo.py](demo.py)：4 个核心边界场景的离线 Trace 演示。
- [run_deepseek.py](run_deepseek.py)：真实 DeepSeek API 联调脚本（演示 Tool Calling + Offload + HITL 人工审批）。
- [test_harness.py](test_harness.py)：8 项自动化回归测试（`unittest`）。

## 运行流程

```mermaid
flowchart LR
    U[用户输入 / resume 恢复] --> C[Claim 写前占位 & 结算未完工具]
    C --> M{检查 Token 预算}
    M -->|超水位| K[Compaction 摘要压缩]
    M -->|正常| L[调用 LLM]
    K --> L
    L --> B{预算 / 无工具调用?}
    B -->|超费用| SB[熔断 stopped_budget]
    B -->|无 tool_calls| END[Release 占位 & 正常结束]
    B -->|有 tool_calls| T[ToolExecutor: 审批 / 幂等 / 执行 / Offload]
    T -->|需审批| W[挂起 waiting_approval]
    T -->|连续失败超限| SL[熔断 stopped_loop]
    T -->|完成| M
```

## 实测验证结果

1. **自动化回归测试**：`8/8` 项全通过（`unittest`）。
2. **离线 4 场景边界验证（`demo.py`）**：
   - **超大输出 Offload**：`5513` 字符报表自动落盘，入上下文压至 `874` 字符并附 `evidence_path` 证据指针。
   - **死循环与预算熔断**：连续 3 次同参数报错在第 `3` 步触发 `stopped_loop`；超出预算上限触发 `stopped_budget`。
   - **写操作崩溃恢复幂等**：外部开票后模拟崩溃，`list_suspended()` 检出未释放占位会话，`resume()` 命中幂等账本（`deduplicated=True`），实际开票保持 `1` 次。
   - **自动 Compaction**：长历史触发结构化压缩后，回放估算 Token 从 `3000` 降至 `553`。
3. **真实 DeepSeek（`deepseek-chat`）联调实测**：
   - 混合任务下自动触发大报表 Offload（`5,513` 字符写入本地文件并正确引用 `evidence_path`）与写操作 HITL 审批挂起，人工批准后恢复开具 `INV-0001-ORD-1001`；
   - 只读查询任务严格仅调只读工具，2 步自然停止（`1174` Token / `$0.00067` / 实际开票 `0` 次）。

## 本地运行命令

```powershell
# 运行 8 项自动化回归测试
& "D:\ShadowBot\shadowbot-6.3.39\python310\python.exe" -m unittest discover -s C:\Users\demo\.gemini\antigravity\scratch\mini-agent-harness -v

# 运行 4 个场景的离线 Trace 对比演示
& "D:\ShadowBot\shadowbot-6.3.39\python310\python.exe" C:\Users\demo\.gemini\antigravity\scratch\mini-agent-harness\demo.py

# 接真实 DeepSeek API 联调
$env:DEEPSEEK_API_KEY = "sk-你的密钥"
& "D:\ShadowBot\shadowbot-6.3.39\python310\python.exe" C:\Users\demo\.gemini\antigravity\scratch\mini-agent-harness\run_deepseek.py
```
