# 测试方法论与统计口径说明（METHODOLOGY）

本文档说明 `deepseek-request-compression-bench` 的数据采集口径、DeepSeek Harness 线协议重建规则、去重方法、密集压缩基准方法以及 700K / 1M / 2M / 5M 极限上下文构造原则，确保所有统计数字可复现、可审计、无水分。

## 1. 数据来源与过滤口径

- **样本来源**：双节点真实生产开发环境的 DeepSeek Harness (`dsh`) 会话日志（脱敏标识：`workstation-windows`、`dev-linux`），总计扫描 251 个独立会话目录，命中 194 个 DeepSeek 会话（含 111 个 Subagent 会话），还原 **58,513 次**有效 API 请求。
- **全量覆盖 Subagent**：纳入全部 `delegationDepth = 0`（主会话，31,826 次请求）与 `delegationDepth >= 1`（Subagent，26,687 次请求，占 45.6%）的 API 调用。
- **多版本日志去重**：同一会话目录若存在 `session.jsonl.zstd`（v0）、`session.v3.jsonl.zstd`（v3）与 `session.v4.jsonl.zstd`（v4）并存（格式升级遗留），严格只解析最高版本文件，避免重复计入。
- **分叉会话继承前缀去重**：对于 `isSeeded = true` 的分叉/派生会话，定位日志中最后一个 `type = "session/end-seed"` 且 `data.inherited = true` 的序列号 `cutoff_seq`：
  - `seq <= cutoff_seq` 的历史事件**仅用于回放上下文 `surface`**；
  - **不计为**本会话新发出的 API 请求（本次实测共精准剔除 40,126 次分叉继承步骤）。
- **多提供商模型别名 Step 级过滤**：规则配置于 `config/model_aliases.json`（`exclude` 优先级高于 `include`）：
  - 纳入：DeepSeek V4.1-Flash、V4-Flash、V4-Pro 与 `deepseek-flash` 及其多提供商别名（如 `opendesign/deepseek-v4.1-flash`、`mistral/deepseek-v4-1-flash-1017`、`wkbd/deepseek-v4-flash`、`deepseek/deepseek-v4-pro`、`deepseek/deepseek-flash` 等）；
  - 排除：`stealth/ox-alpha`（GLM 别名）及其他非 DeepSeek 模型（共剔除 805 次非目标请求）。

## 2. DeepSeek Harness 真实线协议重建

不同于简化的 OpenAI Chat Completions 估算，本项目严格对齐 `@deepseek-ai/dsh-llm-deepseek` 的 `serialize()` 实现：

1. **Surface 状态回放**：完整执行 `surfaceOp = "append"` 与 `surfaceOp = {"op": "replace", "startSeq": s, "endSeq": e}`（包含系统提示词更新、上下文 Compaction 摘要替换与 Tool Result 裁剪），还原每一步发出前模型实际可见的历史消息。
2. **DeepSeek Messages API JSON 结构**：构造 `/v1/messages` 请求体，包含 `model`、`stream`、`messages`、`max_tokens`、`thinking`、`output_config`、`system`、`tools`（`input_schema`）；按线协议规则合并相邻 `user` / `tool` 消息并将 `tool_result` 块前置，解析 `tool_use.input` 为 JSON 对象，并保留 `thinking` 推理链与 `developer` 的 `tool_addition` / `tool_removal`。
3. **紧凑 UTF-8 编码**：使用 `json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")`，与 Node.js `JSON.stringify(body)` 发往 API 的实际字节流一致（无多余空格、不把中文转义为 `\uXXXX`）。
4. **编码密度校验**：在 58,513 次真实请求中，中位数线协议编码密度为 **3.50 bytes/token**（精确加权中位数 `3.4951`）。

## 3. 密集压缩等级与服务端 CPU 基准设计

- **100% 全量无抽样统计**：对全部 58,513 次真实请求逐一测量 `gzip`（level 1 / 3 / 6）与 `zstd`（level -1 / 1 / 3 / 6 / 9）的精确压缩字节数，避免抽样误差。
- **31 级密集扫描与服务端 CPU 流水线对照**：在 6 个真实上下文分桶锚点（`<32K` 至真实 `700K+` 峰值 `792,517 tokens / 2.53 MB`）及 4 个极限场景（`700K / 1M / 2M / 5M`）上，完整测量：
  - `gzip` 全部 9 档：`1, 2, 3, 4, 5, 6, 7, 8, 9`；
  - `zstd` 密集 22 档：`-5, -3, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19`；
  - 同载荷必经基线：**UTF-8 解码**（`raw.decode("utf-8")`）与 **JSON 解析**（Python C 扩展 `json.loads(raw)`）；
  - 解压调用直接走底层 C 库：`zlib.decompress(buf, 16 + MAX_WBITS)` 与 Python 3.14 标准库 `compression.zstd.decompress(buf)`（底层为原生 `libzstd`），带热身并取多次运行中位数消除抖动。
- **注意（保守性说明）**：
  - 生产网关若采用 `zlib-ng` / `libdeflate` / `Intel ISA-L`，`gzip` 解压吞吐还可进一步提升约 1.5×–2×；
  - 服务端 JSON 解析与后续 Tokenizer（BPE）、鉴权、路由、KV Cache 查找和 GPU Prefill 相比，Python `json.loads` 仅反映单步基础反序列化成本。

## 4. 极限上下文（700K / 1M / 2M / 5M）防失真构造原则

若将同一段 300K 文本复制多次凑到 1M/5M，LZ77 与 zstd 的长距离匹配会人为抬高压缩比。为杜绝此偏差，本项目采取三项硬约束：

1. **跨会话 SHA-256 严格去重语料池**：从不同真实会话的最深快照抽取交互单元（user / assistant+tool_result 完整配对），按内容 SHA-256 去重后拼接至目标线协议字节数（`target_tokens × 3.4951 bytes/token`）。本次 `700K / 1M / 2M / 5M` 四档测试的 **去重率（`unique_exchange_ratio`）均为 `100.0%`**（零重复片段）。
2. **真实生产 700K+ 锚点交叉验证**：真实日志中已存在 `792,517 tokens`（`2.53 MB`）的单次生产请求，可直接与构造的 `700K`（`2.34 MB`）相互印证（`zstd:3` 降幅分别为 `70.92%` 与 `75.08%`，处于一致区间）。
3. **64KB 独立分块保守下界**：额外将每份 700K–5M 请求体切分为互不共享词典的 64KB 独立块分别压缩求和，证明**即便完全消除跨 64KB 远距离冗余**，`zstd:3` 仍稳定节省 **68.1%–69.4%** 带宽，`gzip:6` 仍稳定节省 **70.3%–71.8%** 带宽。

## 5. 真实 DeepSeek Harness 网络栈与服务端 OS CPU 实测方法（`dsh-e2e-bench/`）

为补齐离线进程内 C 库基准与真实线上网络栈之间的最后一公里差距，仓库额外引入了基于官方 npm 包的端到端真实网络栈压测工程（`dsh-e2e-bench/`）：

1. **真实官方客户端栈**：直接依赖 `@deepseek-ai/cordis`、`@deepseek-ai/dsh-llm`、`@deepseek-ai/dsh-llm-deepseek` 与 `@deepseek-ai/dsh-llm-deepseek-api-key`（`0.2.2-rc.5`），通过标准 `Cordis Service` 插件（`src/plugin-request-compression.mjs`）无侵入拦截 `DeepSeekAdapter` 发出的 `/messages` POST 请求，并调用 Node.js 原生 `node:zlib` 完成 `gzip` / `zstd` 压缩与 `Content-Encoding` 注入。
2. **独立 OS 进程 TLS 1.3 服务端与真实 OS CPU 测量**：服务端运行在独立的操作系统子进程中，使用纯 `node:crypto` 运行时生成的临时 ECDSA P-256 证书强制协商 `TLSv1.3 / TLS_AES_256_GCM_SHA384`。接收加密报文后采用原生单次 C 解压（`gunzipSync` / `zstdDecompressSync`，避免 Node.js 默认 16KB `Transform` 流反复跨 libuv 线程池引入额外调度噪声），随后执行真实 `JSON.parse()` 并返回标准 DeepSeek Messages SSE 事件流。每批次通过 `/__metrics` 读取 Linux `process.cpuUsage()`（`user + system` 微秒），直接测得包含 **内核 TCP recv + OpenSSL TLS 1.3 解密 + 解压 + JSON 解析 + SSE 写回** 的真实服务端 OS 总 CPU。
3. **Layer-4 真实 TCP 密文限速与 RTT 代理**：代理工作在纯 TCP 层，**绝不终结 TLS**；对客户端发出的真实 TLS 1.3 密文按 16KB 块做令牌桶限速、双程 RTT 传播延迟与 `socket.pause()/resume()` 内核背压，在非 root 权限的 Linux 环境下稳定复现 5 / 10 / 20 / 50 / 100 Mbps 上行与 10–60 ms RTT。
4. **精准端到端 TTFT 合成口径**：真实总 TTFT = 实测 `dsh` 端到端网络栈耗时（从 `ctx.llm.stream()` 发包到官方 `translate(parseSse())` 产出首个 token chunk） + 服务端推理 TTFT。推理 TTFT 取三档公开/保守对照：**DeepSeek 官方 DeepInfer 公布的 DeepSeek-V4.1-Flash P50 = `277 ms`**、**P90 = `459 ms`**（~98K 平均输入、~97.2% Prefix Cache 命中），以及 **`1,000 ms`**（1M–5M 重载保守参考）。

## 6. 隐私与脱敏保障

- 所有公开发布的 `data/*.json` 与 `data/*.csv` 仅保留数值统计、分桶聚合、压缩比与耗时；
- 原始日志在各自宿主机本地只读扫描，绝不入库；
- 仓库内置 `tests/test_privacy.py`，自动拦截任何本地用户路径、会话 UUID v4、API Key 以及原始消息键名。
