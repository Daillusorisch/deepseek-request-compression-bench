# 测试方法论与统计口径说明（METHODOLOGY）

本文档说明 `deepseek-request-compression-bench` 的数据采集口径、DeepSeek Harness 线协议重建规则、去重方法、密集压缩基准、校准后的真实网络栈基准及已知边界条件，确保所有统计数字可复现、可审计、口径透明。

## 1. 数据来源与过滤口径

- **样本来源**：单一重度开发者双节点真实开发环境的 DeepSeek Harness (`dsh`) 会话日志（脱敏标识：`workstation-windows`、`dev-linux`），总计扫描 251 个独立会话目录，命中 194 个 DeepSeek 会话（含 111 个 Subagent 会话），还原 **58,513 次**有效 API 请求。其中单次最长会话（17,065 步 / 15.22 GB）贡献了 29.16% 的请求与 30.21% 的字节，因此整体分布偏向重度 Agentic 工作负载，但所有长度分桶（`<32K` 至 `700K+`）均稳定呈现 66.9%–75.1% 的压缩降幅。
- **全量覆盖 Subagent**：纳入全部 `delegationDepth = 0`（主会话，31,826 次请求）与 `delegationDepth >= 1`（Subagent，26,687 次请求，占 45.6%）的 API 调用。
- **多版本日志去重**：同一会话目录若存在 `session.jsonl.zstd`（v0）、`session.v3.jsonl.zstd`（v3）与 `session.v4.jsonl.zstd`（v4）并存（格式升级遗留），严格只解析最高版本文件，避免重复计入。
- **分叉会话继承前缀去重**：对于 `isSeeded = true` 的分叉/派生会话，定位日志中最后一个 `type = "session/end-seed"` 且 `data.inherited = true` 的序列号 `cutoff_seq`：
  - `seq <= cutoff_seq` 的历史事件**仅用于回放上下文 `surface`**；
  - **不计为**本会话新发出的 API 请求（本次实测共精准剔除 40,126 次分叉继承步骤）。
- **多提供商模型别名 Step 级过滤**：规则配置于 `config/model_aliases.json`（`exclude` 优先级高于 `include`）：
  - 纳入：DeepSeek V4.1-Flash、V4-Flash、V4-Pro 与 `deepseek-flash` 及其多提供商别名（如 `opendesign/deepseek-v4.1-flash`、`mistral/deepseek-v4-1-flash-1017`、`wkbd/deepseek-v4-flash`、`deepseek/deepseek-v4-pro`、`deepseek/deepseek-flash` 等）；
  - 排除：`stealth/ox-alpha`（GLM 别名）及其他非 DeepSeek 模型（共剔除 805 次非目标请求）。
- **多机合并与单机明细披露边界**：为保持公开工件精简且零冗余，`data/merged_summary.json` 生成时使用了 `--strip-merge-state` 剥离中间直方图与单机合并态（因此 `README.md` 3.1 节的按主机分表数字来自合并前的单机脱敏汇总，公开仓库仅发布合并后的 `merged_summary.json`，第三方无法从合并态中反推单机分表）。同时 `merge_reports()` 在合并多主机 `extreme_suite` 时保留条目最完整的压测结果并在 `measured_on` 中记录实际测量节点。

## 2. DeepSeek Harness 真实线协议重建

不同于简化的 OpenAI Chat Completions 估算，本项目严格对齐 `@deepseek-ai/dsh-llm-deepseek` 的 `serialize()` 实现：

1. **Surface 状态回放**：完整执行 `surfaceOp = "append"` 与 `surfaceOp = {"op": "replace", "startSeq": s, "endSeq": e}`（包含系统提示词更新、上下文 Compaction 摘要替换与 Tool Result 裁剪），还原每一步发出前模型实际可见的历史消息。
2. **DeepSeek Messages API JSON 结构**：构造 `/v1/messages` 请求体，包含 `model`、`stream`、`messages`、`max_tokens`、`thinking`、`output_config`、`system`、`tools`（`input_schema`）；按线协议规则合并相邻 `user` / `tool` 消息并将 `tool_result` 块前置，解析 `tool_use.input` 为 JSON 对象，并保留 `thinking` 推理链（含对齐官方 `validateReplay()` 长度与类型校验后的 `signature`）与 `developer` 的 `tool_addition` / `tool_removal`。对于 Files API 图片引用，对齐官方 `@deepseek-ai/dsh-llm-deepseek` 在 `image` 块之前附带 `requestImageHandleText` 文本句柄的双块结构，使用脱敏占位 `[image attachment file_x]` 避免泄漏本地图片绝对路径。
3. **紧凑 UTF-8 编码**：使用 `json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")`，与 Node.js `JSON.stringify(body)` 发往 API 的实际字节流一致（无多余空格、不把中文转义为 `\uXXXX`）。
4. **编码密度校验**：在 58,513 次真实请求中，中位数线协议编码密度为 **3.50 bytes/token**（精确加权中位数 `3.4951`）。

## 3. 密集压缩等级与服务端纯解压 CPU 基准设计

- **100% 全量无抽样统计**：对全部 58,513 次真实请求逐一测量 `gzip`（level 1 / 3 / 6）与 `zstd`（level -1 / 1 / 3 / 6 / 9）的精确压缩字节数，避免抽样误差。
- **31 级密集扫描与连续满载 C 库基线**：在 6 个真实上下文分桶锚点（`<32K` 至真实 `700K+` 峰值 `792,517 tokens / 2.53 MB`）及 4 个极限场景（`700K / 1M / 2M / 5M`）上，完整测量：
  - `gzip` 全部 9 档：`1, 2, 3, 4, 5, 6, 7, 8, 9`；
  - `zstd` 密集 22 档：`-5, -3, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19`；
  - 同载荷必经基线：**UTF-8 解码**（`raw.decode("utf-8")`）与 **JSON 解析**（Python C 扩展 `json.loads(raw)`）；
  - 解压调用直接走底层 C 库：`zlib.decompress(buf, 16 + MAX_WBITS)` 与 Python 3.14 标准库 `compression.zstd.decompress(buf)`（底层为原生 `libzstd`），在连续满载循环中带热身并取中位数，保持 CPU 频率恒定、消除空闲降频噪声。
- **保守性说明**：
  - 生产网关若采用 `zlib-ng` / `libdeflate` / `Intel ISA-L`，`gzip` 解压吞吐通常可进一步提升约 1.5×–2×；
  - 服务端除 JSON 解析外还需执行 Tokenizer（BPE）、鉴权、路由、KV Cache 查找与 GPU Prefill，Python `json.loads` 仅反映单步基础反序列化基线；
  - 离线理论传输时间公式（`compressor.estimate_upload_times`）仅反映理想带宽下界（不含 TCP 拥塞/慢启动、TLS 记录封装与 RTT），实际端到端延迟以第 5 节真实网络栈实测为准。

## 4. 极限上下文（700K / 1M / 2M / 5M）防失真构造原则

若将同一段 300K 文本复制多次凑到 1M/5M，LZ77 与 zstd 的长距离匹配会人为抬高压缩比。为杜绝此偏差，本项目采取三项硬约束：

1. **跨会话交互单元级 SHA-256 严格去重**：从不同真实会话的最深快照抽取交互单元（user / assistant+tool_result 完整配对），按交互单元内容 SHA-256 去重后拼接至目标线协议字节数（`target_tokens × 3.4951 bytes/token`）。本次 `700K / 1M / 2M / 5M` 四档测试的 **交互单元去重率（`unique_exchange_ratio`）均为 `100.0%`**（零整段重复，同时自然保留跨真实编程任务共有的 JSON 键名、编程语言词汇与工具格式特征）。
2. **真实生产 700K+ 锚点交叉验证**：真实日志中已存在 `792,517 tokens`（`2.53 MB`）的单次生产请求，可直接与构造的 `700K`（`2.34 MB`）相互印证（`zstd:3` 降幅分别为 `70.92%` 与 `75.08%`，处于一致区间）。
3. **64KB 独立分块保守下界**：额外将每份 700K–5M 请求体切分为互不共享词典的 64KB 独立块分别压缩求和，证明**即便完全消除跨 64KB 远距离冗余**，`zstd:3` 仍稳定节省 **68.1%–69.4%** 带宽，`gzip:6` 仍稳定节省 **70.3%–71.8%** 带宽。

## 5. 真实 DeepSeek Harness 网络栈与服务端 OS CPU 实测方法（`dsh-e2e-bench/`）

为验证官方客户端真实网络栈、TLS 1.3 与限速链路下的端到端行为，仓库引入了基于官方 npm 包的端到端基准工程（`dsh-e2e-bench/`）：

1. **真实官方客户端栈**：直接依赖 `@deepseek-ai/cordis`、`@deepseek-ai/dsh-llm`、`@deepseek-ai/dsh-llm-deepseek` 与 `@deepseek-ai/dsh-llm-deepseek-api-key`（`0.2.2-rc.5`），通过标准 `Cordis Service` 插件（`src/plugin-request-compression.mjs`）无侵入拦截 `DeepSeekAdapter` 发出的 `/messages` POST 请求，并调用 Node.js 原生异步 `node:zlib`（libuv 线程池 `gzip` / `zstdCompress`）完成压缩与 `Content-Encoding` 注入。
2. **独立 OS 进程 TLS 1.3 服务端与 5 轮交错并发稳态 OS CPU 测量**：服务端以 `--expose-gc` 运行于独立操作系统子进程（批次复位 `/__reset` 时主动回收前序批次堆内存，消除跨批次 V8 GC 漂移），使用纯 `node:crypto` 运行时生成的临时 ECDSA P-256 证书强制协商 `TLSv1.3 / TLS_AES_256_GCM_SHA384`。接收加密报文后采用原生单次 C 解压（`gunzipSync` / `zstdDecompressSync`），随后分别计时 `rawBuf.toString("utf8")` 与 `JSON.parse()` 并返回标准 DeepSeek Messages SSE 事件流。Suite A 以 **4 并发异步客户端流**保持服务端持续活跃（消除单线程客户端压缩停顿导致的 Linux CPU P-state 降频），并对全部 12 档编码执行 **5 轮交错采样**（每档 40–80 次真实请求），计算各档总 OS CPU（`process.cpuUsage()`）中位数、P25/P75、IQR 与同轮配对净增中位数/IQR，并拆解出 `decompress`、`utf8`、`json.parse` 与 `TLS+TCP+HTTP 残余` 四部分。
   - **架构差异说明**：Node.js 残余项既含 OpenSSL TLS 1.3 解密与内核 TCP 收包，也含 `TLSSocket` JS 回调与 V8 堆回收行为，因此原生 C/Rust/Envoy 网关的残余抵消比例会随实现不同而变化；生产稳态算力预算应以第 3 节纯单核 `libzstd` 上界为准。
3. **校准后的 Layer-4 真实 TCP 密文限速与 RTT 代理**：`src/tcp-shaper-proxy.mjs` 工作在纯 TCP 层，**绝不终结 TLS**；采用精确浮点虚拟发包时钟（消除 1ms 定时器量化漂移）与按 BDP 动态伸缩的背压高水位 `max(256 KB, 4 × rate × (oneWay + 30ms))`，在非 root 权限的 Linux 环境下稳定复现 5 / 10 / 20 / 50 / 100 Mbps 上行与 10–60 ms RTT（实测未压缩全栈耗时与理论带宽+RTT 之比在 5–50 Mbps 全部收敛于 `1.009×–1.112×`，100 Mbps 收敛于 `1.125×–1.199×`）。代理在持久 Keep-Alive TLS 1.3 连接上测量稳态带宽与 RTT，未引入随机丢包或首次 TLS 握手延迟。
4. **透明端到端 TTFT 合成口径**：真实总 TTFT = 实测 `dsh` 端到端网络栈耗时（从 `ctx.llm.stream()` 发包到官方 `translate(parseSse())` 产出首个 token chunk） + 服务端推理 TTFT。单步绝对节省毫秒数完全独立于推理假设；相对降幅并列给出三档透明锚点：
   - **DeepSeek 官方 DeepInfer 公布的 DeepSeek-V4.1-Flash P50 = `277 ms`** 与 **P90 = `459 ms`**（~98K 平均输入、~97.2% 缓存命中；对 700K–5M 仅作极高缓存命中下界参考）；
   - **`1,000 ms`**（700K–5M 长上下文重载保守参考）。
5. **多步工作流等待节省核算口径**：
   - 会话级 P50（83 步、累计 28.04 MB、均包 346 KB）按 `100K` 实测单步节省 × 83 步核算，避免混用请求级中位包（875 KB）造成高估；
   - 会话级 P90（642 步、累计 664.90 MB、均包 1,061 KB）保守按 `250K`（868 KB）实测单步节省 × 642 步核算；
   - 100 / 200 步线性增长至 700K / 1M / 2M / 5M 场景，按 `0 → 100K → 250K → 700K → 1M → 2M → 5M` 全部 6 档实测锚点做分段线性积分求和。

## 6. 隐私与脱敏保障

- 所有公开发布的 `data/*.json` 与 `data/*.csv` 仅保留数值统计、分桶聚合、压缩比与耗时；
- 原始日志在各自宿主机本地只读扫描，用于真实 E2E 的临时去重输入仅置于 `/tmp` 并在基准结束后立即清除，绝不入库；
- 仓库内置 `tests/test_privacy.py`，自动拦截任何本地用户路径、会话 UUID v4、API Key 以及原始消息键名，并支持通过 `PRIVACY_DENYLIST` 环境变量附加本地自定义黑名单校验。
