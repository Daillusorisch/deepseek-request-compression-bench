# 测试方法论与统计口径说明（METHODOLOGY）

本文档说明 `deepseek-request-compression-bench` 的数据采集口径、DeepSeek Harness 线协议重建规则、字节级差分验证、单位规范、去重与极限载荷构造以及已知边界条件。

## 1. 数据来源、单位规范与过滤口径

- **样本来源与溯源**：样本来自单一重度开发者两台独立开发主机（匿名标识：`workstation-windows`、`dev-linux`），总计扫描 256 个独立会话目录，命中 198 个 DeepSeek 会话（含 113 个 Subagent），还原 **58,640 次**有效 API 请求。公开工件 [data/merged_summary.json](../data/merged_summary.json) 与 [data/e2e_network_bench.json](../data/e2e_network_bench.json) 均记录了生成代码版本 `git_commit: "a4bcfe3"`。
- **单位规范**：文件和载荷体积采用二进制单位 `KiB`（`1,024 B`）、`MiB`（`1,024² B`）、`GiB`（`1,024³ B`）；网络传输速率与公网带宽采用十进制单位 `Mbps`（`10⁶ bit/s`）、`Gbps`（`10⁹ bit/s`）、`MB/s`（`10⁶ B/s`），避免二进制体积与十进制速率混算产生约 5%–7% 偏差。
- **单机可审计与合并边界**：`data/merged_summary.json` 生成时使用 `--strip-merge-state` 剥离大体积中间直方图，但顶层保留 `source_summaries` 列表记录各节点聚合指标，供第三方直接核验分主机统计。两机合并为各自单机目录去重后的聚合汇总，`merge_reports()` 不执行跨主机 session UUID 去重；合并 `extreme_suite` 时保留条目最完整的压测集并在 `measured_on` 字段标注测量节点。
- **全量覆盖 Subagent 与版本去重**：纳入全部 `delegationDepth = 0`（主会话，31,895 次）与 `delegationDepth >= 1`（Subagent，26,745 次，45.6%）请求；同一会话目录存在 `v0 / v3 / v4` 多文件时仅解析最高版本。
- **分叉继承前缀去重与完整性审计**：对 `isSeeded = true` 会话，定位最后一个 `session/end-seed`（`data.inherited = true`）的序列号 `cutoff_seq`，`seq <= cutoff_seq` 仅用于回放上下文不计入有效请求（共剔除 40,126 次继承步骤）；若截断日志缺失该事件则发出 `UserWarning` 并计入 `overview.missing_seed_cutoff_sessions`（本次实测为 `0`）。无法解析的 JSONL 坏行计入 `overview.bad_jsonl_lines`（本次实测为 `0`）。
- **多提供商模型别名 Step 级过滤**：规则配置于 `config/model_aliases.json`（由单元测试强制校验与 `ModelFilter.DEFAULT_CONFIG_DICT` 一致，`exclude` 优先于 `include`），纳入 DeepSeek V4.1-Flash、V4-Flash、V4-Pro 与 `deepseek-flash` 及多提供商别名，排除 GLM 别名 `stealth/ox-alpha` 等非目标模型（共剔除 845 次）。
- **编码密度合并口径**：单主机内取全部 `prompt_tokens >= 2,000` 步骤的中位数（`workstation-windows = 3.3937`，`dev-linux = 3.5010`）；多主机合并时按各主机有效请求数做加权平均（字段名 `request_weighted_mean_of_host_medians = 3.4943`）。

## 2. DeepSeek Harness 真实线协议重建与差分测试

本项目对齐 `@deepseek-ai/dsh-llm-deepseek` 的 `serialize()` 实现，并通过自动化差分测试验证：

1. **Surface 状态回放**：完整执行 `surfaceOp = "append"` 与 `surfaceOp = {"op": "replace", "startSeq": s, "endSeq": e}`（并及时清理被替换旧消息释放内存），还原每一步发出前的历史消息。
2. **模型级 `systemPromptUpdate` 区分**：对齐官方 `DEFAULT_MODELS` 目录，`deepseek-flash`（及 V4/V4.1 Flash 系列）启用 `in-history` 系统更新；`deepseek-v4-pro` 未启用该选项，历史中的后续 `system` 消息直接覆盖顶层 `system` 字段。
3. **消息与工具结构**：按规则合并相邻 `user` / `tool` 消息并将 `tool_result` 块前置，解析 `tool_use.input` 为 JSON 对象，校验 `replayState.blocks` 长度与类型后保留同模型 `thinking.signature`，保留 `developer` 的 `tool_addition` / `tool_removal`，采用等价于 Node.js `JSON.stringify(body)` 的紧凑 UTF-8 编码。
4. **Node ↔ Python 字节级差分测试**：[dsh-e2e-bench/test/differential.test.mjs](../dsh-e2e-bench/test/differential.test.mjs) 将同一套多轮 fixture 同时输入官方 `@deepseek-ai/dsh-llm-deepseek` 与 Python `build_dsh_request_body_from_parts`，对 `deepseek-flash` 与 `deepseek-v4-pro` 均断言 `Buffer.compare === 0`。
5. **已知保真边界**：对于日志中的图片附件引用，官方协议会在每个 Files API `image` 块前插入 `requestImageHandleText` 文本块；离线重建使用脱敏占位 `[image attachment file_x]` 复现该双块结构且避免泄漏本地路径，且不在缺失 `file_id` 时回退内联 Base64；离线重建也不因历史日志异常中断抛错。

## 3. 31 级密集压缩与单核 C 库 CPU 基线

- **全量统计**：对全部 `58,640` 次请求逐一测量 `gzip`（1 / 3 / 6）与 `zstd`（-1 / 1 / 3 / 6 / 9）的精确字节数。
- **31 级扫描**：在 6 个真实分桶锚点及 `700K / 1M / 2M / 5M` 极限载荷上测试 `gzip 1..9` 与 `zstd -5..19`，记录底层的 `zlib` 与 Python 3.14 `compression.zstd`（原生 `libzstd`）耗时以及同载荷 `utf8` 解码、`json.loads` 耗时，并在 [data/dense_levels.csv](../data/dense_levels.csv) 中用 `measured_on` 列标明每行测量主机（前 5 个真实锚点测于 `workstation-windows`，`700K+` 与 4 个极限场景测于 `dev-linux`）。
- **重档采样说明**：对 `zstd >= 15`（`>= 1 MiB`）与 `gzip >= 8`（`>= 4 MiB`）的压缩侧采用单次无热身计时以避免极长等待；服务端解压侧仍统一执行带热身的多轮中位数测量。
- **跨栈解析对比边界**：Python `json.loads` 显著慢于 V8 `JSON.parse` 或 C/Rust/simdjson，因此报告中以绝对毫秒数为主，同时并列给出相对 Python `json.loads` 与 Node.js V8 `JSON.parse` 两套比值。
- **离线公式边界**：`compressor.estimate_upload_times` 仅作为不含 TCP 拥塞/TLS 封装/RTT 的理论带宽下界，实际端到端延迟以第 5 节真实网络栈实测为准。

## 4. 极限上下文（700K / 1M / 2M / 5M）去重构造原则

1. **跨会话交互单元级 SHA-256 去重**：从不同会话最深快照抽取交互单元按 SHA-256 去重，拼接至 `target_tokens × 3.4943 B/tok`，四档极限载荷均满足 `pool_covered_target = true`（`exchanges_unique / exchanges_total = 100.0%`）。该指标由语料池去重构造保证，代表零整段复制，但跨编程会话共有的 JSON 键名与代码词汇仍自然存在。
2. **64 KiB 独立分块下界**：将每份极限载荷切分为互不共享字典的 64 KiB 独立块分别压缩求和，验证零跨 64 KiB 远距离引用下 `zstd:3` 仍可缩减 `68.07%–69.42%`（`gzip:6` 为 `70.26%–71.75%`）。
3. **多步流量模拟边界**：`simulate_agentic_session_upload` 按峰值压缩率线性外推 100/200 步累计压缩后体积，因会话早期短上下文压缩率略低于峰值，该离线流量估算对前段轮次略有乐观偏差。

## 5. 真实 DeepSeek Harness 网络栈与服务端 OS CPU 实测（`dsh-e2e-bench/`）

1. **官方客户端与异步压缩插件**：直接依赖 `@deepseek-ai/cordis`、`@deepseek-ai/dsh-llm`、`@deepseek-ai/dsh-llm-deepseek` 与 `@deepseek-ai/dsh-llm-deepseek-api-key`（`0.2.2-rc.5`），通过标准 `Cordis Service` 插件（`src/plugin-request-compression.mjs`）调用异步 `node:zlib`（libuv 线程池）压缩请求体。
2. **Suite A（独立进程 TLS 1.3 服务端 5 轮并发稳态 OS CPU）**：服务端以 `--expose-gc` 运行于独立进程（每次 `/__reset` 前主动 GC），强制 `TLSv1.3 / TLS_AES_256_GCM_SHA384`，采用单次原生 C 解压（`gunzipSync` / `zstdDecompressSync`）后执行 UTF-8 解码与 `JSON.parse()`。客户端以 4 并发异步流驱动 5 轮全档位交错采样（每轮 8–16 请求），通过 `process.cpuUsage()` 报告 5 轮聚合中位数、IQR 与同轮配对净增。
3. **Suite B（校准后的 Layer-4 TCP 限速/RTT 代理，全档 `n = 5`）**：`src/tcp-shaper-proxy.mjs` 工作于 TCP 层不终结 TLS，采用浮点虚拟发包时钟、随 BDP 伸缩的背压水位 `max(256 KiB, 4 × rate × (oneWay + 30ms))` 与下游 `drain` 背压控制。全部 6 档载荷 × 5 档网络 × 4 档编码共 120 组条件均执行 **`repeats = 5`** 次独立测量，由 `src/export-e2e-csv.mjs` 确定性导出 [data/e2e_network_summary.csv](../data/e2e_network_summary.csv)（含 `repeats`、P25/P75/IQR 与极值）。
4. **不含推理端到端耗时与 TTFT 合成**：实测 `measured_dsh_net_ttft_ms` 涵盖客户端序列化与异步压缩、TLS/TCP 传输、服务端解压与 JSON 解析及客户端首 chunk 解码（因此称“不含推理的端到端请求耗时”）。叠加推理 TTFT 锚点取三档透明灵敏度参考：`277 ms`（DeepInfer ~98K P50）、`459 ms`（DeepInfer ~98K P90）与 `1,000 ms`（700K–5M 保守参考）。
5. **多步工作流等待时间核算**：会话级 P50（78 步 / `27.80 MiB`）按 `100K` 单步中位差值 × 78 核算；会话级 P90（642 步 / `664.90 MiB`）保守按 `250K` 单步差值 × 642 核算；100/200 步线性增长至 700K–5M 按 6 档实测锚点分段线性积分。

## 6. 隐私与脱敏保障

- 所有公开发布的 `data/*.json` 与 `data/*.csv` 仅保留脱敏数值聚合与基准耗时；
- `export-dsh-inputs` 会在终端打印显式未脱敏警告，仅供本地 `/tmp` 临时压测并在结束后删除，绝不入库；
- `tests/test_privacy.py` 对全仓库所有文本文件执行通用正则与可选黑名单审计，并对 `data/*.json` 执行递归键名审计，禁止任何原始消息键名或 `_internal_*` 字段入库。
