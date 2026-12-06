# deepseek-request-compression-bench

基于真实 **DeepSeek Harness (`dsh`)** 会话日志的 HTTP 请求体压缩（`gzip` / `zstd`）带宽收益与服务端 CPU 开销可复现基准仓库。

本项目严格按 `@deepseek-ai/dsh-llm-deepseek` 的 **DeepSeek Messages API** 线协议构造真实请求体（完整覆盖主会话与全部 Subagent），提供：

1. **可复现的公开实测统计数据**（`data/`，完全脱敏、零原文泄漏）：基于双节点真实日志 **194 个 DeepSeek 会话（含 111 个 Subagent）、58,513 次有效 API 请求** 的全量统计，以及 **700K / 1M / 2M / 5M** 严格 100% 去重极限上下文的 31 级密集压测。
2. **面向运行人员的一键自测 CLI**（`uv` 管理）：任何 `dsh` 用户或 API 工程团队均可在本地对自己的 `~/.dsh/sessions` 一键跑出完全脱敏的压缩带宽与 CPU 评估报告。
3. **可直接提交的官方工单正文**：[docs/TICKET_DRAFT.md](docs/TICKET_DRAFT.md) 与 [docs/METHODOLOGY.md](docs/METHODOLOGY.md)。

---

## 核心实测结论一览

### 1. 全量真实请求（58,513 次 API 请求，含 45.6% Subagent，100% 无抽样）

- 累计 Prompt Tokens：**14.23B**，服务端 Prompt Cache 命中率高达 **98.16%**；
- 但在无状态明文 HTTP 下，客户端仍累计上传明文 JSON **50.37 GB**（单请求 P50 = **875 KB**，P90 = **1,499 KB**，峰值 **2,760 KB / 793K tokens**；单会话累计最高 **15.22 GB**）。

| 压缩方案 | 累计传输体积 | 累计节省流量 | 压缩比 | 带宽降幅 |
|---|---:|---:|---:|---:|
| **不压缩（明文 JSON）** | **50.37 GB** | 0.00 GB | 1.00× | 0.00% |
| `gzip:1` | 16.63 GB | 33.74 GB | 3.03× | **66.98%** |
| `gzip:3` | 15.43 GB | 34.93 GB | 3.26× | **69.36%** |
| `gzip:6` | 13.99 GB | 36.38 GB | 3.60× | **72.23%** |
| `zstd:-1` | 18.01 GB | 32.36 GB | 2.80× | **64.24%** |
| `zstd:1` | 15.56 GB | 34.81 GB | 3.24× | **69.11%** |
| **`zstd:3`（推荐默认）** | **13.03 GB** | **37.33 GB** | **3.86×** | **74.12%** |
| `zstd:6` | 11.92 GB | 38.45 GB | 4.23× | **76.34%** |
| `zstd:9` | 11.66 GB | 38.70 GB | 4.32× | **76.85%** |

### 2. 极限与未来上下文（700K / 1M / 2M / 5M，跨会话 100% 去重真实语料，Linux x86_64）

| 场景 | 原始 JSON | `zstd:3` 后体积 (降幅) | `zstd:3` 客户端压缩 | `zstd:3` 服务端解压 (`MB/s`) | 同载荷 JSON 解析 | 10 Mbps 上行 E2E（明文 → `zstd:3`） | 1,000 RPS 净省带宽 / 解压核数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **700K** | 2.34 MB | **0.58 MB (-75.08%)** | 8.92 ms | **2.23 ms** (1,053) | 10.52 ms | 1.97 s → **0.50 s** | **14.76 Gbps** / **2.23 核** |
| **1M** | 3.51 MB | **0.87 MB (-75.32%)** | 14.10 ms | **3.38 ms** (1,038) | 15.07 ms | 2.94 s → **0.74 s** | **22.17 Gbps** / **3.38 核** |
| **2M** | 7.02 MB | **1.70 MB (-75.76%)** | 27.38 ms | **7.01 ms** (1,001) | 38.85 ms | 5.89 s → **1.46 s** | **44.60 Gbps** / **7.01 核** |
| **5M** | 17.53 MB | **4.45 MB (-74.61%)** | 70.09 ms | **19.01 ms** (922) | 98.73 ms | 14.71 s → **3.82 s** | **109.73 Gbps** / **19.01 核** |

完整统计明细见 [data/BENCHMARK_SUMMARY.md](data/BENCHMARK_SUMMARY.md)、[data/context_buckets.csv](data/context_buckets.csv)、[data/dense_levels.csv](data/dense_levels.csv) 与 [data/merged_summary.json](data/merged_summary.json)。

---

## 快速开始（`uv` 一键拉起）

前置要求：仅需安装 [uv](https://docs.astral.sh/uv/)（Python `>=3.11` 由 `uv` 自动管理；Python 3.14+ 原生使用标准库 `compression.zstd`，3.11–3.13 自动安装 `zstandard`）。

### 1. 用内置合成样例立即体验（零隐私数据）

```bash
uv run dsh-compress-bench analyze --sessions-dir tests/fixtures --host-label demo
```

### 2. 统计你自己的 DeepSeek Harness 日志（自动脱敏）

```bash
# 默认扫描 ~/.dsh/sessions（自动覆盖所有 Subagent、去重多版本与分叉继承步骤、按别名过滤 DeepSeek 模型）
uv run dsh-compress-bench analyze \
  --sessions-dir ~/.dsh/sessions \
  --host-label my-dev-box \
  --with-extreme \
  -o my_report.json \
  -m my_report.md \
  --csv-dir my_csv
```

常用可选参数：
- `--include-all-models`：统计日志中所有模型（默认仅统计 `config/model_aliases.json` 中的 DeepSeek 系列及别名，自动排除 `stealth/ox-alpha` 等非 DeepSeek 模型）；
- `--model-config path/to/aliases.json`：传入自定义多提供商模型别名配置；
- `--workers N`：指定并行工作进程数；
- `--strip-merge-state`：导出精简的最终公开 JSON（移除跨机合并用的匿名直方图）。

### 3. 多台机器统计结果精确合并

```bash
uv run dsh-compress-bench merge host_a.json host_b.json \
  -o merged.json \
  -m merged.md \
  --csv-dir merged_csv \
  --strip-merge-state
```

### 4. 其他实用子命令

```bash
# 快速扫描目录会话与请求计数概览
uv run dsh-compress-bench scan ~/.dsh/sessions

# 独立运行 700K/1M/2M/5M 去重极限上下文 31 级密集压测
uv run dsh-compress-bench extreme --sessions-dir ~/.dsh/sessions --bytes-per-token 3.50 -o extreme.json

# 验证模型别名是否命中过滤规则
uv run dsh-compress-bench check-model deepseek-flash mistral/deepseek-v4-1-flash-1017 stealth/ox-alpha

# 从已有脱敏 JSON 重新渲染 Markdown 与 CSV
uv run dsh-compress-bench report data/merged_summary.json -m out.md --csv-dir out_csv
```

---

## 运行测试与隐私审计

```bash
# 运行全部单元测试、集成测试与自动化隐私防泄漏审计
uv run pytest
```

如在本地向公开仓库提交自己的统计数据前需要额外排查自定义敏感词，可通过环境变量传入（不写入仓库）：

```bash
PRIVACY_DENYLIST="myuser,myhost,myproject" uv run pytest tests/test_privacy.py
```

---

## 仓库结构

```text
deepseek-request-compression-bench/
├── AGENTS.md                        # 开发者与 AI Agent 协作规范
├── LICENSE                          # MIT 开源协议
├── README.md                        # 项目说明与一键复现指南
├── pyproject.toml                   # uv 项目配置与 CLI 入口
├── uv.lock                          # 依赖锁文件
├── config/
│   └── model_aliases.json           # 多提供商 DeepSeek 模型别名配置
├── src/dsh_compress_bench/
│   ├── cli.py                       # analyze / merge / extreme / report / scan / check-model
│   ├── model_filter.py              # Step 级模型别名匹配与家族归类
│   ├── parser.py                    # dsh v0/v3/v4 日志解析、去重、surfaceOp 与 Subagent 识别
│   ├── payload_builder.py           # DeepSeek Harness Messages API 真实请求体构造与序列化
│   ├── compressor.py                # 密集 gzip(1..9) / zstd(-5..19) 与服务端 CPU 基准引擎
│   ├── scaling.py                   # 700K/1M/2M/5M 严格去重极限构造与 O(N²) 多轮模拟
│   ├── anonymizer.py                # 全量脱敏并行聚合与多机合并
│   ├── report.py                    # Markdown 与 CSV 渲染器
│   └── zstd_compat.py               # Python 3.14 stdlib / zstandard 兼容层
├── data/                            # 仅存放完全脱敏的聚合统计结果（零原文、零路径）
│   ├── BENCHMARK_SUMMARY.md
│   ├── context_buckets.csv
│   ├── dense_levels.csv
│   └── merged_summary.json
├── docs/
│   ├── METHODOLOGY.md               # 统计口径、去重规则与 CPU 基准方法论
│   └── TICKET_DRAFT.md              # 面向 DeepSeek API 官方的正式工单正文
└── tests/                           # 单元测试、合成 fixture 端到端测试与隐私审计测试
```

## 隐私声明

本仓库**不包含任何真实用户的会话日志原文、提示词、工具输出、本地目录路径、用户名、主机名或会话 UUID**。所有公开数据均通过内置 `tests/test_privacy.py` 审计校验。

## 许可证

本项目采用 [MIT License](LICENSE) 开源。
