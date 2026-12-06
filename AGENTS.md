# AGENTS.md

本文件面向参与本仓库开发与维护的工程师与 AI Agent，定义架构边界、运行规范、隐私红线与提交约束。

## 1. 项目目标

本项目用于基于真实 **DeepSeek Harness (`dsh`)** 会话日志，按 DeepSeek Harness 官方请求构造方式（DeepSeek Messages API JSON 结构）重建每一步 API 请求体（覆盖主会话与全部 Subagent），并对 `gzip` / `zstd` 密集压缩等级下的：

- 带宽缩减收益（单次请求 + 多轮 Agent `O(N²)` 累计上行 + 700K/1M/2M/5M 极限上下文）
- 端到端客户端压缩/上传耗时
- 服务端解压 CPU 开销（对照 JSON 反序列化、UTF-8 校验与网络/TLS 开销）

进行可复现、完全脱敏的量化统计，同时提供一键可用的 CLI，让任何运行人员都可以在本地分析自己的 `~/.dsh/sessions` 日志。

## 2. 环境与一键运行（`uv`）

本仓库统一使用 `uv` 管理 Python 环境与依赖，禁止手工维护 `requirements.txt` 或全局 `pip install`。

```bash
# 同步虚拟环境与依赖（含 pytest）
uv sync

# 运行全部测试
uv run pytest

# 一键启动 CLI（查看帮助）
uv run dsh-compress-bench --help

# 运行真实 dsh npm 包 + Cordis 插件 + TLS 1.3 网络栈测试（Node.js >= 22.15）
cd dsh-e2e-bench && npm ci && npm test
```

- Python 要求：`>=3.11`。
  - 在 Python `>=3.14` 上优先使用标准库 `compression.zstd`；
  - 在 Python `3.11–3.13` 上自动使用 `pyproject.toml` 声明的条件依赖 `zstandard`。

## 3. 目录与模块职责

```text
config/model_aliases.json        # 多提供商 DeepSeek 模型别名过滤与家族归类规则
src/dsh_compress_bench/
├── cli.py                       # CLI 入口（analyze / merge / extreme / report）
├── model_filter.py              # Step 级模型别名匹配器
├── parser.py                    # dsh v0/v3/v4 日志解析、目录版本去重、surfaceOp 与 subagent 处理
├── payload_builder.py           # 对齐 @deepseek-ai/dsh-llm-deepseek 的请求体构造与序列化
├── compressor.py                # 密集 gzip(1..9) / zstd(-3..19) 压缩率与 CPU 流水线基准
├── scaling.py                   # 700K/1M/2M/5M 去重极限上下文构造与多轮累计建模
├── anonymizer.py                # 严格脱敏聚合与多机合并逻辑
└── report.py                    # Markdown / CSV / JSON 报告生成
tests/                           # 单元测试、合成 fixture 端到端测试、隐私防泄漏审计测试
data/                            # 仅允许提交脱敏后的聚合统计数字（JSON/CSV）
docs/                            # 方法论文档与 DeepSeek 官方工单正文
```

## 4. 关键技术约定（必须遵守）

1. **请求体构造必须对齐 DeepSeek Harness 实线格式**：
   - 参考 `@deepseek-ai/dsh-llm-deepseek` 的 `serialize()` 实现，构造 DeepSeek Messages API（Anthropic 兼容 `/v1/messages`）JSON 请求体；
   - 使用与 JavaScript `JSON.stringify(body)` 等价的紧凑 UTF-8 编码：`json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")`；
   - 保留 `model`、`stream`、`messages`、`max_tokens`、`thinking`、`output_config`、`system`、`tools`（`input_schema`）、`tool_use`（解析为对象）、`tool_result`（合并入 `user` 且前置）、`thinking` 推理块以及 `developer` 的 `tool_addition` / `tool_removal`。
2. **去重与 Subagent 口径**：
   - 必须纳入所有 `delegationDepth >= 0` 的会话（主会话与全部 Subagent）；
   - 同一会话目录若存在多个版本日志文件（`v0`/`v3`/`v4`），只解析最新版本；
   - 对于 `isSeeded=true` 的分叉会话，位于 `session/end-seed`（`data.inherited=true`）之前的事件仅用于回放上下文 `surface`，**不得重复计为本会话新发出的 API 请求**。
3. **极限上下文构造防失真**：
   - 构造 1M / 2M / 5M 上下文测试载荷时，禁止通过简单自复制同一段文本来凑体积（会导致 LZ77/zstd 压缩率虚高）；必须优先从跨会话去重后的真实块池拼接，并明确标注去重率与保守基线。

## 5. 隐私与脱敏红线（严禁违反）

- **严禁**将任何真实用户的 `.jsonl` / `.jsonl.zstd` 原始日志、prompt/推理/工具输出原文、本地绝对路径、用户名、主机名、会话 UUID 或任务标题写入 `data/`、`docs/` 或 `tests/`。
- `tests/fixtures/` 中仅允许存放**完全人工合成**的小型示例日志。
- 每次提交数据或文档前，必须运行 `uv run pytest`（含 `tests/test_privacy.py` 防泄漏断言测试）。

## 6. Git 提交规范（最小独立可运行单元）

- 每次 `git commit` 必须对应一个**最小完整功能进展**（例如：脚手架、模型过滤、日志解析、请求构造、压缩引擎、极限建模、CLI 与报告、脱敏数据、文档）。
- **硬性要求**：每个 commit 提交前都必须满足：
  1. `uv run pytest` 全部通过；
  2. `uv run dsh-compress-bench --help`（及当前已实现的子命令）独立可运行、无 import 或运行时报错；
  3. `git status` 不含临时文件或原始日志。
