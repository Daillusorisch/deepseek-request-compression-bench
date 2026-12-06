# deepseek-request-compression-bench

基于真实 **DeepSeek Harness (`dsh`)** 会话日志的 HTTP 请求体压缩（`gzip` / `zstd`）带宽收益与服务端 CPU 开销可复现基准工具。

## 快速开始（`uv` 一键拉起）

```bash
# 安装并同步环境
uv sync

# 查看命令行帮助
uv run dsh-compress-bench --help

# 运行测试套件
uv run pytest
```

## 隐私声明

本仓库**不包含任何真实会话原文**、本地路径、主机名或个人身份信息；`data/` 中仅公开完全脱敏后的聚合统计数字。任何运行人员均可使用本仓库 CLI 在本地分析自己的 `~/.dsh/sessions` 日志并导出可分享的脱敏报告。

## 许可证

本项目采用 [MIT License](LICENSE) 开源。
