"""脱敏统计报告的 Markdown 与 CSV 渲染模块。"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def _fmt_gib(num_bytes: float) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def _fmt_mib(num_bytes: float) -> str:
    return f"{num_bytes / (1024 ** 2):.2f} MiB"


def render_markdown_report(report: dict[str, Any]) -> str:
    """将脱敏聚合 JSON 渲染为可直接阅读或附入工单的中文 Markdown 统计报告。"""
    ov = report["overview"]
    tot = report["totals"]
    req_q = report["request_quantiles"]
    sess_q = report["session_quantiles"]
    role = report["role_split"]
    bd = report["payload_breakdown"]

    lines: list[str] = []
    lines.append("# DeepSeek Harness 请求体压缩实测统计报告（脱敏）")
    lines.append("")
    lines.append(f"- **线协议构造**：`{report['wire_format']}`")
    lines.append(f"- **数据来源节点**：{', '.join(report.get('sources', []))}")
    lines.append(
        f"- **覆盖范围**：扫描去重会话目录 **{ov['discovered_session_dirs']}** 个，"
        f"命中 DeepSeek 模型会话 **{ov['matched_sessions']}** 个（含 Subagent 会话 **{ov['subagent_sessions']}** 个），"
        f"有效 API 请求 **{tot['requests']:,}** 次（其中 Subagent 请求 **{tot['subagent_requests']:,}** 次，"
        f"占比 **{tot['subagent_requests'] / tot['requests'] * 100:.1f}%**）"
        if tot["requests"] > 0
        else "- **覆盖范围**：无命中请求"
    )
    lines.append(
        f"- **严格去重与过滤**：已剔除分叉继承历史步骤 **{ov['skipped_inherited_requests']:,}** 次、"
        f"非 DeepSeek 模型步骤 **{ov['skipped_non_deepseek_requests']:,}** 次；"
        f"中位数编码密度 **{ov['bytes_per_token_median']:.2f} bytes/token**"
    )
    if tot.get("cache_hit_ratio") is not None:
        lines.append(
            f"- **Prompt Cache 与无状态上行剪刀差**：累计 Prompt Tokens **{tot['prompt_tokens']:,}**，"
            f"服务端 Prompt Cache 命中率 **{tot['cache_hit_ratio'] * 100:.2f}%**，"
            f"但客户端仍累计上传明文 JSON **{_fmt_gib(tot['raw_bytes'])}**（{_fmt_mib(tot['raw_bytes'])}）"
        )
    lines.append("")

    # 1. 全量压缩总账
    lines.append("## 1. 全量 API 请求（100% 无抽样）带宽节省总览")
    lines.append("")
    lines.append("| 压缩方案 | 累计压缩后体积 | 累计节省流量 | 压缩比 | 带宽降幅 |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(f"| **不压缩 (明文 JSON)** | **{_fmt_gib(tot['raw_bytes'])}** ({_fmt_mib(tot['raw_bytes'])}) | 0.00 GiB | 1.00× | 0.00% |")
    for cname, cdata in tot["codecs"].items():
        lines.append(
            f"| `{cname}` | {_fmt_gib(cdata['compressed_bytes'])} ({_fmt_mib(cdata['compressed_bytes'])}) "
            f"| **{_fmt_gib(cdata['saved_bytes'])}** | {cdata['compression_ratio']:.2f}× | **{cdata['bandwidth_saving_pct']:.2f}%** |"
        )
    lines.append("")

    # 2. 单请求与单会话分布
    lines.append("## 2. 典型请求体积与会话累计上行分布")
    lines.append("")
    lines.append(
        f"- **单次 API 请求体积**：P50 = **{req_q['raw_payload_kb']['p50_kb']:,} KiB**，"
        f"P90 = **{req_q['raw_payload_kb']['p90_kb']:,} KiB**，"
        f"P99 = **{req_q['raw_payload_kb']['p99_kb']:,} KiB**，"
        f"Max = **{req_q['raw_payload_kb']['max_kb']:,} KiB**"
    )
    lines.append(
        f"- **单次 Prompt 上下文**：P50 = **{req_q['prompt_tokens_k']['p50_k_tokens']:,}K**，"
        f"P90 = **{req_q['prompt_tokens_k']['p90_k_tokens']:,}K**，"
        f"P99 = **{req_q['prompt_tokens_k']['p99_k_tokens']:,}K**，"
        f"Max = **{req_q['prompt_tokens_k']['max_k_tokens']:,}K** tokens"
    )
    lines.append(
        f"- **单会话累计明文上传**：P50 = **{sess_q['cumulative_raw_mb']['p50']:.2f} MiB**，"
        f"P90 = **{sess_q['cumulative_raw_mb']['p90']:.2f} MiB**，"
        f"Max = **{sess_q['cumulative_raw_mb']['max']:.2f} MiB**"
    )
    lines.append("")

    # 3. 主会话 vs Subagent 与模型族分布
    lines.append("## 3. 主会话 vs Subagent 与模型族占比")
    lines.append("")
    lines.append("| 维度 | 请求数 | 累计明文体积 | `gzip:6` 降幅 | `zstd:3` 降幅 | Cache 命中率 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for label, d in (("主会话 (depth=0)", role["main"]), ("Subagent (depth>=1)", role["subagent"])):
        g6 = d["codecs"].get("gzip:6", {}).get("bandwidth_saving_pct", 0.0)
        z3 = d["codecs"].get("zstd:3", {}).get("bandwidth_saving_pct", 0.0)
        ch = f"{d['cache_hit_ratio'] * 100:.2f}%" if d.get("cache_hit_ratio") is not None else "-"
        lines.append(f"| {label} | {d['requests']:,} | {_fmt_gib(d['raw_bytes'])} | {g6:.2f}% | {z3:.2f}% | {ch} |")
    for fam, d in report["by_model_family"].items():
        g6 = d["codecs"].get("gzip:6", {}).get("bandwidth_saving_pct", 0.0)
        z3 = d["codecs"].get("zstd:3", {}).get("bandwidth_saving_pct", 0.0)
        ch = f"{d['cache_hit_ratio'] * 100:.2f}%" if d.get("cache_hit_ratio") is not None else "-"
        lines.append(f"| 模型族 `{fam}` | {d['requests']:,} | {_fmt_gib(d['raw_bytes'])} | {g6:.2f}% | {z3:.2f}% | {ch} |")
    lines.append("")

    # 4. 上下文分桶统计
    lines.append("## 4. 按上下文长度分桶的真实流量与压缩降幅")
    lines.append("")
    lines.append("| 上下文分桶 | 请求数 | 平均明文体积 | 累计明文体积 | `gzip:1` 降幅 | `gzip:6` 降幅 | `zstd:1` 降幅 | `zstd:3` 降幅 | `zstd:6` 降幅 | `zstd:9` 降幅 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for b in report["by_context_bucket"]:
        if b["requests"] == 0:
            continue
        c = b["codecs"]
        lines.append(
            f"| {b['bucket']} | {b['requests']:,} | {b['mean_raw_bytes'] / 1024:.1f} KiB "
            f"| {_fmt_gib(b['raw_bytes'])} "
            f"| {c.get('gzip:1', {}).get('bandwidth_saving_pct', 0):.2f}% "
            f"| {c.get('gzip:6', {}).get('bandwidth_saving_pct', 0):.2f}% "
            f"| {c.get('zstd:1', {}).get('bandwidth_saving_pct', 0):.2f}% "
            f"| {c.get('zstd:3', {}).get('bandwidth_saving_pct', 0):.2f}% "
            f"| {c.get('zstd:6', {}).get('bandwidth_saving_pct', 0):.2f}% "
            f"| {c.get('zstd:9', {}).get('bandwidth_saving_pct', 0):.2f}% |"
        )
    lines.append("")

    # 5. 请求体字节组成结构
    lines.append("## 5. 请求体内部字节构成")
    lines.append("")
    share = bd["share_pct"]
    lines.append(
        f"- `messages` 历史消息占 **{share.get('messages_bytes', 0):.2f}%**，"
        f"`tools` 工具定义 Schema 占 **{share.get('tools_bytes', 0):.2f}%**，"
        f"`system` 提示词占 **{share.get('system_bytes', 0):.2f}%**。"
    )
    lines.append(
        f"- 在消息正文中：`tool_result` 工具返回占 **{share.get('tool_result_text_bytes', 0):.2f}%**，"
        f"`thinking` 推理链占 **{share.get('thinking_text_bytes', 0):.2f}%**，"
        f"`tool_use` 工具调用占 **{share.get('tool_use_bytes', 0):.2f}%**，"
        f"`assistant text` 占 **{share.get('assistant_text_bytes', 0):.2f}%**，"
        f"`user text` 占 **{share.get('user_text_bytes', 0):.2f}%**。"
    )
    lines.append("")

    # 6. 密集压缩等级与服务端 CPU 对照（选取最大真实生产锚点）
    anchors = report.get("dense_real_anchors", [])
    if anchors:
        top_anc = anchors[-1]
        bench = top_anc["benchmark"]
        lines.append(
            f"## 6. 真实大上下文锚点（`{top_anc['bucket']}`，{_fmt_mib(bench['raw_bytes'])} / ~{bench['estimated_tokens']:,} tokens）"
            "全等级密集扫描与服务端 CPU 对比"
        )
        lines.append("")
        lines.append(
            f"- 同载荷服务端必经基线：**UTF-8 解码 = {bench['utf8_decode_ms']:.2f} ms ({bench['utf8_decode_mb_s']:.0f} MiB/s)**，"
            f"**JSON 解析 (`json.loads`) = {bench['json_parse_ms']:.2f} ms ({bench['json_parse_mb_s']:.0f} MiB/s)**。"
        )
        lines.append("")
        lines.append("| 算法 | 等级 | 压缩后体积 | 压缩比 | 带宽降幅 | 客户端压缩耗时 | 客户端压缩吞吐 | 服务端解压耗时 | 服务端解压吞吐 | 解压/Python json.loads 比 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for lv in bench["levels"]:
            lines.append(
                f"| `{lv['algo']}` | {lv['level']} | {lv['compressed_bytes'] / 1024:.1f} KiB "
                f"| {lv['compression_ratio']:.2f}× | {lv['bandwidth_saving_pct']:.2f}% "
                f"| {lv['compress_ms']:.2f} ms | {lv['compress_mb_s']:.1f} MiB/s "
                f"| {lv['decompress_ms']:.2f} ms | {lv['decompress_mb_s']:.0f} MiB/s "
                f"| {lv['decompress_to_json_parse_ratio'] * 100:.1f}% |"
            )
        lines.append("")

    # 7. 极限上下文（700K / 1M / 2M / 5M）
    ext = report.get("extreme_suite", [])
    if ext:
        lines.append("## 7. 极限与未来上下文基准（700K / 1M / 2M / 5M tokens，跨会话去重语料）")
        lines.append("")
        lines.append("| 场景 | 原始 JSON 体积 | 去重率 | `gzip:6` 后体积 (降幅) | `zstd:3` 后体积 (降幅) | `zstd:3` 客户端压缩 | `zstd:3` 服务端解压 | JSON 解析耗时 | 64 KiB 独立分块保守下界 (`zstd:3`) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for item in ext:
            meta = item["meta"]
            b = item["benchmark"]
            kc = item["key_codecs"]
            g6 = kc.get("gzip:6", {})
            z3 = kc.get("zstd:3", {})
            lb = meta["chunk_64k_independent_lower_bound"]
            lines.append(
                f"| **{item['scenario']}** | {meta['actual_raw_mb']:.2f} MiB | {meta['unique_exchange_ratio'] * 100:.1f}% "
                f"| {g6.get('compressed_bytes', 0) / (1024 ** 2):.2f} MiB ({g6.get('bandwidth_saving_pct', 0):.1f}%) "
                f"| **{z3.get('compressed_bytes', 0) / (1024 ** 2):.2f} MiB ({z3.get('bandwidth_saving_pct', 0):.1f}%)** "
                f"| {z3.get('compress_ms', 0):.1f} ms | **{z3.get('decompress_ms', 0):.2f} ms** "
                f"| {b['json_parse_ms']:.1f} ms | {lb['zstd_3_saving_pct']:.1f}% |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def export_csv_tables(report: dict[str, Any], csv_dir: str | Path) -> list[Path]:
    """导出脱敏 CSV 数据表，便于制图或第三方复核。"""
    out_dir = Path(csv_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # 1. context_buckets.csv
    buckets_csv = out_dir / "context_buckets.csv"
    with buckets_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "bucket",
                "requests",
                "subagent_requests",
                "raw_bytes",
                "mean_raw_bytes",
                "prompt_tokens",
                "cache_read_tokens",
                "cache_hit_ratio",
                "gzip_1_saving_pct",
                "gzip_3_saving_pct",
                "gzip_6_saving_pct",
                "zstd_-1_saving_pct",
                "zstd_1_saving_pct",
                "zstd_3_saving_pct",
                "zstd_6_saving_pct",
                "zstd_9_saving_pct",
            ]
        )
        for b in report["by_context_bucket"]:
            c = b["codecs"]
            w.writerow(
                [
                    b["bucket"],
                    b["requests"],
                    b["subagent_requests"],
                    b["raw_bytes"],
                    b["mean_raw_bytes"],
                    b["prompt_tokens"],
                    b["cache_read_tokens"],
                    b.get("cache_hit_ratio", ""),
                    c.get("gzip:1", {}).get("bandwidth_saving_pct", ""),
                    c.get("gzip:3", {}).get("bandwidth_saving_pct", ""),
                    c.get("gzip:6", {}).get("bandwidth_saving_pct", ""),
                    c.get("zstd:-1", {}).get("bandwidth_saving_pct", ""),
                    c.get("zstd:1", {}).get("bandwidth_saving_pct", ""),
                    c.get("zstd:3", {}).get("bandwidth_saving_pct", ""),
                    c.get("zstd:6", {}).get("bandwidth_saving_pct", ""),
                    c.get("zstd:9", {}).get("bandwidth_saving_pct", ""),
                ]
            )
    written.append(buckets_csv)

    # 2. dense_levels.csv（汇总所有真实锚点 + 极限场景的密集等级基准）
    dense_csv = out_dir / "dense_levels.csv"
    with dense_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "dataset",
                "label",
                "measured_on",
                "raw_bytes",
                "estimated_tokens",
                "utf8_decode_ms",
                "json_parse_ms",
                "algo",
                "level",
                "compressed_bytes",
                "compression_ratio",
                "bandwidth_saving_pct",
                "compress_ms",
                "compress_mb_s",
                "decompress_ms",
                "decompress_mb_s",
                "decompress_to_json_parse_ratio",
            ]
        )
        for anc in report.get("dense_real_anchors", []):
            b = anc["benchmark"]
            host = anc.get("measured_on", "")
            for lv in b["levels"]:
                w.writerow(
                    [
                        "real_anchor",
                        b["label"],
                        host,
                        b["raw_bytes"],
                        b["estimated_tokens"],
                        b["utf8_decode_ms"],
                        b["json_parse_ms"],
                        lv["algo"],
                        lv["level"],
                        lv["compressed_bytes"],
                        lv["compression_ratio"],
                        lv["bandwidth_saving_pct"],
                        lv["compress_ms"],
                        lv["compress_mb_s"],
                        lv["decompress_ms"],
                        lv["decompress_mb_s"],
                        lv["decompress_to_json_parse_ratio"],
                    ]
                )
        for ext in report.get("extreme_suite", []):
            b = ext["benchmark"]
            host = ext.get("measured_on", "")
            for lv in b["levels"]:
                w.writerow(
                    [
                        "extreme_context",
                        b["label"],
                        host,
                        b["raw_bytes"],
                        b["estimated_tokens"],
                        b["utf8_decode_ms"],
                        b["json_parse_ms"],
                        lv["algo"],
                        lv["level"],
                        lv["compressed_bytes"],
                        lv["compression_ratio"],
                        lv["bandwidth_saving_pct"],
                        lv["compress_ms"],
                        lv["compress_mb_s"],
                        lv["decompress_ms"],
                        lv["decompress_mb_s"],
                        lv["decompress_to_json_parse_ratio"],
                    ]
                )
    written.append(dense_csv)

    return written
