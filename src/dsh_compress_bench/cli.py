"""dsh-compress-bench 命令行入口（支持 analyze / merge / report / scan / check-model）。"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .anonymizer import (
    _build_corpus_pool_from_sessions,
    _sanitized_hardware_info,
    analyze_sessions_directory,
    merge_reports,
)
from .scaling import (
    E2E_CONTEXT_TARGETS,
    EXTREME_CONTEXT_TARGETS,
    build_dsh_native_input,
    run_extreme_suite,
)
from .compressor import (
    DENSE_GZIP_LEVELS,
    DENSE_ZSTD_LEVELS,
    POPULATION_GZIP_LEVELS,
    POPULATION_ZSTD_LEVELS,
)
from .model_filter import ModelFilter
from .parser import SessionScanSummary, discover_session_files, parse_session_steps
from .report import export_csv_tables, render_markdown_report


def _parse_int_list(raw: str | None, default: tuple[int, ...]) -> tuple[int, ...]:
    if not raw:
        return default
    return tuple(int(x.strip()) for x in raw.split(",") if x.strip())


def _cmd_check_model(args: argparse.Namespace) -> int:
    mf = ModelFilter.load(args.model_config, include_all=args.include_all_models)
    results = []
    for name in args.models:
        m = mf.match(name)
        results.append(
            {
                "model": name,
                "matched": m.matched,
                "family": m.family,
                "reason": m.reason,
            }
        )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    mf = ModelFilter.load(args.model_config, include_all=args.include_all_models)
    discovered = discover_session_files(args.sessions_dir)
    total_sessions = len(discovered)
    subagent_sessions = 0
    matched_sessions = 0
    total_matched_steps = 0
    subagent_matched_steps = 0
    skipped_inherited = 0
    skipped_unmatched = 0
    family_steps: Counter[str] = Counter()
    version_counts: Counter[int] = Counter()
    peak_prompt_tokens = 0
    cum_prompt_tokens = 0

    for idx, ds in enumerate(discovered):
        summary = SessionScanSummary()
        for step in parse_session_steps(ds, mf, session_index=idx, summary_out=summary):
            total_matched_steps += 1
            if step.is_subagent:
                subagent_matched_steps += 1
            family_steps[step.model_family] += 1
            pt = step.usage.prompt_tokens
            cum_prompt_tokens += pt
            if pt > peak_prompt_tokens:
                peak_prompt_tokens = pt
        version_counts[summary.schema_version] += 1
        if summary.is_subagent:
            subagent_sessions += 1
        if summary.matched_steps > 0:
            matched_sessions += 1
        skipped_inherited += summary.skipped_inherited_steps
        skipped_unmatched += summary.skipped_unmatched_model_steps

    output = {
        "discovered_session_dirs": total_sessions,
        "matched_sessions": matched_sessions,
        "subagent_sessions": subagent_sessions,
        "schema_versions": dict(sorted(version_counts.items())),
        "matched_api_requests": total_matched_steps,
        "subagent_api_requests": subagent_matched_steps,
        "skipped_inherited_requests": skipped_inherited,
        "skipped_non_deepseek_requests": skipped_unmatched,
        "requests_by_model_family": dict(family_steps.most_common()),
        "peak_prompt_tokens": peak_prompt_tokens,
        "cumulative_prompt_tokens": cum_prompt_tokens,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


def _write_outputs(
    report: dict,
    output_json: str | None,
    markdown_path: str | None,
    csv_dir: str | None,
    strip_merge_state: bool = False,
) -> None:
    to_save = dict(report)
    if strip_merge_state:
        to_save.pop("_merge_state", None)

    if output_json:
        out_p = Path(output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(to_save, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = render_markdown_report(report)
    if markdown_path:
        md_p = Path(markdown_path)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(md, encoding="utf-8")

    if csv_dir:
        export_csv_tables(report, csv_dir)

    if not output_json and not markdown_path:
        print(md)


def _cmd_analyze(args: argparse.Namespace) -> int:
    sessions_dir = Path(args.sessions_dir).expanduser()
    report = analyze_sessions_directory(
        sessions_dir=sessions_dir,
        host_label=args.host_label,
        model_config_path=args.model_config,
        include_all_models=args.include_all_models,
        workers=args.workers,
        population_gzip_levels=_parse_int_list(args.population_gzip_levels, POPULATION_GZIP_LEVELS),
        population_zstd_levels=_parse_int_list(args.population_zstd_levels, POPULATION_ZSTD_LEVELS),
        dense_gzip_levels=_parse_int_list(args.dense_gzip_levels, DENSE_GZIP_LEVELS),
        dense_zstd_levels=_parse_int_list(args.dense_zstd_levels, DENSE_ZSTD_LEVELS),
        run_dense_anchors=not args.skip_dense_anchors,
        with_extreme=args.with_extreme,
    )
    _write_outputs(
        report,
        output_json=args.output,
        markdown_path=args.markdown,
        csv_dir=args.csv_dir,
        strip_merge_state=args.strip_merge_state,
    )
    return 0


def _cmd_merge(args: argparse.Namespace) -> int:
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.inputs]
    merged = merge_reports(reports)
    if args.override_extreme:
        ext_data = json.loads(Path(args.override_extreme).read_text(encoding="utf-8"))
        if isinstance(ext_data, dict) and "extreme_suite" in ext_data:
            merged["extreme_suite"] = ext_data["extreme_suite"]
        elif isinstance(ext_data, list):
            merged["extreme_suite"] = ext_data
    _write_outputs(
        merged,
        output_json=args.output,
        markdown_path=args.markdown,
        csv_dir=args.csv_dir,
        strip_merge_state=args.strip_merge_state,
    )
    return 0


def _cmd_extreme(args: argparse.Namespace) -> int:
    sessions_dir = Path(args.sessions_dir).expanduser()
    discovered = discover_session_files(sessions_dir)
    specs = [(str(d.path), d.version_hint, d.is_compressed, d.file_size_bytes) for d in discovered]
    pool = _build_corpus_pool_from_sessions(
        specs,
        args.model_config,
        args.include_all_models,
        max_pool_bytes=args.max_pool_mb * 1024 * 1024,
    )
    if not pool.unique_exchanges:
        raise SystemExit("未从指定目录提取到有效 DeepSeek 会话语料。")
    results = run_extreme_suite(
        pool=pool,
        bytes_per_token=args.bytes_per_token,
        targets=EXTREME_CONTEXT_TARGETS,
        gzip_levels=_parse_int_list(args.dense_gzip_levels, DENSE_GZIP_LEVELS),
        zstd_levels=_parse_int_list(args.dense_zstd_levels, DENSE_ZSTD_LEVELS),
    )
    for item in results:
        item["measured_on"] = args.host_label
    payload = {
        "anonymized": True,
        "measured_on": args.host_label,
        "hardware": _sanitized_hardware_info(),
        "bytes_per_token": args.bytes_per_token,
        "pool_unique_exchanges": len(pool.unique_exchanges),
        "pool_unique_bytes": pool.total_unique_bytes,
        "extreme_suite": results,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


def _cmd_export_dsh_inputs(args: argparse.Namespace) -> int:
    print(
        "[WARNING] export-dsh-inputs 会将去重后的未脱敏消息文本写入目标目录，"
        "仅供本地 /tmp 临时执行 dsh-e2e-bench 使用，严禁提交到版本库，测完请立即删除。",
        file=sys.stderr,
    )
    sessions_dir = Path(args.sessions_dir).expanduser()
    discovered = discover_session_files(sessions_dir)
    specs = [(str(d.path), d.version_hint, d.is_compressed, d.file_size_bytes) for d in discovered]
    pool = _build_corpus_pool_from_sessions(
        specs,
        args.model_config,
        args.include_all_models,
        max_pool_bytes=args.max_pool_mb * 1024 * 1024,
    )
    if not pool.unique_exchanges:
        raise SystemExit("未从指定目录提取到有效 DeepSeek 会话语料。")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, (label, tok) in enumerate(E2E_CONTEXT_TARGETS):
        payload = build_dsh_native_input(pool, label, tok, args.bytes_per_token)
        out_file = out_dir / f"{idx:02d}_{label}.json"
        out_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    report = json.loads(Path(args.input).read_text(encoding="utf-8"))
    _write_outputs(
        report,
        output_json=None,
        markdown_path=args.markdown,
        csv_dir=args.csv_dir,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """构建顶层命令行解析器。"""
    parser = argparse.ArgumentParser(
        prog="dsh-compress-bench",
        description="基于 DeepSeek Harness (dsh) 日志的请求体压缩（gzip / zstd）带宽与 CPU 统计工具",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command")

    # analyze（面向运行人员的主入口）
    p_ana = sub.add_parser(
        "analyze",
        help="一键分析本地 dsh 会话日志并输出完全脱敏的压缩带宽与 CPU 统计报告",
    )
    p_ana.add_argument(
        "--sessions-dir",
        default=str(Path.home() / ".dsh" / "sessions"),
        help="dsh sessions 目录路径（默认 ~/.dsh/sessions）",
    )
    p_ana.add_argument(
        "--host-label",
        default="local",
        help="匿名节点标签（如 host-a / dev-linux，避免填写真实主机名）",
    )
    p_ana.add_argument("--output", "-o", default=None, help="脱敏统计 JSON 输出路径")
    p_ana.add_argument("--markdown", "-m", default=None, help="Markdown 报告输出路径")
    p_ana.add_argument("--csv-dir", default=None, help="CSV 明细表导出目录")
    p_ana.add_argument("--model-config", default=None, help="自定义 model_aliases.json 路径")
    p_ana.add_argument(
        "--include-all-models",
        action="store_true",
        help="统计所有模型（默认仅统计 DeepSeek 系列模型）",
    )
    p_ana.add_argument("--workers", type=int, default=None, help="并行进程数（默认自动检测）")
    p_ana.add_argument(
        "--with-extreme",
        action="store_true",
        help="同时基于跨会话去重语料构造 700K/1M/2M/5M 极限上下文压测",
    )
    p_ana.add_argument(
        "--skip-dense-anchors",
        action="store_true",
        help="跳过各上下文分桶真实锚点的 31 级密集 CPU 压测（仅跑全量流量统计）",
    )
    p_ana.add_argument("--population-gzip-levels", default=None, help="全量扫描 gzip 等级，逗号分隔")
    p_ana.add_argument("--population-zstd-levels", default=None, help="全量扫描 zstd 等级，逗号分隔")
    p_ana.add_argument("--dense-gzip-levels", default=None, help="密集扫描 gzip 等级，逗号分隔")
    p_ana.add_argument("--dense-zstd-levels", default=None, help="密集扫描 zstd 等级，逗号分隔")
    p_ana.add_argument(
        "--strip-merge-state",
        action="store_true",
        help="导出最终公开 JSON 时移除内部合并直方图状态以精简体积",
    )
    p_ana.set_defaults(func=_cmd_analyze)

    # merge
    p_merge = sub.add_parser(
        "merge",
        help="精确合并多台主机各自导出的脱敏统计 JSON 报告",
    )
    p_merge.add_argument("inputs", nargs="+", help="待合并的脱敏 JSON 文件路径列表")
    p_merge.add_argument("--output", "-o", required=True, help="合并后的脱敏 JSON 输出路径")
    p_merge.add_argument("--markdown", "-m", default=None, help="合并后的 Markdown 报告输出路径")
    p_merge.add_argument("--csv-dir", default=None, help="合并后的 CSV 导出目录")
    p_merge.add_argument("--override-extreme", default=None, help="使用独立 extreme 子命令导出的 JSON 替换极限压测段")
    p_merge.add_argument("--strip-merge-state", action="store_true", help="移除内部合并状态字段")
    p_merge.set_defaults(func=_cmd_merge)

    # extreme
    p_ext = sub.add_parser(
        "extreme",
        help="基于跨会话去重真实语料，独立运行 700K/1M/2M/5M 极限上下文 31 级密集压测",
    )
    p_ext.add_argument(
        "--sessions-dir",
        default=str(Path.home() / ".dsh" / "sessions"),
        help="dsh sessions 目录路径",
    )
    p_ext.add_argument("--host-label", default="local", help="匿名节点标签")
    p_ext.add_argument("--bytes-per-token", type=float, default=3.50, help="线协议每 token 字节密度（默认 3.50）")
    p_ext.add_argument("--max-pool-mb", type=int, default=65, help="去重语料池最大采集体积（MB）")
    p_ext.add_argument("--model-config", default=None, help="自定义 model_aliases.json 路径")
    p_ext.add_argument("--include-all-models", action="store_true", help="采集所有模型语料")
    p_ext.add_argument("--dense-gzip-levels", default=None, help="密集扫描 gzip 等级，逗号分隔")
    p_ext.add_argument("--dense-zstd-levels", default=None, help="密集扫描 zstd 等级，逗号分隔")
    p_ext.add_argument("--output", "-o", default=None, help="脱敏极限压测 JSON 输出路径")
    p_ext.set_defaults(func=_cmd_extreme)

    # export-dsh-inputs（仅供本地/临时目录喂给 dsh-e2e-bench，严禁提交到仓库）
    p_exp = sub.add_parser(
        "export-dsh-inputs",
        help="将跨会话去重真实语料导出为临时 dsh 原生消息输入，供 dsh-e2e-bench 实测使用（勿提交）",
    )
    p_exp.add_argument(
        "--sessions-dir",
        default=str(Path.home() / ".dsh" / "sessions"),
        help="dsh sessions 目录路径",
    )
    p_exp.add_argument("--output-dir", "-o", required=True, help="临时输出目录（建议使用 /tmp）")
    p_exp.add_argument("--bytes-per-token", type=float, default=3.4951, help="每 token 线协议字节密度")
    p_exp.add_argument("--max-pool-mb", type=int, default=65, help="去重语料池上限（MB）")
    p_exp.add_argument("--model-config", default=None, help="自定义 model_aliases.json 路径")
    p_exp.add_argument("--include-all-models", action="store_true", help="采集所有模型语料")
    p_exp.set_defaults(func=_cmd_export_dsh_inputs)

    # report
    p_rep = sub.add_parser(
        "report",
        help="从已有脱敏统计 JSON 重新生成 Markdown 报告与 CSV 表",
    )
    p_rep.add_argument("input", help="脱敏统计 JSON 路径")
    p_rep.add_argument("--markdown", "-m", default=None, help="Markdown 输出路径（不填则打印到终端）")
    p_rep.add_argument("--csv-dir", default=None, help="CSV 导出目录")
    p_rep.set_defaults(func=_cmd_report)

    # scan
    p_scan = sub.add_parser(
        "scan",
        help="快速扫描 dsh 会话目录并输出脱敏会话与请求数概览",
    )
    p_scan.add_argument("sessions_dir", help="dsh sessions 目录路径")
    p_scan.add_argument("--model-config", default=None, help="自定义 model_aliases.json 路径")
    p_scan.add_argument("--include-all-models", action="store_true", help="统计所有模型")
    p_scan.set_defaults(func=_cmd_scan)

    # check-model
    p_check = sub.add_parser(
        "check-model",
        help="测试一个或多个模型别名是否命中 DeepSeek 过滤规则",
    )
    p_check.add_argument("models", nargs="+", help="待检测的模型名称列表")
    p_check.add_argument("--model-config", default=None, help="自定义 model_aliases.json 路径")
    p_check.add_argument("--include-all-models", action="store_true", help="匹配所有非空模型")
    p_check.set_defaults(func=_cmd_check_model)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主入口。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "func"):
        return int(args.func(args))
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
