"""dsh-compress-bench 命令行入口。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence

from . import __version__
from .model_filter import ModelFilter
from .parser import SessionScanSummary, discover_session_files, parse_session_steps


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

    p_check = sub.add_parser(
        "check-model",
        help="测试一个或多个模型别名是否命中 DeepSeek 过滤规则",
    )
    p_check.add_argument("models", nargs="+", help="待检测的模型名称列表")
    p_check.add_argument("--model-config", default=None, help="自定义 model_aliases.json 路径")
    p_check.add_argument(
        "--include-all-models",
        action="store_true",
        help="跳过模型过滤，匹配所有非空模型",
    )
    p_check.set_defaults(func=_cmd_check_model)

    p_scan = sub.add_parser(
        "scan",
        help="扫描 dsh 会话目录并输出脱敏后的会话与请求数统计（含 Subagent 与分叉去重）",
    )
    p_scan.add_argument("sessions_dir", help="dsh sessions 目录路径（如 ~/.dsh/sessions）")
    p_scan.add_argument("--model-config", default=None, help="自定义 model_aliases.json 路径")
    p_scan.add_argument(
        "--include-all-models",
        action="store_true",
        help="统计所有模型（不限于 DeepSeek）",
    )
    p_scan.set_defaults(func=_cmd_scan)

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
