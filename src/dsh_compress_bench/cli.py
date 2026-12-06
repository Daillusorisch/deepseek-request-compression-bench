"""dsh-compress-bench 命令行入口。"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from . import __version__
from .model_filter import ModelFilter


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
