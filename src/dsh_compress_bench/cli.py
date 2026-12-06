"""dsh-compress-bench 命令行入口。"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from . import __version__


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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主入口。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    _ = args
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
