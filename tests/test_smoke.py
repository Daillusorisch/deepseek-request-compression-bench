"""项目脚手架与 CLI 冒烟测试。"""

from __future__ import annotations

import json
from pathlib import Path

from dsh_compress_bench import __version__
from dsh_compress_bench.cli import build_parser, main


def test_version_and_cli_help(capsys) -> None:
    assert __version__ == "0.1.0"
    rc = main([])
    assert rc == 0
    captured = capsys.readouterr()
    assert "dsh-compress-bench" in captured.out


def test_parser_builds() -> None:
    parser = build_parser()
    assert parser.prog == "dsh-compress-bench"


def test_model_aliases_config_valid() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config" / "model_aliases.json"
    data = json.loads(config_path.read_text(encoding="utf-8"))
    assert "deepseek-flash" in data["include_exact"]
    assert "stealth/ox-alpha" in data["exclude_exact"]
