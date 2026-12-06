"""DeepSeek 多提供商模型别名过滤器单元测试。"""

from __future__ import annotations

import json

import pytest

from dsh_compress_bench.cli import main
from dsh_compress_bench.model_filter import ModelFilter


@pytest.mark.parametrize(
    ("model", "expected_family"),
    [
        ("opendesign/deepseek-v4.1-flash", "deepseek-v4.1-flash"),
        ("mistral/deepseek-v4-1-flash-1017", "deepseek-v4.1-flash"),
        ("opendesign/deepseek-v4-flash", "deepseek-v4-flash"),
        ("wkbd/deepseek-v4-flash", "deepseek-v4-flash"),
        ("deepseek-v4-flash", "deepseek-v4-flash"),
        ("deepseek-v4-pro", "deepseek-v4-pro"),
        ("deepseek/deepseek-v4-pro", "deepseek-v4-pro"),
        ("deepseek-flash", "deepseek-flash"),
        ("deepseek/deepseek-flash", "deepseek-flash"),
        ("deepseek-chat", "deepseek-other"),
        ("deepseek-reasoner", "deepseek-other"),
        ("provider-x/deepseek-v4.1-flash-preview", "deepseek-v4.1-flash"),
    ],
)
def test_deepseek_aliases_included(model: str, expected_family: str) -> None:
    mf = ModelFilter.load()
    res = mf.match(model)
    assert res.matched is True
    assert res.family == expected_family


@pytest.mark.parametrize(
    "model",
    [
        "stealth/ox-alpha",
        "ox-alpha",
        "mistral/zai-glm-5-4",
        "mistral/zai-glm-5-3",
        "wkbd/glm-5.3-flash",
        "subq/subq-savant-1.4",
        "mistral/mistral-medium-3.5",
        "openai/gpt-6-astra",
        "gpt-5.6-terra",
        "",
        None,
    ],
)
def test_non_deepseek_models_excluded(model: str | None) -> None:
    mf = ModelFilter.load()
    res = mf.match(model)
    assert res.matched is False
    assert res.family is None


def test_include_all_models_override() -> None:
    mf = ModelFilter.load(include_all=True)
    assert mf.match("stealth/ox-alpha").matched is True
    assert mf.match("openai/gpt-6-astra").family == "other"
    assert mf.match("").matched is False


def test_cli_check_model(capsys) -> None:
    rc = main(["check-model", "deepseek-flash", "stealth/ox-alpha"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out[0]["matched"] is True
    assert out[0]["family"] == "deepseek-flash"
    assert out[1]["matched"] is False
