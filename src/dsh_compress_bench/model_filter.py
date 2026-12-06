"""DeepSeek 多提供商模型别名匹配与家族归类模块（Step 级过滤）。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_DICT: dict[str, Any] = {
    "include_exact": [
        "deepseek-flash",
        "deepseek/deepseek-flash",
        "deepseek-v4-flash",
        "opendesign/deepseek-v4-flash",
        "wkbd/deepseek-v4-flash",
        "opendesign/deepseek-v4.1-flash",
        "mistral/deepseek-v4-1-flash-1017",
        "deepseek-v4-pro",
        "deepseek/deepseek-v4-pro",
        "deepseek-chat",
        "deepseek-reasoner",
    ],
    "include_patterns": [
        r"(^|/)deepseek(-v4(\.1|-1)?-(flash|pro)|-flash|-chat|-reasoner)([-._].*)?$",
    ],
    "exclude_exact": [
        "stealth/ox-alpha",
    ],
    "exclude_patterns": [
        r"(^|/)ox-alpha$",
        r"glm",
        r"gpt-",
        r"mistral-medium",
        r"savant",
    ],
    "family_rules": [
        {"family": "deepseek-v4.1-flash", "pattern": r"deepseek-v4(\.1|-1)-flash"},
        {"family": "deepseek-v4-flash", "pattern": r"deepseek-v4-flash"},
        {"family": "deepseek-v4-pro", "pattern": r"deepseek-v4-pro"},
        {"family": "deepseek-flash", "pattern": r"(^|/)deepseek-flash$"},
        {"family": "deepseek-other", "pattern": r"deepseek"},
    ],
}


@dataclass(frozen=True)
class ModelMatch:
    """单次模型名称匹配结果。"""

    matched: bool
    family: str | None
    normalized_model: str
    reason: str


class ModelFilter:
    """支持多提供商别名、排除优先与家族归类的模型过滤器。"""

    def __init__(
        self,
        include_exact: set[str],
        include_patterns: list[re.Pattern[str]],
        exclude_exact: set[str],
        exclude_patterns: list[re.Pattern[str]],
        family_rules: list[tuple[str, re.Pattern[str]]],
        include_all: bool = False,
    ) -> None:
        self.include_exact = include_exact
        self.include_patterns = include_patterns
        self.exclude_exact = exclude_exact
        self.exclude_patterns = exclude_patterns
        self.family_rules = family_rules
        self.include_all = include_all

    @classmethod
    def from_dict(cls, cfg: dict[str, Any], include_all: bool = False) -> ModelFilter:
        return cls(
            include_exact={m.strip().lower() for m in cfg.get("include_exact", [])},
            include_patterns=[
                re.compile(p, re.IGNORECASE) for p in cfg.get("include_patterns", [])
            ],
            exclude_exact={m.strip().lower() for m in cfg.get("exclude_exact", [])},
            exclude_patterns=[
                re.compile(p, re.IGNORECASE) for p in cfg.get("exclude_patterns", [])
            ],
            family_rules=[
                (rule["family"], re.compile(rule["pattern"], re.IGNORECASE))
                for rule in cfg.get("family_rules", [])
            ],
            include_all=include_all,
        )

    @classmethod
    def load(
        cls,
        config_path: str | Path | None = None,
        include_all: bool = False,
    ) -> ModelFilter:
        """加载模型别名配置；未指定路径时优先读取仓库 `config/model_aliases.json`。"""
        if config_path is not None:
            raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
            return cls.from_dict(raw, include_all=include_all)

        repo_default = Path(__file__).resolve().parents[2] / "config" / "model_aliases.json"
        if repo_default.is_file():
            raw = json.loads(repo_default.read_text(encoding="utf-8"))
            return cls.from_dict(raw, include_all=include_all)

        return cls.from_dict(DEFAULT_CONFIG_DICT, include_all=include_all)

    def _classify_family(self, normalized: str) -> str:
        for family, pattern in self.family_rules:
            if pattern.search(normalized):
                return family
        return "other"

    def match(self, model: str | None, provider: str | None = None) -> ModelMatch:
        """判断给定模型名（与可选 provider）是否纳入 DeepSeek 统计口径。"""
        _ = provider
        normalized = (model or "").strip().lower()
        if not normalized:
            return ModelMatch(False, None, "", "empty_model")

        if self.include_all:
            return ModelMatch(True, self._classify_family(normalized), normalized, "include_all")

        if normalized in self.exclude_exact:
            return ModelMatch(False, None, normalized, "exclude_exact")

        for pat in self.exclude_patterns:
            if pat.search(normalized):
                return ModelMatch(False, None, normalized, f"exclude_pattern:{pat.pattern}")

        if normalized in self.include_exact:
            return ModelMatch(True, self._classify_family(normalized), normalized, "include_exact")

        for pat in self.include_patterns:
            if pat.search(normalized):
                return ModelMatch(
                    True, self._classify_family(normalized), normalized, f"include_pattern:{pat.pattern}"
                )

        return ModelMatch(False, None, normalized, "not_matched")
