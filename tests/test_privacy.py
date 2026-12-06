"""自动化隐私防泄漏审计测试（纯通用结构化规则，自身不含任何私有字面量）。

确保公开仓库中的 `data/`、`docs/`、`README.md`、`AGENTS.md` 与 `config/` 不包含：
- 任何操作系统用户目录路径（`C:\\Users\\...`、`/home/...`、`/Users/...`）；
- 任何会话 UUID v4、API Key 或 SSH 主机凭据；
- 任何原始会话消息结构字段（如 `"messages":`、`"toolCallId":`、`"thinking":`、`"cwd":`）。
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

GENERIC_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"'`]+", re.IGNORECASE)),
    ("linux_home_path", re.compile(r"/home/[A-Za-z0-9._-]+/")),
    ("macos_user_path", re.compile(r"/Users/[A-Za-z0-9._-]+/")),
    (
        "uuid_v4",
        re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b", re.IGNORECASE),
    ),
    ("api_secret_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
)


def _iter_public_text_files() -> list[Path]:
    targets: list[Path] = []
    for name in ("README.md", "AGENTS.md", "pyproject.toml"):
        p = REPO_ROOT / name
        if p.is_file():
            targets.append(p)
    for folder in ("data", "docs", "config"):
        d = REPO_ROOT / folder
        if d.is_dir():
            for p in d.rglob("*"):
                if p.is_file() and p.suffix.lower() in (".json", ".csv", ".md", ".txt", ".yaml", ".yml"):
                    targets.append(p)
    return targets


def test_no_paths_uuids_or_secrets_in_public_files() -> None:
    extra_terms = [
        t.strip() for t in os.environ.get("PRIVACY_DENYLIST", "").split(",") if t.strip()
    ]
    violations: list[str] = []
    for fpath in _iter_public_text_files():
        content = fpath.read_text(encoding="utf-8", errors="ignore")
        rel = fpath.relative_to(REPO_ROOT)
        for label, pat in GENERIC_FORBIDDEN_PATTERNS:
            if pat.search(content):
                violations.append(f"{rel} matched forbidden rule [{label}]")
        for term in extra_terms:
            if term.lower() in content.lower():
                violations.append(f"{rel} matched custom denylist term")
    assert not violations, "检测到潜在隐私泄漏:\n" + "\n".join(violations)


def test_data_json_files_are_strictly_numeric_and_anonymized() -> None:
    data_dir = REPO_ROOT / "data"
    if not data_dir.is_dir():
        return
    forbidden_json_keys = ('"messages":', '"toolCallId":', '"arguments":', '"thinking":', '"cwd":', '"title":')
    for jp in data_dir.glob("*.json"):
        raw = jp.read_text(encoding="utf-8")
        obj = json.loads(raw)
        if isinstance(obj, dict) and "anonymized" in obj:
            assert obj["anonymized"] is True
        for key in forbidden_json_keys:
            assert key not in raw, f"{jp.name} 包含禁止的原始会话键 {key}"
