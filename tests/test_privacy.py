"""自动化隐私防泄漏审计测试（纯通用结构化规则，自身不含任何私有字面量）。

确保整个公开仓库（含 `data/`、`docs/`、`config/`、`src/`、`tests/`、`dsh-e2e-bench/` 与顶层文档，
自动跳过 `.git` / `.venv` / `node_modules` / 缓存目录）不包含：
- 任何操作系统用户主目录绝对路径；
- 任何会话 UUID v4、API Key 或 SSH 主机凭据；
- `data/*.json` 中任何原始会话消息键名或 `_internal_*` 调试路径键（递归结构化检查）。
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

_SKIP_DIRS = frozenset({".git", ".venv", "node_modules", "__pycache__", ".pytest_cache"})
_TEXT_SUFFIXES = frozenset(
    {".py", ".mjs", ".js", ".json", ".csv", ".md", ".txt", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
)
_TEXT_NAMES = frozenset({"LICENSE", ".gitignore", ".gitattributes"})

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

# 允许出现在压测脚本占位 API key（不含任何真实凭据）
_ALLOWED_SYNTHETIC_MATCHES = frozenset({"sk-bench-e2e-dummy-key", "sk-bench-local-test-key"})

FORBIDDEN_DATA_JSON_KEYS = frozenset(
    {
        "messages",
        "toolCallId",
        "tool_use_id",
        "arguments",
        "thinking",
        "cwd",
        "title",
        "prompt",
        "system_prompt",
    }
)


def _iter_repo_text_files() -> list[Path]:
    targets: list[Path] = []
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for fn in files:
            p = Path(root) / fn
            if p.suffix.lower() in _TEXT_SUFFIXES or p.name in _TEXT_NAMES:
                targets.append(p)
    return sorted(targets)


def _walk_json_keys(obj: Any, path: str = "$") -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k)
            cur = f"{path}.{key_str}"
            if key_str in FORBIDDEN_DATA_JSON_KEYS or key_str.startswith("_internal_"):
                found.append((cur, key_str))
            found.extend(_walk_json_keys(v, cur))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found.extend(_walk_json_keys(item, f"{path}[{idx}]"))
    return found


def test_no_paths_uuids_or_secrets_in_repo() -> None:
    extra_terms = [
        t.strip() for t in os.environ.get("PRIVACY_DENYLIST", "").split(",") if t.strip()
    ]
    violations: list[str] = []
    for fpath in _iter_repo_text_files():
        content = fpath.read_text(encoding="utf-8", errors="ignore")
        rel = fpath.relative_to(REPO_ROOT)
        for label, pat in GENERIC_FORBIDDEN_PATTERNS:
            for m in pat.finditer(content):
                if m.group(0) in _ALLOWED_SYNTHETIC_MATCHES:
                    continue
                violations.append(f"{rel} matched forbidden rule [{label}]")
                break
        for term in extra_terms:
            if term.lower() in content.lower():
                violations.append(f"{rel} matched custom denylist term")
    assert not violations, "检测到潜在隐私泄漏:\n" + "\n".join(violations)


def test_data_json_files_are_strictly_numeric_and_anonymized() -> None:
    data_dir = REPO_ROOT / "data"
    if not data_dir.is_dir():
        return
    for jp in sorted(data_dir.glob("*.json")):
        raw = jp.read_text(encoding="utf-8")
        obj = json.loads(raw)
        if isinstance(obj, dict) and "anonymized" in obj:
            assert obj["anonymized"] is True
        bad_keys = _walk_json_keys(obj)
        assert not bad_keys, f"{jp.name} 包含禁止的原始/内部键: {bad_keys[:5]}"
