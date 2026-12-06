"""CLI 端到端分析、多机合并与报告导出集成测试（纯合成数据）。"""

from __future__ import annotations

import json
from pathlib import Path

from dsh_compress_bench.cli import main
from dsh_compress_bench.zstd_compat import compress as zstd_compress


def _make_synthetic_session(path: Path, depth: int, model: str, steps: int = 4) -> None:
    events: list[dict] = [
        {"type": "session", "version": 4, "id": f"syn-{depth}", "delegationDepth": depth, "isSeeded": False},
        {
            "type": "request/header",
            "seq": 0,
            "data": {
                "header": {
                    "config": {"provider": "deepseek-official", "model": model, "reasoningEffort": "high"},
                    "tools": [
                        {
                            "name": "bash",
                            "description": "Execute a shell command in workspace.",
                            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                        }
                    ],
                }
            },
        },
        {
            "type": "system/message",
            "seq": 1,
            "surfaceOp": "append",
            "data": {"turn": 1, "step": 1, "message": {"role": "system", "content": [{"type": "text", "text": "Synthetic system prompt."}]}},
        },
    ]
    seq = 2
    for i in range(steps):
        events.append(
            {
                "type": "user/message",
                "seq": seq,
                "surfaceOp": "append",
                "data": {"role": "user", "content": [{"type": "text", "text": f"步骤 {i}: 合成测试输入文本，验证请求压缩管线。"}]},
            }
        )
        seq += 1
        events.append(
            {
                "type": "assistant/message",
                "seq": seq,
                "surfaceOp": "append",
                "data": {
                    "turn": 1,
                    "step": i + 1,
                    "usage": {
                        "inputTokens": 400 + i * 200,
                        "cacheReadTokens": i * 1500,
                        "outputTokens": 120,
                        "totalTokens": 520 + i * 1700,
                    },
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "reasoning", "text": f"第 {i} 步推理：构造 JSON 请求并检验工具输出。" * 3},
                            {"type": "tool-call", "id": f"tc_{depth}_{i}", "name": "bash", "arguments": "{\"cmd\":\"echo ok\"}"},
                        ],
                    },
                },
            }
        )
        seq += 1
        events.append(
            {
                "type": "tool/result",
                "seq": seq,
                "surfaceOp": "append",
                "data": {
                    "turn": 1,
                    "step": i + 1,
                    "message": {
                        "role": "tool",
                        "toolCallId": f"tc_{depth}_{i}",
                        "content": [{"type": "text", "text": f"synthetic tool output line {i}\n" * 20}],
                    },
                },
            }
        )
        seq += 1

    raw = "\n".join(json.dumps(e, ensure_ascii=False) for e in events).encode("utf-8") + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(zstd_compress(raw, level=3))


def test_cli_analyze_merge_and_report_e2e(tmp_path: Path) -> None:
    host_a = tmp_path / "host_a"
    host_b = tmp_path / "host_b"
    _make_synthetic_session(host_a / "s1" / "session.v4.jsonl.zstd", depth=0, model="deepseek-flash", steps=3)
    _make_synthetic_session(host_a / "s2" / "session.v4.jsonl.zstd", depth=1, model="mistral/deepseek-v4-1-flash-1017", steps=2)
    _make_synthetic_session(host_b / "s3" / "session.v4.jsonl.zstd", depth=0, model="deepseek-v4-pro", steps=4)

    out_a = tmp_path / "out_a.json"
    out_b = tmp_path / "out_b.json"
    merged_json = tmp_path / "merged.json"
    merged_md = tmp_path / "merged.md"
    csv_dir = tmp_path / "csv"

    assert (
        main(
            [
                "analyze",
                "--sessions-dir",
                str(host_a),
                "--host-label",
                "node-a",
                "--workers",
                "1",
                "--dense-gzip-levels",
                "1,6",
                "--dense-zstd-levels",
                "1,3",
                "-o",
                str(out_a),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "analyze",
                "--sessions-dir",
                str(host_b),
                "--host-label",
                "node-b",
                "--workers",
                "1",
                "--dense-gzip-levels",
                "1,6",
                "--dense-zstd-levels",
                "1,3",
                "-o",
                str(out_b),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "merge",
                str(out_a),
                str(out_b),
                "-o",
                str(merged_json),
                "-m",
                str(merged_md),
                "--csv-dir",
                str(csv_dir),
                "--strip-merge-state",
            ]
        )
        == 0
    )

    merged = json.loads(merged_json.read_text(encoding="utf-8"))
    assert merged["anonymized"] is True
    assert merged["totals"]["requests"] == 9
    assert merged["totals"]["subagent_requests"] == 2
    assert "_merge_state" not in merged
    # 确认输出 JSON 不包含临时目录路径或合成原文
    raw_text = merged_json.read_text(encoding="utf-8")
    assert "Synthetic system prompt" not in raw_text
    assert "synthetic tool output" not in raw_text
    assert str(tmp_path) not in raw_text

    assert merged_md.is_file()
    assert (csv_dir / "context_buckets.csv").is_file()
    assert (csv_dir / "dense_levels.csv").is_file()
