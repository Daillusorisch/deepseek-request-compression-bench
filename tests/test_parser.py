"""dsh v0/v3/v4 会话日志解析器单元测试（使用完全人工合成数据）。"""

from __future__ import annotations

import json
from pathlib import Path

from dsh_compress_bench.cli import main
from dsh_compress_bench.model_filter import ModelFilter
from dsh_compress_bench.parser import (
    SessionScanSummary,
    discover_session_files,
    parse_session_steps,
)
from dsh_compress_bench.zstd_compat import compress as zstd_compress


def _write_zstd_jsonl(path: Path, events: list[dict]) -> None:
    raw = "\n".join(json.dumps(e, ensure_ascii=False) for e in events).encode("utf-8") + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(zstd_compress(raw, level=3))


def test_discover_deduplicates_multi_version_and_ignores_lock(tmp_path: Path) -> None:
    d1 = tmp_path / "ws" / "sess-a"
    d1.mkdir(parents=True)
    (d1 / "session.lock").write_text("1234", encoding="utf-8")
    _write_zstd_jsonl(d1 / "session.jsonl.zstd", [{"type": "session", "version": 0}])
    _write_zstd_jsonl(d1 / "session.v3.jsonl.zstd", [{"type": "session", "version": 3}])
    _write_zstd_jsonl(d1 / "session.v4.jsonl.zstd", [{"type": "session", "version": 4}])

    d2 = tmp_path / "ws" / "sess-b"
    d2.mkdir(parents=True)
    _write_zstd_jsonl(d2 / "session.v3.jsonl.zstd", [{"type": "session", "version": 3}])

    discovered = discover_session_files(tmp_path)
    assert len(discovered) == 2
    by_dir = {item.path.parent.name: item for item in discovered}
    assert by_dir["sess-a"].version_hint == 4
    assert by_dir["sess-b"].version_hint == 3


def test_surface_op_replace_and_model_switch_and_subagent(tmp_path: Path) -> None:
    events = [
        {"type": "session", "version": 4, "id": "syn-sub-1", "delegationDepth": 1, "isSeeded": False},
        {
            "type": "request/header",
            "seq": 0,
            "data": {
                "header": {
                    "config": {"provider": "hifuucc", "model": "mistral/deepseek-v4-1-flash-1017", "maxTokens": 64000},
                    "tools": [{"name": "bash", "description": "Run shell", "parameters": {"type": "object"}}],
                }
            },
        },
        {
            "type": "system/message",
            "seq": 1,
            "surfaceOp": "append",
            "data": {"turn": 1, "step": 1, "message": {"role": "system", "content": [{"type": "text", "text": "sys v1"}]}},
        },
        {
            "type": "user/message",
            "seq": 2,
            "surfaceOp": "append",
            "data": {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        },
        {
            "type": "assistant/message",
            "seq": 3,
            "surfaceOp": "append",
            "data": {
                "turn": 1,
                "step": 1,
                "usage": {"inputTokens": 100, "cacheReadTokens": 900, "outputTokens": 50, "totalTokens": 1050},
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "reasoning", "text": "thinking..."},
                        {"type": "tool-call", "id": "call_1", "name": "bash", "arguments": "{\"cmd\":\"ls\"}"},
                    ],
                },
            },
        },
        {
            "type": "tool/result",
            "seq": 4,
            "surfaceOp": "append",
            "data": {
                "turn": 1,
                "step": 1,
                "message": {"role": "tool", "toolCallId": "call_1", "content": [{"type": "text", "text": "file1\nfile2"}]},
            },
        },
        # 模拟系统提示词覆盖 (replace seq 1..1)
        {
            "type": "system/message",
            "seq": 5,
            "surfaceOp": {"op": "replace", "startSeq": 1, "endSeq": 1},
            "data": {"turn": 1, "step": 2, "message": {"role": "system", "content": [{"type": "text", "text": "sys v2"}]}},
        },
        # 切换到被排除的 stealth/ox-alpha (GLM)
        {
            "type": "request/header",
            "seq": 6,
            "data": {"header": {"config": {"provider": "openrouter", "model": "stealth/ox-alpha"}}},
        },
        {
            "type": "assistant/message",
            "seq": 7,
            "surfaceOp": "append",
            "data": {
                "turn": 1,
                "step": 2,
                "usage": {"inputTokens": 500, "outputTokens": 20, "totalTokens": 520},
                "message": {"role": "assistant", "content": [{"type": "text", "text": "glm reply"}]},
            },
        },
        # 再切换回 deepseek-flash
        {
            "type": "request/header",
            "seq": 8,
            "data": {"header": {"config": {"provider": "deepseek-official", "model": "deepseek-flash"}}},
        },
        {
            "type": "user/message",
            "seq": 9,
            "surfaceOp": "append",
            "data": {"role": "user", "content": [{"type": "text", "text": "continue"}]},
        },
        {
            "type": "assistant/message",
            "seq": 10,
            "surfaceOp": "append",
            "data": {
                "turn": 2,
                "step": 1,
                "usage": {"inputTokens": 200, "cacheReadTokens": 1800, "outputTokens": 40, "totalTokens": 2040},
                "message": {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
            },
        },
    ]
    log_path = tmp_path / "syn-sub-1" / "session.v4.jsonl.zstd"
    _write_zstd_jsonl(log_path, events)

    mf = ModelFilter.load()
    summary = SessionScanSummary()
    ds = discover_session_files(tmp_path)[0]
    steps = list(parse_session_steps(ds, mf, summary_out=summary))

    assert summary.is_subagent is True
    assert summary.matched_steps == 2
    assert summary.skipped_unmatched_model_steps == 1
    assert steps[0].model_family == "deepseek-v4.1-flash"
    assert len(steps[0].messages) == 2  # sys v1 + user
    assert steps[0].usage.prompt_tokens == 1000
    assert steps[1].model_family == "deepseek-flash"
    # surface[0] 已被 replace 为 sys v2
    assert steps[1].messages[0]["content"][0]["text"] == "sys v2"
    # 包含之前的 assistant + tool + ox-alpha assistant + user
    assert len(steps[1].messages) == 6


def test_seeded_session_skips_inherited_steps_but_keeps_context(tmp_path: Path) -> None:
    events = [
        {"type": "session", "version": 4, "id": "syn-fork", "delegationDepth": 0, "isSeeded": True},
        {
            "type": "request/header",
            "seq": 0,
            "data": {"header": {"config": {"provider": "deepseek-official", "model": "deepseek-v4-pro"}}},
        },
        {
            "type": "user/message",
            "seq": 1,
            "surfaceOp": "append",
            "data": {"role": "user", "content": [{"type": "text", "text": "old question"}]},
        },
        {
            "type": "assistant/message",
            "seq": 2,
            "surfaceOp": "append",
            "data": {
                "turn": 1,
                "step": 1,
                "usage": {"inputTokens": 50, "outputTokens": 10, "totalTokens": 60},
                "message": {"role": "assistant", "content": [{"type": "text", "text": "old answer"}]},
            },
        },
        {"type": "session/end-seed", "seq": 3, "data": {"inherited": True}},
        {
            "type": "user/message",
            "seq": 4,
            "surfaceOp": "append",
            "data": {"role": "user", "content": [{"type": "text", "text": "new question after fork"}]},
        },
        {
            "type": "assistant/message",
            "seq": 5,
            "surfaceOp": "append",
            "data": {
                "turn": 2,
                "step": 1,
                "usage": {"inputTokens": 30, "cacheReadTokens": 100, "outputTokens": 20, "totalTokens": 150},
                "message": {"role": "assistant", "content": [{"type": "text", "text": "new answer"}]},
            },
        },
        {"type": "session/end-seed", "seq": 6, "data": {}},
    ]
    log_path = tmp_path / "syn-fork" / "session.v4.jsonl.zstd"
    _write_zstd_jsonl(log_path, events)

    mf = ModelFilter.load()
    summary = SessionScanSummary()
    steps = list(parse_session_steps(discover_session_files(tmp_path)[0], mf, summary_out=summary))

    assert summary.skipped_inherited_steps == 1
    assert summary.matched_steps == 1
    assert len(steps) == 1
    assert steps[0].seq == 5
    # 上下文仍完整保留继承来的 2 条消息 + 新 user 消息
    assert len(steps[0].messages) == 3


def test_v0_wrapper_tool_result_and_cli_scan(tmp_path: Path, capsys) -> None:
    events = [
        {"type": "session", "version": 0, "id": "syn-v0", "delegationDepth": 0},
        {
            "type": "request/header",
            "seq": 0,
            "data": {
                "header": {
                    "config": {"provider": "deepseek-official", "model": "deepseek-v4-pro"},
                    "system": "Legacy v0 system prompt",
                }
            },
        },
        {
            "type": "user/message",
            "seq": 1,
            "surfaceOp": "append",
            "data": {"role": "user", "content": [{"type": "text", "text": "run tool"}]},
        },
        {
            "type": "assistant/message",
            "seq": 2,
            "surfaceOp": "append",
            "data": {
                "turn": 1,
                "step": 1,
                "usage": {"inputTokens": 40, "outputTokens": 10, "totalTokens": 50},
                "message": {
                    "role": "assistant",
                    "content": [{"type": "tool-call", "id": "tc1", "name": "bash", "arguments": "{}"}],
                },
            },
        },
        {
            "type": "tool/result",
            "seq": 3,
            "surfaceOp": "append",
            "data": {
                "turn": 1,
                "step": 1,
                "message": {
                    "source": {"kind": "tool", "callId": "tc1"},
                    "content": [
                        {
                            "type": "tool-result",
                            "toolCallId": "tc1",
                            "content": [{"type": "text", "text": "ok output"}],
                        }
                    ],
                },
            },
        },
        {
            "type": "assistant/message",
            "seq": 4,
            "surfaceOp": "append",
            "data": {
                "turn": 1,
                "step": 2,
                "usage": {"inputTokens": 80, "outputTokens": 10, "totalTokens": 90},
                "message": {"role": "assistant", "content": [{"type": "text", "text": "all good"}]},
            },
        },
    ]
    _write_zstd_jsonl(tmp_path / "syn-v0" / "session.jsonl.zstd", events)

    mf = ModelFilter.load()
    steps = list(parse_session_steps(discover_session_files(tmp_path)[0], mf))
    assert len(steps) == 2
    tool_msg = steps[1].messages[-1]
    assert tool_msg["role"] == "tool"
    assert tool_msg["toolCallId"] == "tc1"
    assert tool_msg["content"][0]["text"] == "ok output"

    rc = main(["scan", str(tmp_path)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["matched_api_requests"] == 2
    assert out["requests_by_model_family"]["deepseek-v4-pro"] == 2
