"""针对静态 Review 发现项的回归与边界单元测试（覆盖配置一致性、解析器、回退、合并与渲染）。"""

from __future__ import annotations

import json
import subprocess
import warnings
from pathlib import Path

import pytest

from dsh_compress_bench import zstd_compat
from dsh_compress_bench.anonymizer import _assert_no_internal_keys, analyze_sessions_directory, merge_reports
from dsh_compress_bench.model_filter import DEFAULT_CONFIG_DICT, ModelFilter
from dsh_compress_bench.parser import DiscoveredSession, SessionScanSummary, _apply_surface_op, parse_session_steps
from dsh_compress_bench.payload_builder import build_dsh_request_body_from_parts
from dsh_compress_bench.report import export_csv_tables, render_markdown_report
from dsh_compress_bench.scaling import (
    DeduplicatedCorpusPool,
    _sanitize_dsh_messages_for_adapter,
    build_dsh_native_input,
    build_extreme_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_model_alias_default_dict_matches_config_json() -> None:
    """防止 ModelFilter 内置默认字典与 config/model_aliases.json 漂移（C1）。"""
    cfg_path = REPO_ROOT / "config" / "model_aliases.json"
    disk_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    disk_rules = {k: v for k, v in disk_cfg.items() if k != "description"}
    assert DEFAULT_CONFIG_DICT == disk_rules


def test_replace_surface_op_evicts_obsolete_messages() -> None:
    """surfaceOp=replace 覆盖区间后，不再被引用的旧消息应从字典清理释放内存（B2）。"""
    surface_seqs = [1, 2, 3, 4]
    msgs = {
        1: {"role": "user", "content": [{"type": "text", "text": "a"}]},
        2: {"role": "assistant", "content": [{"type": "text", "text": "b"}]},
        3: {"role": "user", "content": [{"type": "text", "text": "c"}]},
        4: {"role": "assistant", "content": [{"type": "text", "text": "d"}]},
    }
    ev = {
        "type": "user/message",
        "seq": 5,
        "surfaceOp": {"op": "replace", "startSeq": 2, "endSeq": 3},
        "data": {"message": {"role": "user", "content": [{"type": "text", "text": "summary"}]}},
    }
    _apply_surface_op(surface_seqs, msgs, ev)
    assert surface_seqs == [1, 5, 4]
    assert 2 not in msgs and 3 not in msgs
    assert 1 in msgs and 5 in msgs and 4 in msgs


def test_seeded_session_missing_end_seed_emits_warning(tmp_path: Path) -> None:
    """isSeeded=true 但截断缺失 session/end-seed 时应发出 UserWarning 并标记 summary（B2'）。"""
    sess_file = tmp_path / "session.v4.jsonl"
    events = [
        {"type": "session/header", "version": 4, "delegationDepth": 0, "isSeeded": True},
        {"type": "request/header", "seq": 1, "data": {"header": {"config": {"provider": "deepseek", "model": "deepseek-flash"}}}},
        {"type": "user/message", "seq": 2, "surfaceOp": "append", "data": {"message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}}},
        {
            "type": "assistant/message",
            "seq": 3,
            "surfaceOp": "append",
            "data": {"message": {"role": "assistant", "content": [{"type": "text", "text": "hello"}]}, "usage": {"inputTokens": 100}},
        },
    ]
    sess_file.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    ds = DiscoveredSession(path=sess_file, version_hint=4, is_compressed=False, file_size_bytes=sess_file.stat().st_size)
    summary = SessionScanSummary()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        steps = list(parse_session_steps(ds, ModelFilter.load(), summary_out=summary))
    assert len(steps) == 1
    assert summary.missing_seed_cutoff is True
    assert any("session/end-seed" in str(w.message) for w in caught)


def test_replay_signature_validates_block_length_and_type() -> None:
    """replayState.blocks 与 content 长度或类型不匹配时应安全降级不挂载错位签名（B4）。"""
    bad_len_msg = {
        "role": "assistant",
        "source": {
            "kind": "model",
            "model": "deepseek-flash",
            "replayState": {
                "response": {"kind": "deepseek-messages", "version": 1, "model": "deepseek-flash"},
                "blocks": [{"type": "reasoning", "signature": "sig_wrong_len"}],
            },
        },
        "content": [
            {"type": "reasoning", "text": "think"},
            {"type": "text", "text": "answer"},
        ],
    }
    bad_type_msg = {
        "role": "assistant",
        "source": {
            "kind": "model",
            "model": "deepseek-flash",
            "replayState": {
                "response": {"kind": "deepseek-messages", "version": 1, "model": "deepseek-flash"},
                "blocks": [{"type": "text"}, {"type": "reasoning", "signature": "sig_wrong_type"}],
            },
        },
        "content": [
            {"type": "reasoning", "text": "think"},
            {"type": "text", "text": "answer"},
        ],
    }
    good_msg = {
        "role": "assistant",
        "source": {
            "kind": "model",
            "model": "deepseek-flash",
            "replayState": {
                "response": {"kind": "deepseek-messages", "version": 1, "model": "deepseek-flash"},
                "blocks": [{"type": "reasoning", "signature": "sig_ok"}, {"type": "text"}],
            },
        },
        "content": [
            {"type": "reasoning", "text": "think"},
            {"type": "text", "text": "answer"},
        ],
    }
    user_msg = {"role": "user", "content": [{"type": "text", "text": "q"}]}

    body_bad_len, _ = build_dsh_request_body_from_parts({}, [user_msg, bad_len_msg], "deepseek-flash")
    assert "signature" not in body_bad_len["messages"][1]["content"][0]

    body_bad_type, _ = build_dsh_request_body_from_parts({}, [user_msg, bad_type_msg], "deepseek-flash")
    assert "signature" not in body_bad_type["messages"][1]["content"][0]

    body_good, _ = build_dsh_request_body_from_parts({}, [user_msg, good_msg], "deepseek-flash")
    assert body_good["messages"][1]["content"][0]["signature"] == "sig_ok"


def test_developer_update_after_assistant_flushes_after_next_user() -> None:
    """对齐官方 dsh-llm-deepseek：developer 更新缓冲到紧随其后的 user 轮次再 flush（B3）。"""
    history = [
        {"role": "user", "content": [{"type": "text", "text": "u1"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "a1"}]},
        {"role": "developer", "content": [{"type": "tool-addition", "toolName": "grep"}]},
        {"role": "user", "content": [{"type": "text", "text": "u2"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "a2"}]},
    ]
    body, _ = build_dsh_request_body_from_parts({}, history, "deepseek-flash")
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["user", "assistant", "user", "system", "assistant"]
    assert body["messages"][3]["content"][0]["type"] == "tool_addition"


def test_scaling_unique_exchange_ratio_and_native_input() -> None:
    """验证精确去重比例（未回绕=1.0、回绕<1.0）以及原生 dsh 输入清洗（B1/D）。"""
    pool = DeduplicatedCorpusPool.create()
    header = {"tools": [{"name": "bash", "description": "run", "parameters": {"type": "object"}}]}
    snapshot: list[dict] = [{"role": "system", "content": [{"type": "text", "text": "You are helpful."}]}]
    for i in range(4):
        snapshot.extend(
            [
                {"role": "user", "content": [{"type": "text", "text": f"task-{i} " + ("alpha " * 30)}]},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "reasoning", "text": f"think-{i} " + ("beta " * 20)},
                        {"type": "tool-call", "id": f"call_{i}", "name": "bash", "arguments": '{"cmd":"ls"}'},
                    ],
                },
                {"role": "tool", "toolCallId": f"call_{i}", "content": [{"type": "text", "text": f"out-{i}"}]},
            ]
        )
    pool.ingest_session_final_snapshot(header, snapshot)

    # 目标小于语料池总字节：无需回绕，unique_exchange_ratio == 1.0
    _, meta_small = build_extreme_payload(pool, target_tokens=300, bytes_per_token=3.5)
    assert meta_small["unique_exchange_ratio"] == 1.0
    assert meta_small["exchanges_unique"] == meta_small["exchanges_total"]

    # 目标远大于语料池总字节：发生回绕，unique_exchange_ratio < 1.0 且 exchanges_unique == pool_len
    _, meta_wrap = build_extreme_payload(pool, target_tokens=5000, bytes_per_token=3.5)
    assert meta_wrap["exchanges_unique"] == len(pool.unique_exchanges)
    assert meta_wrap["exchanges_total"] > len(pool.unique_exchanges)
    assert meta_wrap["unique_exchange_ratio"] < 1.0
    assert meta_wrap["pool_covered_target"] is False

    # 验证 build_dsh_native_input 与孤立 tool 清洗
    native = build_dsh_native_input(pool, label="test-10K", target_tokens=400, bytes_per_token=3.5)
    assert native["label"] == "test-10K"
    assert native["messages"][-1]["role"] == "user"
    assert len(native["tools"]) == 1

    sanitized = _sanitize_dsh_messages_for_adapter(
        [
            {"role": "tool", "toolCallId": "orphan", "content": [{"type": "text", "text": "drop me"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool-call", "id": "unmatched", "name": "bash", "arguments": "{}"},
                    {"type": "text", "text": "kept text"},
                ],
            },
        ]
    )
    assert all(m.get("toolCallId") != "orphan" for m in sanitized)
    assert sanitized[-1]["role"] == "user"


def test_zstd_compat_subprocess_fallback_error_handling(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """验证 zstd 子进程回退在缺可执行文件或非零退出码时明确报错（B6）。"""
    fake_file = tmp_path / "broken.zstd"
    fake_file.write_bytes(b"not-a-valid-zstd-stream")
    monkeypatch.setattr(zstd_compat, "_BACKEND", "none")

    def fake_popen_missing(*args, **kwargs):
        raise FileNotFoundError("zstd not found")

    monkeypatch.setattr(subprocess, "Popen", fake_popen_missing)
    with pytest.raises(RuntimeError, match="不存在 `zstd` 可执行文件"):
        with zstd_compat.open_zstd_read(fake_file) as fh:
            fh.read()

    class _FailProc:
        def __init__(self) -> None:
            import io

            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(b"corrupt zstd frame")

        def wait(self, timeout=None) -> int:
            return 39

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: _FailProc())
    with pytest.raises(RuntimeError, match="exit=39"):
        with zstd_compat.open_zstd_read(fake_file) as fh:
            fh.read()


def test_assert_no_internal_keys_and_merge_and_report(tmp_path: Path) -> None:
    """验证内部字段防泄漏断言、merge_reports 边界与 report.py 渲染导出（C2/D）。"""
    with pytest.raises(AssertionError, match="_internal_path"):
        _assert_no_internal_keys({"ok": 1, "nested": [{"_internal_path": "/secret"}]})

    with pytest.raises(ValueError):
        merge_reports([])

    fixtures_dir = REPO_ROOT / "tests" / "fixtures"
    rep = analyze_sessions_directory(fixtures_dir, host_label="unit-a", workers=1)
    rep_no_state = dict(rep)
    rep_no_state.pop("_merge_state", None)
    with pytest.raises(ValueError, match="_merge_state"):
        merge_reports([rep_no_state])

    rep_diff_pop = dict(rep)
    rep_diff_pop["population_levels"] = {"gzip": [1], "zstd": [3]}
    with pytest.raises(ValueError, match="population_levels"):
        merge_reports([rep, rep_diff_pop])

    merged = merge_reports([rep, rep])
    assert merged["totals"]["requests"] == rep["totals"]["requests"] * 2

    md = render_markdown_report(merged)
    assert "DeepSeek Harness" in md
    assert "全量 API 请求" in md

    csv_dir = tmp_path / "csv_out"
    export_csv_tables(merged, csv_dir)
    assert (csv_dir / "context_buckets.csv").is_file()
    dense_csv = csv_dir / "dense_levels.csv"
    assert dense_csv.is_file()
    assert "measured_on" in dense_csv.read_text(encoding="utf-8").splitlines()[0]
    assert len(merged["source_summaries"]) == 2
    assert "git_commit" in merged
    assert "observed_online_ttft_ms" in merged


def test_v4_pro_uses_top_level_system_override_not_in_history() -> None:
    """对齐官方 dsh-llm-deepseek DEFAULT_MODELS：deepseek-v4-pro 不走 in-history system update。"""
    history = [
        {"role": "system", "content": [{"type": "text", "text": "sys-v1"}]},
        {"role": "user", "content": [{"type": "text", "text": "u1"}]},
        {"role": "system", "content": [{"type": "text", "text": "sys-v2"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "a1"}]},
    ]
    body_flash, _ = build_dsh_request_body_from_parts({}, history, "deepseek-flash")
    assert body_flash["system"] == "sys-v1"
    assert [m["role"] for m in body_flash["messages"]] == ["user", "system", "assistant"]

    body_pro, _ = build_dsh_request_body_from_parts({}, history, "deepseek-v4-pro")
    assert body_pro["system"] == "sys-v2"
    assert [m["role"] for m in body_pro["messages"]] == ["user", "assistant"]


def test_parser_counts_bad_jsonl_lines_and_extracts_observed_ttft(tmp_path: Path) -> None:
    """坏 JSON 行应计入 bad_jsonl_lines，且 request/context 到首 chunk 时间差应记为 observed_ttft_ms。"""
    sess_file = tmp_path / "session.v4.jsonl"
    lines = [
        json.dumps({"type": "session/header", "version": 4, "delegationDepth": 0, "isSeeded": False}),
        "{this is corrupted json line",
        json.dumps({"type": "request/header", "seq": 1, "data": {"header": {"config": {"provider": "deepseek-official", "model": "deepseek-flash"}}}}),
        json.dumps({"type": "user/message", "seq": 2, "surfaceOp": "append", "data": {"message": {"role": "user", "content": [{"type": "text", "text": "hi"}]}}}),
        json.dumps({"type": "request/context", "seq": 3, "time": 1000000}),
        json.dumps({
            "type": "assistant/message",
            "seq": 4,
            "surfaceOp": "append",
            "time": 1001800,
            "data": {
                "message": {"role": "assistant", "content": [{"type": "text", "text": "hello"}]},
                "usage": {"inputTokens": 100},
                "stream": [{"type": "chunk", "time": 1001250, "chunk": {"type": "block-start"}}],
            },
        }),
    ]
    sess_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ds = DiscoveredSession(path=sess_file, version_hint=4, is_compressed=False, file_size_bytes=sess_file.stat().st_size)
    summary = SessionScanSummary()
    steps = list(parse_session_steps(ds, ModelFilter.load(), summary_out=summary))
    assert summary.bad_jsonl_lines == 1
    assert len(steps) == 1
    assert steps[0].observed_ttft_ms == 1250.0
