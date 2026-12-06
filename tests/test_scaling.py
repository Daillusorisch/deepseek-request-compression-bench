"""极限上下文去重语料构造与多轮累计建模单元测试。"""

from __future__ import annotations

from dsh_compress_bench.scaling import (
    DeduplicatedCorpusPool,
    build_extreme_payload,
    run_extreme_suite,
    simulate_agentic_session_upload,
)


def _make_synthetic_pool(num_exchanges: int = 40) -> DeduplicatedCorpusPool:
    pool = DeduplicatedCorpusPool.create()
    header = {
        "config": {"model": "deepseek-flash", "reasoningEffort": "high", "maxTokens": 256000},
        "tools": [
            {
                "name": "bash",
                "description": "Run shell command in sandbox.",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            }
        ],
    }
    messages: list[dict] = [
        {"role": "system", "content": [{"type": "text", "text": "System instructions for synthetic benchmark."}]}
    ]
    for i in range(num_exchanges):
        messages.append(
            {
                "role": "user",
                "content": [{"type": "text", "text": f"任务批次 #{i}: 审计文件 module_{i}.py 的吞吐与内存分配。"}],
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": [
                    {"type": "reasoning", "text": f"分析第 {i} 个模块的核心路径，检查循环和序列化开销。"},
                    {"type": "tool-call", "id": f"c_{i}", "name": "bash", "arguments": f"{{\"cmd\":\"pytest tests/test_{i}.py\"}}"},
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "toolCallId": f"c_{i}",
                "content": [
                    {
                        "type": "text",
                        "text": f"PASSED tests/test_{i}.py::test_case_{i} (latency={12 + i % 17}ms, rss={40 + i}MB)\n" * 6,
                    }
                ],
            }
        )
    # 重复灌入一次，验证 SHA-256 去重生效
    pool.ingest_session_final_snapshot(header, messages)
    count_after_first = len(pool.unique_exchanges)
    pool.ingest_session_final_snapshot(header, messages)
    assert len(pool.unique_exchanges) == count_after_first
    return pool


def test_build_extreme_payload_dedup_and_bounds() -> None:
    pool = _make_synthetic_pool(80)
    target_bytes = 8_000 * 3.8
    raw, meta = build_extreme_payload(pool, target_tokens=8_000, bytes_per_token=3.8)
    assert target_bytes * 0.98 <= len(raw) <= target_bytes * 1.15
    assert meta["unique_exchange_ratio"] == 1.0
    lb = meta["chunk_64k_independent_lower_bound"]
    assert 0 < lb["zstd_3_bytes"] < len(raw)
    assert lb["zstd_3_saving_pct"] > 0

    # 当语料池小于目标字节数时，应准确反映去重率 < 1.0
    small_pool = _make_synthetic_pool(5)
    _, small_meta = build_extreme_payload(small_pool, target_tokens=8_000, bytes_per_token=3.8)
    assert small_meta["unique_exchange_ratio"] < 1.0


def test_simulate_agentic_session_upload() -> None:
    sim = simulate_agentic_session_upload(
        peak_raw_bytes=4_000_000,
        base_raw_bytes=40_000,
        steps=100,
        saving_pct_by_codec={"zstd:3": 80.0, "gzip:6": 75.0},
    )
    assert sim["cumulative_raw_bytes"] > 200_000_000
    assert sim["codecs"]["zstd:3"]["saving_pct"] == 80.0
    assert sim["codecs"]["zstd:3"]["compressed_bytes"] < sim["codecs"]["gzip:6"]["compressed_bytes"]


def test_run_extreme_suite_small_targets() -> None:
    pool = _make_synthetic_pool(30)
    results = run_extreme_suite(
        pool,
        bytes_per_token=3.8,
        targets=(("mini-5K", 5_000), ("mini-10K", 10_000)),
        gzip_levels=(1, 6),
        zstd_levels=(1, 3),
    )
    assert len(results) == 2
    assert results[0]["scenario"] == "mini-5K"
    assert "zstd:3" in results[0]["key_codecs"]
    assert len(results[0]["agentic_session_simulations"]) == 3
