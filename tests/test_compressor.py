"""密集等级 gzip / zstd 压缩与服务端 CPU 流水线基准单元测试。"""

from __future__ import annotations

import json

from dsh_compress_bench.compressor import (
    DENSE_GZIP_LEVELS,
    DENSE_ZSTD_LEVELS,
    benchmark_payload_dense,
    compress_bytes,
    decompress_bytes,
    estimate_server_capacity,
    estimate_upload_times,
    measure_population_sizes,
)


def _sample_dsh_json() -> bytes:
    payload = {
        "model": "deepseek-flash",
        "stream": True,
        "max_tokens": 256000,
        "thinking": {"type": "enabled"},
        "output_config": {"effort": "high"},
        "system": "You are an AI coding agent powered by DeepSeek Harness.\n" * 20,
        "tools": [
            {
                "name": f"tool_{i}",
                "description": f"Execute domain operation {i} with structured schema.",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}},
                },
            }
            for i in range(15)
        ],
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": f"步骤 {i}: 检查模块代码并运行 pytest 单元测试。"}],
            }
            for i in range(60)
        ],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def test_roundtrip_all_dense_levels() -> None:
    raw = _sample_dsh_json()
    for lv in DENSE_GZIP_LEVELS:
        c = compress_bytes(raw, "gzip", lv)
        assert decompress_bytes(c, "gzip") == raw
        assert len(c) < len(raw)

    for lv in DENSE_ZSTD_LEVELS:
        c = compress_bytes(raw, "zstd", lv)
        assert decompress_bytes(c, "zstd") == raw
        assert len(c) < len(raw)


def test_measure_population_sizes() -> None:
    raw = _sample_dsh_json()
    sizes = measure_population_sizes(raw)
    assert "gzip:1" in sizes and "gzip:6" in sizes
    assert "zstd:1" in sizes and "zstd:3" in sizes and "zstd:9" in sizes
    assert all(0 < v < len(raw) for v in sizes.values())


def test_benchmark_payload_dense_and_calculators() -> None:
    raw = _sample_dsh_json()
    bench = benchmark_payload_dense(
        raw,
        label="synthetic-sample",
        estimated_tokens=5000,
        gzip_levels=(1, 6, 9),
        zstd_levels=(-3, 1, 3, 9),
        min_iters=2,
        target_total_ms=5.0,
    )
    assert bench.raw_bytes == len(raw)
    assert bench.json_parse_ms > 0
    assert bench.utf8_decode_ms > 0
    assert len(bench.levels) == 7

    z3 = [lv for lv in bench.levels if lv.algo == "zstd" and lv.level == 3][0]
    assert z3.compression_ratio > 2.0
    assert z3.bandwidth_saving_pct > 50.0
    assert z3.decompress_mb_s > 0

    uploads = estimate_upload_times(raw_bytes=4_000_000, compressed_bytes=700_000, compress_ms=10.0, decompress_ms=3.0)
    assert len(uploads) == 5
    # 在 10 Mbps 上行下 4MB 压缩到 700KB 应节省数秒
    bw10 = [r for r in uploads if r["bandwidth_mbps"] == 10.0][0]
    assert bw10["e2e_saved_ms"] > 2000.0

    cap = estimate_server_capacity(raw_bytes=4_000_000, compressed_bytes=700_000, decompress_ms=3.0, json_parse_ms=18.0)
    rps100 = [r for r in cap if r["rps"] == 100][0]
    assert rps100["saved_ingress_gbps"] > 2.0
    assert rps100["decompress_cpu_cores"] < rps100["json_parse_cpu_cores"]
