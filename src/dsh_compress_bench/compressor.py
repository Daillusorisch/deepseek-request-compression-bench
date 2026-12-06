"""密集等级 gzip / zstd 压缩率、客户端压缩耗时与服务端解压 CPU 流水线基准引擎。"""

from __future__ import annotations

import gzip
import json
import statistics
import time
import zlib
from dataclasses import asdict, dataclass
from typing import Any

from .zstd_compat import compress as zstd_compress
from .zstd_compat import decompress as zstd_decompress

# 全量（100% 请求无抽样）扫描使用的多档核心等级
POPULATION_GZIP_LEVELS: tuple[int, ...] = (1, 3, 6)
POPULATION_ZSTD_LEVELS: tuple[int, ...] = (-1, 1, 3, 6, 9)

# 密集等级扫描（覆盖 gzip 全部 1..9 以及 zstd -5/-3/-1 与 1..19 全部等级）
DENSE_GZIP_LEVELS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9)
DENSE_ZSTD_LEVELS: tuple[int, ...] = (
    -5,
    -3,
    -1,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
)

DEFAULT_BANDWIDTHS_MBPS: tuple[float, ...] = (5.0, 10.0, 20.0, 50.0, 100.0)
DEFAULT_RPS_TARGETS: tuple[int, ...] = (10, 100, 500, 1000)


def compress_bytes(raw: bytes, algo: str, level: int) -> bytes:
    """使用指定算法与等级压缩字节串。"""
    if algo == "gzip":
        return gzip.compress(raw, compresslevel=level, mtime=0)
    if algo == "zstd":
        return zstd_compress(raw, level=level)
    raise ValueError(f"不支持的压缩算法: {algo}")


def decompress_bytes(compressed: bytes, algo: str) -> bytes:
    """使用指定算法解压字节串。"""
    if algo == "gzip":
        # 使用 zlib.decompress(..., 16 + MAX_WBITS) 跳过 Python GzipFile 包装层开销，
        # 更贴近服务端网关 C 库（zlib）的真实解压开销。
        return zlib.decompress(compressed, 16 + zlib.MAX_WBITS)
    if algo == "zstd":
        return zstd_decompress(compressed)
    raise ValueError(f"不支持的压缩算法: {algo}")


def _measure_median_ms(
    fn,
    min_iters: int = 5,
    max_iters: int = 40,
    target_total_ms: float = 25.0,
) -> float:
    """带热身的自适应高精度中位数耗时测试（毫秒）。"""
    # 1 次热身，消除冷缓存或懒加载影响
    fn()
    samples_ms: list[float] = []
    total_ms = 0.0
    for idx in range(max_iters):
        t0 = time.perf_counter_ns()
        fn()
        dt_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        samples_ms.append(dt_ms)
        total_ms += dt_ms
        if idx + 1 >= min_iters and total_ms >= target_total_ms:
            break
    return float(statistics.median(samples_ms))


@dataclass(frozen=True)
class LevelBenchResult:
    """单个压缩算法与等级在单份载荷上的实测结果。"""

    algo: str
    level: int
    raw_bytes: int
    compressed_bytes: int
    compression_ratio: float
    bandwidth_saving_pct: float
    compress_ms: float
    compress_mb_s: float
    decompress_ms: float
    decompress_mb_s: float
    decompress_to_json_parse_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PayloadDenseBench:
    """单份载荷的完整流水线基线 + 密集等级压测结果。"""

    label: str
    raw_bytes: int
    estimated_tokens: int
    utf8_decode_ms: float
    utf8_decode_mb_s: float
    json_parse_ms: float
    json_parse_mb_s: float
    levels: list[LevelBenchResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "raw_bytes": self.raw_bytes,
            "estimated_tokens": self.estimated_tokens,
            "utf8_decode_ms": round(self.utf8_decode_ms, 4),
            "utf8_decode_mb_s": round(self.utf8_decode_mb_s, 2),
            "json_parse_ms": round(self.json_parse_ms, 4),
            "json_parse_mb_s": round(self.json_parse_mb_s, 2),
            "levels": [lv.to_dict() for lv in self.levels],
        }


def measure_population_sizes(
    raw: bytes,
    gzip_levels: tuple[int, ...] = POPULATION_GZIP_LEVELS,
    zstd_levels: tuple[int, ...] = POPULATION_ZSTD_LEVELS,
) -> dict[str, int]:
    """全量逐请求快速测量多个核心等级的压缩后字节数。"""
    out: dict[str, int] = {}
    for lv in gzip_levels:
        out[f"gzip:{lv}"] = len(compress_bytes(raw, "gzip", lv))
    for lv in zstd_levels:
        out[f"zstd:{lv}"] = len(compress_bytes(raw, "zstd", lv))
    return out


def benchmark_payload_dense(
    raw: bytes,
    label: str,
    estimated_tokens: int = 0,
    gzip_levels: tuple[int, ...] = DENSE_GZIP_LEVELS,
    zstd_levels: tuple[int, ...] = DENSE_ZSTD_LEVELS,
    min_iters: int = 3,
    target_total_ms: float = 20.0,
) -> PayloadDenseBench:
    """对单份载荷运行密集等级压缩率、客户端压缩与服务端解压/JSON 解析 CPU 基准。"""
    raw_bytes = len(raw)
    raw_mb = raw_bytes / (1024 * 1024)

    # 高级别压缩在超大载荷（如 5MB-20MB）上单次已耗时数百毫秒，自适应缩减重复次数
    is_large = raw_bytes >= 2 * 1024 * 1024
    base_min_iters = max(2, min_iters) if not is_large else 2

    utf8_ms = _measure_median_ms(
        lambda: raw.decode("utf-8"),
        min_iters=base_min_iters,
        target_total_ms=target_total_ms,
    )
    json_ms = _measure_median_ms(
        lambda: json.loads(raw),
        min_iters=base_min_iters,
        target_total_ms=target_total_ms,
    )

    level_results: list[LevelBenchResult] = []
    plan: list[tuple[str, int]] = [("gzip", lv) for lv in gzip_levels] + [
        ("zstd", lv) for lv in zstd_levels
    ]

    for algo, lv in plan:
        # 对超重压缩等级（zstd >= 15 或大载荷 gzip >= 8）避免在单点重复过多次
        heavy_compress = (algo == "zstd" and lv >= 15 and raw_bytes >= 1024 * 1024) or (
            algo == "gzip" and lv >= 8 and raw_bytes >= 4 * 1024 * 1024
        )
        c_min_iters = 1 if heavy_compress else base_min_iters
        c_max_iters = 2 if heavy_compress else 30

        compressed_holder: list[bytes] = []

        def _do_compress() -> None:
            c = compress_bytes(raw, algo, lv)
            if not compressed_holder:
                compressed_holder.append(c)

        if heavy_compress:
            t0 = time.perf_counter_ns()
            c_buf = compress_bytes(raw, algo, lv)
            c_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            compressed_holder.append(c_buf)
        else:
            c_ms = _measure_median_ms(
                _do_compress,
                min_iters=c_min_iters,
                max_iters=c_max_iters,
                target_total_ms=target_total_ms,
            )

        compressed = compressed_holder[0]
        # 解压始终非常快，保持足够迭代次数保证高精度
        d_ms = _measure_median_ms(
            lambda: decompress_bytes(compressed, algo),
            min_iters=max(3, base_min_iters),
            max_iters=50,
            target_total_ms=target_total_ms,
        )

        c_len = len(compressed)
        ratio = raw_bytes / c_len if c_len > 0 else 0.0
        saving_pct = (1.0 - c_len / raw_bytes) * 100.0 if raw_bytes > 0 else 0.0
        c_mb_s = raw_mb / (c_ms / 1000.0) if c_ms > 0 else 0.0
        d_mb_s = raw_mb / (d_ms / 1000.0) if d_ms > 0 else 0.0
        d_to_json = d_ms / json_ms if json_ms > 0 else 0.0

        level_results.append(
            LevelBenchResult(
                algo=algo,
                level=lv,
                raw_bytes=raw_bytes,
                compressed_bytes=c_len,
                compression_ratio=round(ratio, 3),
                bandwidth_saving_pct=round(saving_pct, 2),
                compress_ms=round(c_ms, 4),
                compress_mb_s=round(c_mb_s, 2),
                decompress_ms=round(d_ms, 4),
                decompress_mb_s=round(d_mb_s, 2),
                decompress_to_json_parse_ratio=round(d_to_json, 4),
            )
        )

    return PayloadDenseBench(
        label=label,
        raw_bytes=raw_bytes,
        estimated_tokens=estimated_tokens,
        utf8_decode_ms=utf8_ms,
        utf8_decode_mb_s=raw_mb / (utf8_ms / 1000.0) if utf8_ms > 0 else 0.0,
        json_parse_ms=json_ms,
        json_parse_mb_s=raw_mb / (json_ms / 1000.0) if json_ms > 0 else 0.0,
        levels=level_results,
    )


def estimate_upload_times(
    raw_bytes: int,
    compressed_bytes: int,
    compress_ms: float,
    decompress_ms: float,
    bandwidths_mbps: tuple[float, ...] = DEFAULT_BANDWIDTHS_MBPS,
) -> list[dict[str, float]]:
    """估算不同上行带宽下未压缩 vs 压缩（含客户端压缩+传输+服务端解压）的端到端耗时。"""
    rows: list[dict[str, float]] = []
    for bw in bandwidths_mbps:
        raw_wire_ms = (raw_bytes * 8.0) / (bw * 1_000_000.0) * 1000.0
        comp_wire_ms = (compressed_bytes * 8.0) / (bw * 1_000_000.0) * 1000.0
        e2e_comp_ms = compress_ms + comp_wire_ms + decompress_ms
        saved_ms = raw_wire_ms - e2e_comp_ms
        saved_pct = (saved_ms / raw_wire_ms * 100.0) if raw_wire_ms > 0 else 0.0
        rows.append(
            {
                "bandwidth_mbps": bw,
                "raw_wire_ms": round(raw_wire_ms, 2),
                "compressed_wire_ms": round(comp_wire_ms, 2),
                "compressed_e2e_ms": round(e2e_comp_ms, 2),
                "e2e_saved_ms": round(saved_ms, 2),
                "e2e_saved_pct": round(saved_pct, 2),
            }
        )
    return rows


def estimate_server_capacity(
    raw_bytes: int,
    compressed_bytes: int,
    decompress_ms: float,
    json_parse_ms: float,
    rps_targets: tuple[int, ...] = DEFAULT_RPS_TARGETS,
) -> list[dict[str, float]]:
    """估算不同并发 RPS 下的入口带宽节省（Gbps）与服务端单核解压/JSON 解析 CPU 核数。"""
    rows: list[dict[str, float]] = []
    for rps in rps_targets:
        raw_gbps = (raw_bytes * 8.0 * rps) / 1_000_000_000.0
        comp_gbps = (compressed_bytes * 8.0 * rps) / 1_000_000_000.0
        saved_gbps = raw_gbps - comp_gbps
        saved_mb_s = ((raw_bytes - compressed_bytes) * rps) / (1024.0 * 1024.0)
        decompress_cores = (decompress_ms / 1000.0) * rps
        json_parse_cores = (json_parse_ms / 1000.0) * rps
        rows.append(
            {
                "rps": rps,
                "raw_ingress_gbps": round(raw_gbps, 4),
                "compressed_ingress_gbps": round(comp_gbps, 4),
                "saved_ingress_gbps": round(saved_gbps, 4),
                "saved_tls_io_mb_s": round(saved_mb_s, 2),
                "decompress_cpu_cores": round(decompress_cores, 3),
                "json_parse_cpu_cores": round(json_parse_cores, 3),
            }
        )
    return rows
