"""全量脱敏并行分析器与多主机统计合并模块。

隐私承诺：
- 仅输出数值聚合、分桶统计、匿名会话统计行与基准耗时；
- 严禁记录或导出任何文件路径、会话 UUID、用户名、主机名、任务标题或消息原文。
"""

from __future__ import annotations

import os
import platform
import statistics
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .compressor import (
    DENSE_GZIP_LEVELS,
    DENSE_ZSTD_LEVELS,
    POPULATION_GZIP_LEVELS,
    POPULATION_ZSTD_LEVELS,
    benchmark_payload_dense,
    estimate_server_capacity,
    estimate_upload_times,
    measure_population_sizes,
)
from .model_filter import ModelFilter
from .parser import DiscoveredSession, SessionScanSummary, discover_session_files, parse_session_steps
from .payload_builder import analyze_payload_breakdown, build_dsh_request_body, serialize_dsh_payload
from .scaling import DeduplicatedCorpusPool, EXTREME_CONTEXT_TARGETS, run_extreme_suite
from .zstd_compat import backend_name as zstd_backend_name

CONTEXT_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("<32K", 0, 32_000),
    ("32K-128K", 32_000, 128_000),
    ("128K-256K", 128_000, 256_000),
    ("256K-512K", 256_000, 512_000),
    ("512K-700K", 512_000, 700_000),
    ("700K+", 700_000, None),
)

DEFAULT_ESTIMATED_BYTES_PER_TOKEN = 3.85

# 各上下文分桶的代表性锚点目标体积（字节）；700K+ 取最大真实峰值请求
_BUCKET_ANCHOR_TARGET_BYTES: dict[str, int | None] = {
    "<32K": 100 * 1024,
    "32K-128K": 400 * 1024,
    "128K-256K": 750 * 1024,
    "256K-512K": 1_250 * 1024,
    "512K-700K": 1_900 * 1024,
    "700K+": None,
}


def _is_better_anchor(bucket: str, cand_raw_bytes: int, prev_raw_bytes: int | None) -> bool:
    if prev_raw_bytes is None:
        return True
    target = _BUCKET_ANCHOR_TARGET_BYTES.get(bucket)
    if target is None:
        return cand_raw_bytes > prev_raw_bytes
    return abs(cand_raw_bytes - target) < abs(prev_raw_bytes - target)


def classify_context_bucket(prompt_tokens: int) -> str:
    """将单次请求的 prompt token 数归入上下文分桶。"""
    for label, lo, hi in CONTEXT_BUCKETS:
        if prompt_tokens >= lo and (hi is None or prompt_tokens < hi):
            return label
    return "700K+"


def _codec_keys(gzip_levels: tuple[int, ...], zstd_levels: tuple[int, ...]) -> list[str]:
    return [f"gzip:{lv}" for lv in gzip_levels] + [f"zstd:{lv}" for lv in zstd_levels]


def _empty_bucket_acc(codec_keys: list[str]) -> dict[str, Any]:
    return {
        "requests": 0,
        "subagent_requests": 0,
        "raw_bytes": 0,
        "prompt_tokens": 0,
        "cache_read_tokens": 0,
        "output_tokens": 0,
        "codec_bytes": {k: 0 for k in codec_keys},
    }


def _percentile_from_hist(hist: dict[int, int], pct: float) -> int:
    """从整数直方图计算精确分位数（单位与直方图 key 相同）。"""
    total = sum(hist.values())
    if total <= 0:
        return 0
    target = max(1, int((total * pct + 99.9999) // 100)) if pct > 0 else 1
    cum = 0
    for k in sorted(hist):
        cum += hist[k]
        if cum >= target:
            return k
    return max(hist)


def _percentiles_from_values(vals: list[int | float]) -> dict[str, float]:
    if not vals:
        return {"min": 0, "p50": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0, "mean": 0}
    s = sorted(vals)
    n = len(s)

    def at(p: float) -> float:
        idx = min(n - 1, max(0, int((n - 1) * p)))
        return float(s[idx])

    return {
        "min": round(float(s[0]), 2),
        "p50": round(at(0.50), 2),
        "p90": round(at(0.90), 2),
        "p95": round(at(0.95), 2),
        "p99": round(at(0.99), 2),
        "max": round(float(s[-1]), 2),
        "mean": round(sum(s) / n, 2),
    }


def _analyze_single_session_worker(
    path_str: str,
    version_hint: int,
    is_compressed: bool,
    file_size_bytes: int,
    model_config_path: str | None,
    include_all_models: bool,
    gzip_levels: tuple[int, ...],
    zstd_levels: tuple[int, ...],
    inner_threads: int = 1,
) -> dict[str, Any]:
    """单会话无状态并行工作函数：返回严格脱敏的聚合统计（零文本、零路径）。"""
    ds = DiscoveredSession(
        path=Path(path_str),
        version_hint=version_hint,
        is_compressed=is_compressed,
        file_size_bytes=file_size_bytes,
    )
    mf = ModelFilter.load(model_config_path, include_all=include_all_models)
    ckeys = _codec_keys(gzip_levels, zstd_levels)
    summary = SessionScanSummary()

    buckets = {label: _empty_bucket_acc(ckeys) for label, _, _ in CONTEXT_BUCKETS}
    families: dict[str, dict[str, Any]] = {}
    role_split = {
        "main": _empty_bucket_acc(ckeys),
        "subagent": _empty_bucket_acc(ckeys),
    }
    breakdown_sum = {
        "total_bytes": 0,
        "system_bytes": 0,
        "tools_bytes": 0,
        "messages_bytes": 0,
        "thinking_text_bytes": 0,
        "tool_result_text_bytes": 0,
        "tool_use_bytes": 0,
        "assistant_text_bytes": 0,
        "user_text_bytes": 0,
        "image_ref_count": 0,
    }

    raw_kb_hist: Counter[int] = Counter()
    prompt_1k_hist: Counter[int] = Counter()
    ttft_10ms_all_hist: Counter[int] = Counter()
    ttft_10ms_official_hist: Counter[int] = Counter()
    bpt_samples: list[float] = []

    sess_raw_total = 0
    sess_codec_total = {k: 0 for k in ckeys}
    sess_peak_raw = 0
    sess_peak_prompt = 0
    sess_prompt_total = 0
    sess_cache_read_total = 0
    sess_output_total = 0

    # 记录本会话每个上下文分桶中最具代表性（最接近桶上限）的一步 seq，用于后续主进程精准抽取真实密集压测样本
    anchor_candidates: dict[str, tuple[int, int, int]] = {}  # bucket -> (raw_bytes, prompt_tokens, seq)

    codec_plan = [("gzip", lv) for lv in gzip_levels] + [("zstd", lv) for lv in zstd_levels]
    thread_pool = ThreadPoolExecutor(max_workers=inner_threads) if inner_threads > 1 else None
    batch_size = 4 if inner_threads >= 8 else 1

    def _consume_step_result(
        step,
        raw_len: int,
        sizes: dict[str, int],
        bd,
    ) -> None:
        nonlocal sess_raw_total, sess_peak_raw, sess_peak_prompt, sess_prompt_total, sess_cache_read_total, sess_output_total
        pt = step.usage.prompt_tokens
        effective_pt = pt if pt > 0 else int(raw_len / DEFAULT_ESTIMATED_BYTES_PER_TOKEN)
        if pt >= 2_000:
            bpt = raw_len / pt
            if 0.5 <= bpt <= 20.0:
                bpt_samples.append(bpt)

        cr = step.usage.cache_read_tokens
        # 若单步缺失 usage.promptTokens 但存在 cacheReadTokens，回退以估算值作为分母防止命中率失真
        reported_pt = pt if pt > 0 else (effective_pt if cr > 0 else 0)
        out_tok = step.usage.output_tokens

        bname = classify_context_bucket(effective_pt)
        b_acc = buckets[bname]
        b_acc["requests"] += 1
        if step.is_subagent:
            b_acc["subagent_requests"] += 1
        b_acc["raw_bytes"] += raw_len
        b_acc["prompt_tokens"] += reported_pt
        b_acc["cache_read_tokens"] += cr
        b_acc["output_tokens"] += out_tok
        for k, v in sizes.items():
            b_acc["codec_bytes"][k] += v

        r_key = "subagent" if step.is_subagent else "main"
        r_acc = role_split[r_key]
        r_acc["requests"] += 1
        if step.is_subagent:
            r_acc["subagent_requests"] += 1
        r_acc["raw_bytes"] += raw_len
        r_acc["prompt_tokens"] += reported_pt
        r_acc["cache_read_tokens"] += cr
        r_acc["output_tokens"] += out_tok
        for k, v in sizes.items():
            r_acc["codec_bytes"][k] += v

        fam = step.model_family
        if fam not in families:
            families[fam] = _empty_bucket_acc(ckeys)
        f_acc = families[fam]
        f_acc["requests"] += 1
        if step.is_subagent:
            f_acc["subagent_requests"] += 1
        f_acc["raw_bytes"] += raw_len
        f_acc["prompt_tokens"] += reported_pt
        f_acc["cache_read_tokens"] += cr
        f_acc["output_tokens"] += out_tok
        for k, v in sizes.items():
            f_acc["codec_bytes"][k] += v

        breakdown_sum["total_bytes"] += bd.total_bytes
        breakdown_sum["system_bytes"] += bd.system_bytes
        breakdown_sum["tools_bytes"] += bd.tools_bytes
        breakdown_sum["messages_bytes"] += bd.messages_bytes
        breakdown_sum["thinking_text_bytes"] += bd.thinking_text_bytes
        breakdown_sum["tool_result_text_bytes"] += bd.tool_result_text_bytes
        breakdown_sum["tool_use_bytes"] += bd.tool_use_bytes
        breakdown_sum["assistant_text_bytes"] += bd.assistant_text_bytes
        breakdown_sum["user_text_bytes"] += bd.user_text_bytes
        breakdown_sum["image_ref_count"] += bd.image_ref_count

        raw_kb_hist[max(1, (raw_len + 512) // 1024)] += 1
        prompt_1k_hist[max(1, (effective_pt + 500) // 1000)] += 1
        if step.observed_ttft_ms is not None and step.observed_ttft_ms > 0:
            ttft_bucket = max(1, int(round(step.observed_ttft_ms / 10.0)))
            ttft_10ms_all_hist[ttft_bucket] += 1
            if "deepseek-official" in (step.provider or "").lower():
                ttft_10ms_official_hist[ttft_bucket] += 1

        sess_raw_total += raw_len
        for k, v in sizes.items():
            sess_codec_total[k] += v
        if raw_len > sess_peak_raw:
            sess_peak_raw = raw_len
        if effective_pt > sess_peak_prompt:
            sess_peak_prompt = effective_pt
        sess_prompt_total += reported_pt
        sess_cache_read_total += cr
        sess_output_total += out_tok

        prev_cand = anchor_candidates.get(bname)
        if _is_better_anchor(bname, raw_len, prev_cand[0] if prev_cand else None):
            anchor_candidates[bname] = (raw_len, effective_pt, step.seq)

    pending_batch: list[tuple[Any, int, Any, dict[str, Any]]] = []

    def _flush_batch() -> None:
        for st, rlen, bd_item, fut_map in pending_batch:
            sizes_done = {k: len(f.result()) for k, f in fut_map.items()}
            _consume_step_result(st, rlen, sizes_done, bd_item)
        pending_batch.clear()

    try:
        from .compressor import compress_bytes

        for step in parse_session_steps(ds, mf, session_index=0, summary_out=summary):
            body, img_count = build_dsh_request_body(step)
            raw = serialize_dsh_payload(body)
            raw_len = len(raw)
            bd = analyze_payload_breakdown(body, raw_len, img_count)
            if thread_pool is not None and raw_len >= 65_536:
                fut_map = {
                    f"{algo}:{lv}": thread_pool.submit(compress_bytes, raw, algo, lv)
                    for algo, lv in codec_plan
                }
                pending_batch.append((step, raw_len, bd, fut_map))
                if len(pending_batch) >= batch_size:
                    _flush_batch()
            else:
                sizes = measure_population_sizes(raw, gzip_levels=gzip_levels, zstd_levels=zstd_levels)
                _consume_step_result(step, raw_len, sizes, bd)
        if pending_batch:
            _flush_batch()
    finally:
        if thread_pool is not None:
            thread_pool.shutdown(wait=True)

    session_row: dict[str, Any] | None = None
    if summary.matched_steps > 0:
        cache_ratio = (
            round(sess_cache_read_total / sess_prompt_total, 4)
            if sess_prompt_total > 0
            else None
        )
        session_row = {
            "schema_version": summary.schema_version,
            "is_subagent": summary.is_subagent,
            "delegation_depth": summary.delegation_depth,
            "steps": summary.matched_steps,
            "compaction_events": summary.compaction_events,
            "peak_prompt_tokens": sess_peak_prompt,
            "peak_raw_bytes": sess_peak_raw,
            "cumulative_raw_bytes": sess_raw_total,
            "cumulative_codec_bytes": sess_codec_total,
            "cumulative_prompt_tokens": sess_prompt_total,
            "cumulative_cache_read_tokens": sess_cache_read_total,
            "avg_cache_hit_ratio": cache_ratio,
        }

    return {
        "meta": {
            "schema_version": summary.schema_version,
            "is_subagent": summary.is_subagent,
            "is_seeded": summary.is_seeded,
            "missing_seed_cutoff": summary.missing_seed_cutoff,
            "bad_jsonl_lines": summary.bad_jsonl_lines,
            "matched_steps": summary.matched_steps,
            "skipped_inherited_steps": summary.skipped_inherited_steps,
            "skipped_unmatched_model_steps": summary.skipped_unmatched_model_steps,
            "compaction_events": summary.compaction_events,
            "subagent_spawns": summary.subagent_spawns,
        },
        "session_row": session_row,
        "buckets": buckets,
        "families": families,
        "role_split": role_split,
        "breakdown_sum": breakdown_sum,
        "raw_kb_hist": dict(raw_kb_hist),
        "prompt_1k_hist": dict(prompt_1k_hist),
        "ttft_10ms_all_hist": dict(ttft_10ms_all_hist),
        "ttft_10ms_official_hist": dict(ttft_10ms_official_hist),
        "bpt_samples": bpt_samples,
        # 仅主进程内部用来定位抽样压测，绝不写入最终导出 JSON
        "_internal_path": path_str,
        "_internal_ver": version_hint,
        "_internal_comp": is_compressed,
        "_internal_size": file_size_bytes,
        "_anchor_candidates": anchor_candidates,
    }


def _add_acc(dst: dict[str, Any], src: dict[str, Any]) -> None:
    dst["requests"] += src["requests"]
    dst["subagent_requests"] += src["subagent_requests"]
    dst["raw_bytes"] += src["raw_bytes"]
    dst["prompt_tokens"] += src["prompt_tokens"]
    dst["cache_read_tokens"] += src["cache_read_tokens"]
    dst["output_tokens"] += src["output_tokens"]
    for k, v in src["codec_bytes"].items():
        dst["codec_bytes"][k] = dst["codec_bytes"].get(k, 0) + v


def _finalize_acc_metrics(acc: dict[str, Any]) -> dict[str, Any]:
    raw_b = acc["raw_bytes"]
    reqs = acc["requests"]
    pt = acc["prompt_tokens"]
    cr = acc["cache_read_tokens"]
    codecs_summary: dict[str, Any] = {}
    for k, cb in acc["codec_bytes"].items():
        ratio = (raw_b / cb) if cb > 0 else 0.0
        saving_pct = ((1.0 - cb / raw_b) * 100.0) if raw_b > 0 else 0.0
        codecs_summary[k] = {
            "compressed_bytes": cb,
            "compressed_mb": round(cb / (1024 * 1024), 2),
            "saved_bytes": raw_b - cb,
            "saved_mb": round((raw_b - cb) / (1024 * 1024), 2),
            "compression_ratio": round(ratio, 3),
            "bandwidth_saving_pct": round(saving_pct, 2),
        }
    return {
        "requests": reqs,
        "subagent_requests": acc["subagent_requests"],
        "raw_bytes": raw_b,
        "raw_mb": round(raw_b / (1024 * 1024), 2),
        "mean_raw_bytes": round(raw_b / reqs, 1) if reqs > 0 else 0.0,
        "prompt_tokens": pt,
        "cache_read_tokens": cr,
        "output_tokens": acc["output_tokens"],
        "cache_hit_ratio": round(cr / pt, 4) if pt > 0 else None,
        "codecs": codecs_summary,
    }


def _collect_real_anchor_payload(
    path_str: str,
    version_hint: int,
    is_compressed: bool,
    file_size_bytes: int,
    target_seq: int,
    model_config_path: str | None,
    include_all_models: bool,
) -> bytes | None:
    ds = DiscoveredSession(
        path=Path(path_str),
        version_hint=version_hint,
        is_compressed=is_compressed,
        file_size_bytes=file_size_bytes,
    )
    mf = ModelFilter.load(model_config_path, include_all=include_all_models)
    for step in parse_session_steps(ds, mf):
        if step.seq == target_seq:
            body, _ = build_dsh_request_body(step)
            return serialize_dsh_payload(body)
    return None


def _build_corpus_pool_from_sessions(
    session_specs: list[tuple[str, int, bool, int]],
    model_config_path: str | None,
    include_all_models: bool,
    max_pool_bytes: int = 65 * 1024 * 1024,
) -> DeduplicatedCorpusPool:
    """从多个会话的最深快照抽取跨会话去重语料池，用于构造 700K/1M/2M/5M 极限上下文。"""
    pool = DeduplicatedCorpusPool.create()
    mf = ModelFilter.load(model_config_path, include_all=include_all_models)
    # 优先从大文件开始采样，快速凑满 35MB+ 的 100% 不重复真实语料
    ordered = sorted(session_specs, key=lambda x: x[3], reverse=True)
    for path_str, ver, is_comp, fsize in ordered:
        if pool.total_unique_bytes >= max_pool_bytes:
            break
        ds = DiscoveredSession(
            path=Path(path_str),
            version_hint=ver,
            is_compressed=is_comp,
            file_size_bytes=fsize,
        )
        deepest_header: dict[str, Any] = {}
        deepest_msgs: list[dict[str, Any]] = []
        for step in parse_session_steps(ds, mf):
            if len(step.messages) >= len(deepest_msgs):
                deepest_header = step.header
                deepest_msgs = step.messages
        if deepest_msgs:
            pool.ingest_session_final_snapshot(
                deepest_header, deepest_msgs, max_pool_bytes=max_pool_bytes
            )
    return pool


def _resolve_git_commit() -> str:
    """尝试获取当前仓库短 commit hash（用于结果溯源，失败时返回 unknown）。"""
    env_commit = os.environ.get("DSH_BENCH_GIT_COMMIT", "").strip()
    if env_commit:
        return env_commit
    repo_root = Path(__file__).resolve().parents[2]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        commit = out.decode("utf-8", errors="ignore").strip()
        return commit or "unknown"
    except Exception:
        return "unknown"


def _sanitized_hardware_info() -> dict[str, Any]:
    """返回脱敏后的硬件平台信息（不含主机名、用户名或内网信息）。"""
    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "python_version": platform.python_version(),
        "zstd_backend": zstd_backend_name(),
        "cpu_logical_cores": os.cpu_count() or 1,
    }


def analyze_sessions_directory(
    sessions_dir: str | Path,
    host_label: str = "local",
    model_config_path: str | Path | None = None,
    include_all_models: bool = False,
    workers: int | None = None,
    population_gzip_levels: tuple[int, ...] = POPULATION_GZIP_LEVELS,
    population_zstd_levels: tuple[int, ...] = POPULATION_ZSTD_LEVELS,
    dense_gzip_levels: tuple[int, ...] = DENSE_GZIP_LEVELS,
    dense_zstd_levels: tuple[int, ...] = DENSE_ZSTD_LEVELS,
    run_dense_anchors: bool = True,
    with_extreme: bool = False,
    extreme_targets: tuple[tuple[str, int], ...] = EXTREME_CONTEXT_TARGETS,
) -> dict[str, Any]:
    """扫描并分析整个 dsh sessions 目录，返回完全脱敏的统计报告字典。"""
    discovered = discover_session_files(sessions_dir)
    cfg_str = str(model_config_path) if model_config_path is not None else None
    ckeys = _codec_keys(population_gzip_levels, population_zstd_levels)

    # LPT 调度：按文件体积从大到小优先提交，避免巨型单会话拖尾
    ordered_discovered = sorted(discovered, key=lambda d: d.file_size_bytes, reverse=True)
    cpu_total = os.cpu_count() or 1
    max_workers = workers if workers is not None else min(max(1, cpu_total), 16)
    inner_threads = max(1, min(6, cpu_total // max(1, min(max_workers, len(ordered_discovered)))))
    worker_results: list[dict[str, Any]] = []

    if max_workers <= 1 or len(ordered_discovered) <= 2:
        for ds in ordered_discovered:
            worker_results.append(
                _analyze_single_session_worker(
                    str(ds.path),
                    ds.version_hint,
                    ds.is_compressed,
                    ds.file_size_bytes,
                    cfg_str,
                    include_all_models,
                    population_gzip_levels,
                    population_zstd_levels,
                    inner_threads=min(4, cpu_total) if max_workers > 1 else 1,
                )
            )
    else:
        active_workers = min(max_workers, len(ordered_discovered))
        # 按总核数均分每进程内部压缩线程，防止大文件分支出现进程×线程超订阅
        max_inner_per_worker = max(1, cpu_total // max(1, active_workers))
        with ProcessPoolExecutor(max_workers=active_workers) as ex:
            futs = [
                ex.submit(
                    _analyze_single_session_worker,
                    str(ds.path),
                    ds.version_hint,
                    ds.is_compressed,
                    ds.file_size_bytes,
                    cfg_str,
                    include_all_models,
                    population_gzip_levels,
                    population_zstd_levels,
                    inner_threads=(
                        min(8, max_inner_per_worker)
                        if ds.file_size_bytes >= 15 * 1024 * 1024
                        else (min(2, max_inner_per_worker) if ds.file_size_bytes >= 4 * 1024 * 1024 else 1)
                    ),
                )
                for ds in ordered_discovered
            ]
            for fut in as_completed(futs):
                worker_results.append(fut.result())

    # 聚合所有脱敏数值
    totals = _empty_bucket_acc(ckeys)
    buckets = {label: _empty_bucket_acc(ckeys) for label, _, _ in CONTEXT_BUCKETS}
    families: dict[str, dict[str, Any]] = {}
    role_split = {
        "main": _empty_bucket_acc(ckeys),
        "subagent": _empty_bucket_acc(ckeys),
    }
    breakdown_sum: Counter[str] = Counter()
    raw_kb_hist: Counter[int] = Counter()
    prompt_1k_hist: Counter[int] = Counter()
    ttft_10ms_all_hist: Counter[int] = Counter()
    ttft_10ms_official_hist: Counter[int] = Counter()
    schema_versions: Counter[str] = Counter()
    all_bpt: list[float] = []
    session_rows: list[dict[str, Any]] = []

    matched_sessions = 0
    subagent_sessions = 0
    seeded_sessions = 0
    missing_seed_cutoff_sessions = 0
    bad_jsonl_lines = 0
    skipped_inherited = 0
    skipped_unmatched = 0
    compaction_events = 0

    # 全局每个上下文桶挑选最大的真实代表请求（不暴露路径，仅在内存中使用）
    best_anchor_by_bucket: dict[str, tuple[int, int, int, str, int, bool, int]] = {}
    matched_session_specs: list[tuple[str, int, bool, int]] = []

    for wr in worker_results:
        m = wr["meta"]
        schema_versions[str(m["schema_version"])] += 1
        if m["is_subagent"]:
            subagent_sessions += 1
        if m["is_seeded"]:
            seeded_sessions += 1
        if m.get("missing_seed_cutoff"):
            missing_seed_cutoff_sessions += 1
        bad_jsonl_lines += int(m.get("bad_jsonl_lines") or 0)
        if m["matched_steps"] > 0:
            matched_sessions += 1
            matched_session_specs.append(
                (wr["_internal_path"], wr["_internal_ver"], wr["_internal_comp"], wr["_internal_size"])
            )
        skipped_inherited += m["skipped_inherited_steps"]
        skipped_unmatched += m["skipped_unmatched_model_steps"]
        compaction_events += m["compaction_events"]

        if wr["session_row"] is not None:
            session_rows.append(wr["session_row"])

        for bname, b_acc in wr["buckets"].items():
            _add_acc(buckets[bname], b_acc)
            _add_acc(totals, b_acc)
        for fam, f_acc in wr["families"].items():
            if fam not in families:
                families[fam] = _empty_bucket_acc(ckeys)
            _add_acc(families[fam], f_acc)
        for rk in ("main", "subagent"):
            _add_acc(role_split[rk], wr["role_split"][rk])

        for bk, bv in wr["breakdown_sum"].items():
            breakdown_sum[bk] += bv
        for k, v in wr["raw_kb_hist"].items():
            raw_kb_hist[int(k)] += int(v)
        for k, v in wr["prompt_1k_hist"].items():
            prompt_1k_hist[int(k)] += int(v)
        for k, v in wr.get("ttft_10ms_all_hist", {}).items():
            ttft_10ms_all_hist[int(k)] += int(v)
        for k, v in wr.get("ttft_10ms_official_hist", {}).items():
            ttft_10ms_official_hist[int(k)] += int(v)
        all_bpt.extend(wr["bpt_samples"])

        for bname, (rlen, ptok, seq) in wr["_anchor_candidates"].items():
            prev = best_anchor_by_bucket.get(bname)
            if _is_better_anchor(bname, rlen, prev[0] if prev else None):
                best_anchor_by_bucket[bname] = (
                    rlen,
                    ptok,
                    seq,
                    wr["_internal_path"],
                    wr["_internal_ver"],
                    wr["_internal_comp"],
                    wr["_internal_size"],
                )

    median_bpt = (
        round(float(statistics.median(all_bpt)), 4)
        if all_bpt
        else DEFAULT_ESTIMATED_BYTES_PER_TOKEN
    )
    bpt_stats = _percentiles_from_values(all_bpt) if all_bpt else {}

    # 对每个非空上下文桶的真实生产代表请求执行 31 级密集压缩 + 服务端 CPU 流水线压测
    dense_real_anchors: list[dict[str, Any]] = []
    if run_dense_anchors:
        for label, _, _ in CONTEXT_BUCKETS:
            cand = best_anchor_by_bucket.get(label)
            if cand is None:
                continue
            rlen, ptok, seq, pstr, ver, comp, fsize = cand
            raw_payload = _collect_real_anchor_payload(
                pstr, ver, comp, fsize, seq, cfg_str, include_all_models
            )
            if raw_payload is None:
                continue
            dense = benchmark_payload_dense(
                raw_payload,
                label=f"real-{label}",
                estimated_tokens=ptok,
                gzip_levels=dense_gzip_levels,
                zstd_levels=dense_zstd_levels,
            )
            key_codecs: dict[str, Any] = {}
            for lv in dense.levels:
                ck = f"{lv.algo}:{lv.level}"
                if ck in ("gzip:1", "gzip:6", "zstd:1", "zstd:3", "zstd:6", "zstd:9"):
                    key_codecs[ck] = {
                        "compressed_bytes": lv.compressed_bytes,
                        "compression_ratio": lv.compression_ratio,
                        "bandwidth_saving_pct": lv.bandwidth_saving_pct,
                        "compress_ms": lv.compress_ms,
                        "decompress_ms": lv.decompress_ms,
                        "decompress_mb_s": lv.decompress_mb_s,
                        "upload_time_estimates": estimate_upload_times(
                            lv.raw_bytes, lv.compressed_bytes, lv.compress_ms, lv.decompress_ms
                        ),
                        "server_capacity_estimates": estimate_server_capacity(
                            lv.raw_bytes, lv.compressed_bytes, lv.decompress_ms, dense.json_parse_ms
                        ),
                    }
            dense_real_anchors.append(
                {
                    "bucket": label,
                    "measured_on": host_label,
                    "benchmark": dense.to_dict(),
                    "key_codecs": key_codecs,
                }
            )

    extreme_results: list[dict[str, Any]] = []
    if with_extreme and matched_session_specs:
        pool = _build_corpus_pool_from_sessions(
            matched_session_specs, cfg_str, include_all_models
        )
        if pool.unique_exchanges:
            extreme_results = run_extreme_suite(
                pool=pool,
                bytes_per_token=median_bpt,
                targets=extreme_targets,
                gzip_levels=dense_gzip_levels,
                zstd_levels=dense_zstd_levels,
            )
            for item in extreme_results:
                item["measured_on"] = host_label

    # 汇总会话级分布（排序后匿名化，去掉一切可识别顺序）
    session_rows.sort(key=lambda r: r["cumulative_raw_bytes"], reverse=True)
    host_peak_prompt = max((r["peak_prompt_tokens"] for r in session_rows), default=0)
    host_summary = {
        "host_label": host_label,
        "discovered_session_dirs": len(discovered),
        "matched_sessions": matched_sessions,
        "subagent_sessions": subagent_sessions,
        "requests": totals["requests"],
        "subagent_requests": totals["subagent_requests"],
        "raw_bytes": totals["raw_bytes"],
        "prompt_tokens": totals["prompt_tokens"],
        "cache_read_tokens": totals["cache_read_tokens"],
        "cache_hit_ratio": (
            round(totals["cache_read_tokens"] / totals["prompt_tokens"], 4)
            if totals["prompt_tokens"] > 0
            else None
        ),
        "bytes_per_token_median": median_bpt,
        "peak_prompt_tokens": host_peak_prompt,
    }

    return _assemble_report_dict(
        host_labels=[host_label],
        source_summaries=[host_summary],
        hardware_profiles={host_label: _sanitized_hardware_info()},
        discovered_session_dirs=len(discovered),
        matched_sessions=matched_sessions,
        subagent_sessions=subagent_sessions,
        seeded_sessions=seeded_sessions,
        missing_seed_cutoff_sessions=missing_seed_cutoff_sessions,
        bad_jsonl_lines=bad_jsonl_lines,
        schema_versions=dict(schema_versions),
        skipped_inherited=skipped_inherited,
        skipped_unmatched=skipped_unmatched,
        compaction_events=compaction_events,
        totals=totals,
        buckets=buckets,
        families=families,
        role_split=role_split,
        breakdown_sum=dict(breakdown_sum),
        raw_kb_hist={str(k): v for k, v in sorted(raw_kb_hist.items())},
        prompt_1k_hist={str(k): v for k, v in sorted(prompt_1k_hist.items())},
        ttft_10ms_all_hist={str(k): v for k, v in sorted(ttft_10ms_all_hist.items())},
        ttft_10ms_official_hist={str(k): v for k, v in sorted(ttft_10ms_official_hist.items())},
        median_bpt=median_bpt,
        bpt_stats=bpt_stats,
        session_rows=session_rows,
        dense_real_anchors=dense_real_anchors,
        extreme_suite=extreme_results,
        population_gzip_levels=list(population_gzip_levels),
        population_zstd_levels=list(population_zstd_levels),
    )


def _ttft_summary_from_10ms_hist(hist_str: dict[str, int]) -> dict[str, Any]:
    hist_int = {int(k): int(v) for k, v in hist_str.items() if int(v) > 0}
    total = sum(hist_int.values())
    if total == 0:
        return {"count": 0}
    return {
        "count": total,
        "p25_ms": _percentile_from_hist(hist_int, 25) * 10,
        "p50_ms": _percentile_from_hist(hist_int, 50) * 10,
        "p90_ms": _percentile_from_hist(hist_int, 90) * 10,
        "p95_ms": _percentile_from_hist(hist_int, 95) * 10,
    }


def _assemble_report_dict(
    *,
    host_labels: list[str],
    source_summaries: list[dict[str, Any]],
    hardware_profiles: dict[str, Any],
    discovered_session_dirs: int,
    matched_sessions: int,
    subagent_sessions: int,
    seeded_sessions: int,
    missing_seed_cutoff_sessions: int,
    bad_jsonl_lines: int,
    schema_versions: dict[str, int],
    skipped_inherited: int,
    skipped_unmatched: int,
    compaction_events: int,
    totals: dict[str, Any],
    buckets: dict[str, dict[str, Any]],
    families: dict[str, dict[str, Any]],
    role_split: dict[str, dict[str, Any]],
    breakdown_sum: dict[str, int],
    raw_kb_hist: dict[str, int],
    prompt_1k_hist: dict[str, int],
    ttft_10ms_all_hist: dict[str, int],
    ttft_10ms_official_hist: dict[str, int],
    median_bpt: float,
    bpt_stats: dict[str, Any],
    session_rows: list[dict[str, Any]],
    dense_real_anchors: list[dict[str, Any]],
    extreme_suite: list[dict[str, Any]],
    population_gzip_levels: list[int],
    population_zstd_levels: list[int],
) -> dict[str, Any]:
    raw_kb_int = {int(k): int(v) for k, v in raw_kb_hist.items()}
    prompt_1k_int = {int(k): int(v) for k, v in prompt_1k_hist.items()}

    req_raw_kb_quantiles = {
        "p50_kb": _percentile_from_hist(raw_kb_int, 50),
        "p90_kb": _percentile_from_hist(raw_kb_int, 90),
        "p95_kb": _percentile_from_hist(raw_kb_int, 95),
        "p99_kb": _percentile_from_hist(raw_kb_int, 99),
        "max_kb": max(raw_kb_int) if raw_kb_int else 0,
    }
    req_prompt_1k_quantiles = {
        "p50_k_tokens": _percentile_from_hist(prompt_1k_int, 50),
        "p90_k_tokens": _percentile_from_hist(prompt_1k_int, 90),
        "p95_k_tokens": _percentile_from_hist(prompt_1k_int, 95),
        "p99_k_tokens": _percentile_from_hist(prompt_1k_int, 99),
        "max_k_tokens": max(prompt_1k_int) if prompt_1k_int else 0,
    }

    total_bd_bytes = breakdown_sum.get("total_bytes", 0)
    breakdown_pct = {
        k: round(v / total_bd_bytes * 100.0, 2) if total_bd_bytes > 0 else 0.0
        for k, v in breakdown_sum.items()
        if k != "image_ref_count"
    }

    sess_cum_raw_mb = [r["cumulative_raw_bytes"] / (1024 * 1024) for r in session_rows]
    sess_steps = [r["steps"] for r in session_rows]
    sess_peaks = [r["peak_prompt_tokens"] for r in session_rows]

    report = {
        "schema_version": 1,
        "tool_version": __version__,
        "git_commit": _resolve_git_commit(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "anonymized": True,
        "wire_format": "deepseek-harness-messages-api (UTF-8 compact JSON)",
        "sources": host_labels,
        "source_summaries": source_summaries,
        "hardware_profiles": hardware_profiles,
        "population_levels": {
            "gzip": population_gzip_levels,
            "zstd": population_zstd_levels,
        },
        "overview": {
            "discovered_session_dirs": discovered_session_dirs,
            "matched_sessions": matched_sessions,
            "subagent_sessions": subagent_sessions,
            "seeded_sessions": seeded_sessions,
            "missing_seed_cutoff_sessions": missing_seed_cutoff_sessions,
            "bad_jsonl_lines": bad_jsonl_lines,
            "schema_versions": schema_versions,
            "skipped_inherited_requests": skipped_inherited,
            "skipped_non_deepseek_requests": skipped_unmatched,
            "compaction_events": compaction_events,
            "bytes_per_token_median": median_bpt,
            "bytes_per_token_quantiles": bpt_stats,
        },
        "observed_online_ttft_ms": {
            "all_providers": _ttft_summary_from_10ms_hist(ttft_10ms_all_hist),
            "deepseek_official": _ttft_summary_from_10ms_hist(ttft_10ms_official_hist),
        },
        "totals": _finalize_acc_metrics(totals),
        "request_quantiles": {
            "raw_payload_kb": req_raw_kb_quantiles,
            "prompt_tokens_k": req_prompt_1k_quantiles,
        },
        "session_quantiles": {
            "cumulative_raw_mb": _percentiles_from_values(sess_cum_raw_mb),
            "steps_per_session": _percentiles_from_values(sess_steps),
            "peak_prompt_tokens": _percentiles_from_values(sess_peaks),
        },
        "role_split": {k: _finalize_acc_metrics(v) for k, v in role_split.items()},
        "by_model_family": {
            k: _finalize_acc_metrics(v)
            for k, v in sorted(families.items(), key=lambda kv: kv[1]["requests"], reverse=True)
        },
        "by_context_bucket": [
            {"bucket": label, **_finalize_acc_metrics(buckets[label])}
            for label, _, _ in CONTEXT_BUCKETS
        ],
        "payload_breakdown": {
            "bytes": breakdown_sum,
            "share_pct": breakdown_pct,
        },
        "dense_real_anchors": dense_real_anchors,
        "extreme_suite": extreme_suite,
        # 保留紧凑脱敏直方图与匿名会话统计行，支持精确的多机 merge
        "_merge_state": {
            "totals_raw": totals,
            "buckets_raw": buckets,
            "families_raw": families,
            "role_split_raw": role_split,
            "raw_kb_hist": raw_kb_hist,
            "prompt_1k_hist": prompt_1k_hist,
            "ttft_10ms_all_hist": ttft_10ms_all_hist,
            "ttft_10ms_official_hist": ttft_10ms_official_hist,
            "session_rows": session_rows,
        },
    }
    _assert_no_internal_keys(report)
    return report


def _assert_no_internal_keys(obj: Any) -> None:
    """递归校验最终组装的脱敏报告中绝不含任何 `_internal_*` 调试/路径键。"""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.startswith("_internal_"):
                raise AssertionError(f"检测到禁止进入脱敏报告的内部字段: {k}")
            _assert_no_internal_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_internal_keys(item)


def merge_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """将多台主机各自生成的脱敏统计报告精确合并为统一报告。"""
    if not reports:
        raise ValueError("至少需要提供 1 份待合并的脱敏报告。")

    first = reports[0]
    pop_gzip = list(first["population_levels"]["gzip"])
    pop_zstd = list(first["population_levels"]["zstd"])
    ckeys = _codec_keys(tuple(pop_gzip), tuple(pop_zstd))

    host_labels: list[str] = []
    source_summaries: list[dict[str, Any]] = []
    hw_profiles: dict[str, Any] = {}
    discovered = 0
    matched = 0
    subagent_s = 0
    seeded_s = 0
    missing_seed_s = 0
    bad_lines = 0
    schema_versions: Counter[str] = Counter()
    skipped_inh = 0
    skipped_unm = 0
    compactions = 0

    totals = _empty_bucket_acc(ckeys)
    buckets = {label: _empty_bucket_acc(ckeys) for label, _, _ in CONTEXT_BUCKETS}
    families: dict[str, dict[str, Any]] = {}
    role_split = {
        "main": _empty_bucket_acc(ckeys),
        "subagent": _empty_bucket_acc(ckeys),
    }
    breakdown_sum: Counter[str] = Counter()
    raw_kb_hist: Counter[str] = Counter()
    prompt_1k_hist: Counter[str] = Counter()
    ttft_10ms_all_hist: Counter[str] = Counter()
    ttft_10ms_official_hist: Counter[str] = Counter()
    session_rows: list[dict[str, Any]] = []

    weighted_bpt_num = 0.0
    weighted_bpt_den = 0

    best_anchors_by_bucket: dict[str, dict[str, Any]] = {}
    best_extreme_suite: list[dict[str, Any]] = []

    for rep in reports:
        rep_pop = rep.get("population_levels") or {}
        if list(rep_pop.get("gzip", [])) != pop_gzip or list(rep_pop.get("zstd", [])) != pop_zstd:
            raise ValueError("待合并报告的 population_levels 不一致，无法直接合并。")
        if "_merge_state" not in rep or not isinstance(rep["_merge_state"], dict):
            raise ValueError("待合并报告缺少 `_merge_state`（可能已通过 --strip-merge-state 剥离），无法合并。")
        host_labels.extend(rep.get("sources", []))
        if rep.get("source_summaries"):
            source_summaries.extend(rep["source_summaries"])
        hw_profiles.update(rep.get("hardware_profiles", {}))
        ov = rep["overview"]
        discovered += ov["discovered_session_dirs"]
        matched += ov["matched_sessions"]
        subagent_s += ov["subagent_sessions"]
        seeded_s += ov["seeded_sessions"]
        missing_seed_s += int(ov.get("missing_seed_cutoff_sessions", 0))
        bad_lines += int(ov.get("bad_jsonl_lines", 0))
        for k, v in ov.get("schema_versions", {}).items():
            schema_versions[str(k)] += int(v)
        skipped_inh += ov["skipped_inherited_requests"]
        skipped_unm += ov["skipped_non_deepseek_requests"]
        compactions += ov["compaction_events"]

        ms = rep["_merge_state"]
        _add_acc(totals, ms["totals_raw"])
        for label, _, _ in CONTEXT_BUCKETS:
            if label in ms["buckets_raw"]:
                _add_acc(buckets[label], ms["buckets_raw"][label])
        for fam, f_acc in ms["families_raw"].items():
            if fam not in families:
                families[fam] = _empty_bucket_acc(ckeys)
            _add_acc(families[fam], f_acc)
        for rk in ("main", "subagent"):
            _add_acc(role_split[rk], ms["role_split_raw"][rk])

        for bk, bv in rep["payload_breakdown"]["bytes"].items():
            breakdown_sum[bk] += int(bv)
        for k, v in ms["raw_kb_hist"].items():
            raw_kb_hist[str(k)] += int(v)
        for k, v in ms["prompt_1k_hist"].items():
            prompt_1k_hist[str(k)] += int(v)
        for k, v in ms.get("ttft_10ms_all_hist", {}).items():
            ttft_10ms_all_hist[str(k)] += int(v)
        for k, v in ms.get("ttft_10ms_official_hist", {}).items():
            ttft_10ms_official_hist[str(k)] += int(v)
        session_rows.extend(ms["session_rows"])

        reqs = ms["totals_raw"]["requests"]
        if reqs > 0:
            weighted_bpt_num += float(ov["bytes_per_token_median"]) * reqs
            weighted_bpt_den += reqs

        # 合并每个上下文分桶的真实密集压测锚点（选取最贴近分桶典型体积的锚点，700K+ 取最大峰值）
        for anc in rep.get("dense_real_anchors", []):
            bname = anc["bucket"]
            prev = best_anchors_by_bucket.get(bname)
            if _is_better_anchor(bname, anc["benchmark"]["raw_bytes"], prev["benchmark"]["raw_bytes"] if prev else None):
                best_anchors_by_bucket[bname] = anc

        if len(rep.get("extreme_suite", [])) >= len(best_extreme_suite) and rep.get("extreme_suite"):
            best_extreme_suite = rep["extreme_suite"]

    merged_bpt = (
        round(weighted_bpt_num / weighted_bpt_den, 4)
        if weighted_bpt_den > 0
        else DEFAULT_ESTIMATED_BYTES_PER_TOKEN
    )
    session_rows.sort(key=lambda r: r["cumulative_raw_bytes"], reverse=True)
    ordered_anchors = [
        best_anchors_by_bucket[label]
        for label, _, _ in CONTEXT_BUCKETS
        if label in best_anchors_by_bucket
    ]

    return _assemble_report_dict(
        host_labels=host_labels,
        source_summaries=source_summaries,
        hardware_profiles=hw_profiles,
        discovered_session_dirs=discovered,
        matched_sessions=matched,
        subagent_sessions=subagent_s,
        seeded_sessions=seeded_s,
        missing_seed_cutoff_sessions=missing_seed_s,
        bad_jsonl_lines=bad_lines,
        schema_versions=dict(schema_versions),
        skipped_inherited=skipped_inh,
        skipped_unmatched=skipped_unm,
        compaction_events=compactions,
        totals=totals,
        buckets=buckets,
        families=families,
        role_split=role_split,
        breakdown_sum=dict(breakdown_sum),
        raw_kb_hist=dict(raw_kb_hist),
        prompt_1k_hist=dict(prompt_1k_hist),
        ttft_10ms_all_hist=dict(ttft_10ms_all_hist),
        ttft_10ms_official_hist=dict(ttft_10ms_official_hist),
        median_bpt=merged_bpt,
        bpt_stats={"request_weighted_mean_of_host_medians": merged_bpt},
        session_rows=session_rows,
        dense_real_anchors=ordered_anchors,
        extreme_suite=best_extreme_suite,
        population_gzip_levels=pop_gzip,
        population_zstd_levels=pop_zstd,
    )
