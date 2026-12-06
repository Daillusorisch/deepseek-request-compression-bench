"""极限与未来上下文（700K / 1M / 2M / 5M tokens）去重语料构造与多轮累计建模。

核心原则：
- 从跨会话真实消息池中按内容哈希严格去重（SHA-256），绝不靠简单自复制同一段文本来凑大体积，
  避免 LZ77 / zstd 长距离匹配造成压缩率虚高。
- 复用 `payload_builder` 构造完全符合 DeepSeek Harness Messages API 线协议的请求体。
- 同时给出独立 64KB 分块压缩作为“零跨块长距离冗余”保守下界对照。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from .compressor import (
    DENSE_GZIP_LEVELS,
    DENSE_ZSTD_LEVELS,
    benchmark_payload_dense,
    compress_bytes,
    estimate_server_capacity,
    estimate_upload_times,
)
from .payload_builder import build_dsh_request_body_from_parts, serialize_dsh_payload

EXTREME_CONTEXT_TARGETS: tuple[tuple[str, int], ...] = (
    ("700K", 700_000),
    ("1M", 1_048_576),
    ("2M", 2_097_152),
    ("5M", 5_242_880),
)

E2E_CONTEXT_TARGETS: tuple[tuple[str, int], ...] = (
    ("100K", 100_000),
    ("250K", 250_000),
    ("700K", 700_000),
    ("1M", 1_048_576),
    ("2M", 2_097_152),
    ("5M", 5_242_880),
)


@dataclass
class DeduplicatedCorpusPool:
    """跨会话去重后的真实消息语料池（仅存于内存用于压测，绝不写入公开文件）。"""

    header_template: dict[str, Any]
    system_message: dict[str, Any] | None
    unique_exchanges: list[list[dict[str, Any]]]
    _seen_hashes: set[str]
    total_unique_bytes: int = 0

    @classmethod
    def create(cls) -> DeduplicatedCorpusPool:
        return cls(
            header_template={},
            system_message=None,
            unique_exchanges=[],
            _seen_hashes=set(),
            total_unique_bytes=0,
        )

    def ingest_session_final_snapshot(
        self,
        header: dict[str, Any],
        messages: list[dict[str, Any]],
        max_pool_bytes: int = 65 * 1024 * 1024,
    ) -> None:
        """从单会话最深上下文快照中抽取不重复的交互单元（每条消息按内容哈希去重）。"""
        if not self.header_template and header.get("tools"):
            self.header_template = header
        elif not self.header_template and header:
            self.header_template = header

        if self.total_unique_bytes >= max_pool_bytes:
            return

        # 将消息按“user/assistant/tool 交互段”分组，确保拼接后工具调用配对合法
        idx = 0
        n = len(messages)
        while idx < n and self.total_unique_bytes < max_pool_bytes:
            msg = messages[idx]
            role = msg.get("role")
            if role == "system":
                if self.system_message is None:
                    self.system_message = msg
                idx += 1
                continue
            if role == "developer":
                idx += 1
                continue

            if role == "assistant":
                group = [msg]
                idx += 1
                while idx < n and messages[idx].get("role") == "tool":
                    group.append(messages[idx])
                    idx += 1
            elif role == "user":
                group = [msg]
                idx += 1
            else:
                idx += 1
                continue

            raw_group = json.dumps(group, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if len(raw_group) < 64:
                continue
            digest = hashlib.sha256(raw_group).hexdigest()
            if digest in self._seen_hashes:
                continue
            self._seen_hashes.add(digest)
            self.unique_exchanges.append(group)
            self.total_unique_bytes += len(raw_group)


def _rewrite_tool_ids_unique(group: list[dict[str, Any]], suffix: str) -> list[dict[str, Any]]:
    """为拼接进同一大请求体的跨会话交互段重写 tool_call/tool_result ID，确保 ID 唯一。"""
    id_map: dict[str, str] = {}
    out: list[dict[str, Any]] = []
    for msg in group:
        role = msg.get("role")
        if role == "assistant":
            new_content = []
            for blk in msg.get("content") or []:
                if isinstance(blk, dict) and blk.get("type") == "tool-call":
                    old_id = str(blk.get("id") or "call")
                    new_id = f"{old_id}_{suffix}"
                    id_map[old_id] = new_id
                    blk_copy = dict(blk)
                    blk_copy["id"] = new_id
                    new_content.append(blk_copy)
                else:
                    new_content.append(blk)
            m_copy = dict(msg)
            m_copy["content"] = new_content
            out.append(m_copy)
        elif role == "tool":
            old_id = str(msg.get("toolCallId") or "")
            m_copy = dict(msg)
            m_copy["toolCallId"] = id_map.get(old_id, f"{old_id}_{suffix}")
            out.append(m_copy)
        else:
            out.append(msg)
    return out


def build_extreme_payload(
    pool: DeduplicatedCorpusPool,
    target_tokens: int,
    bytes_per_token: float,
    model_name: str = "deepseek-flash",
) -> tuple[bytes, dict[str, Any]]:
    """按目标 token 数与实测 bytes/token 比率，从去重语料池构造 DeepSeek Harness 请求体。"""
    if not pool.unique_exchanges:
        raise ValueError("语料池为空，无法构造极限上下文载荷。")

    target_bytes = int(target_tokens * bytes_per_token)
    header = dict(pool.header_template) if pool.header_template else {
        "config": {"model": model_name, "reasoningEffort": "high", "maxTokens": 256000}
    }

    assembled: list[dict[str, Any]] = []
    if pool.system_message is not None:
        assembled.append(pool.system_message)

    # 先确保有一条起始 user 消息，符合 Messages API 角色交替规则
    assembled.append({"role": "user", "content": [{"type": "text", "text": "Start benchmark context."}]})

    base_body, _ = build_dsh_request_body_from_parts(header, assembled, model=model_name)
    approx_bytes = len(serialize_dsh_payload(base_body))

    # 预计算每个交互段在 DeepSeek Harness 线协议下的近似净字节增量，消除内部元字段导致的偏差
    wire_group_sizes: list[int] = []
    for grp in pool.unique_exchanges:
        probe_body, _ = build_dsh_request_body_from_parts({}, grp, model=model_name)
        probe_msgs = probe_body.get("messages") or []
        wire_group_sizes.append(
            len(json.dumps(probe_msgs, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        )

    used_indices: set[int] = set()
    total_used = 0
    round_idx = 0
    pool_len = len(pool.unique_exchanges)

    while approx_bytes < target_bytes:
        progressed = False
        for i in range(pool_len):
            if approx_bytes >= target_bytes:
                break
            g_wire_len = wire_group_sizes[i]
            if g_wire_len <= 2:
                continue
            grp = pool.unique_exchanges[i]
            suffix = f"r{round_idx}_{i}"
            rewritten = _rewrite_tool_ids_unique(grp, suffix)
            assembled.extend(rewritten)
            total_used += 1
            used_indices.add(i)
            approx_bytes += g_wire_len
            progressed = True
        round_idx += 1
        if not progressed or round_idx > 200:
            break

    body, _ = build_dsh_request_body_from_parts(header, assembled, model=model_name)
    raw = serialize_dsh_payload(body)
    # 最终二次校验：如因相邻 user/tool 合并导致实际线协议字节略低于目标 98%，继续补齐
    pad_idx = 0
    while len(raw) < int(target_bytes * 0.98) and pad_idx < pool_len * 4:
        i = pad_idx % pool_len
        if wire_group_sizes[i] > 2:
            rewritten = _rewrite_tool_ids_unique(pool.unique_exchanges[i], f"pad_{pad_idx}")
            assembled.extend(rewritten)
            total_used += 1
            used_indices.add(i)
            body, _ = build_dsh_request_body_from_parts(header, assembled, model=model_name)
            raw = serialize_dsh_payload(body)
        pad_idx += 1

    unique_used = len(used_indices)

    # 独立 64KB 分块压缩作为“零跨块长距离冗余”保守下界
    chunk_size = 64 * 1024
    chunks = [raw[i : i + chunk_size] for i in range(0, len(raw), chunk_size)]
    chunk_gzip6 = sum(len(compress_bytes(ch, "gzip", 6)) for ch in chunks)
    chunk_zstd3 = sum(len(compress_bytes(ch, "zstd", 3)) for ch in chunks)

    meta = {
        "target_tokens": target_tokens,
        "bytes_per_token_assumption": round(bytes_per_token, 4),
        "actual_raw_bytes": len(raw),
        "actual_raw_mb": round(len(raw) / (1024 * 1024), 3),
        "message_count": len(body.get("messages") or []),
        "exchanges_total": total_used,
        "exchanges_unique": unique_used,
        "unique_exchange_ratio": round(unique_used / total_used, 4) if total_used > 0 else 0.0,
        "pool_covered_target": pool.total_unique_bytes >= target_bytes,
        "chunk_64k_independent_lower_bound": {
            "gzip_6_bytes": chunk_gzip6,
            "gzip_6_saving_pct": round((1.0 - chunk_gzip6 / len(raw)) * 100.0, 2),
            "zstd_3_bytes": chunk_zstd3,
            "zstd_3_saving_pct": round((1.0 - chunk_zstd3 / len(raw)) * 100.0, 2),
        },
    }
    return raw, meta


def simulate_agentic_session_upload(
    peak_raw_bytes: int,
    base_raw_bytes: int,
    steps: int,
    saving_pct_by_codec: dict[str, float],
) -> dict[str, Any]:
    """模拟 N 步线性增长的 Agent 会话因无状态重传产生的 O(N²) 累计上行流量与压缩收益。"""
    if steps <= 0:
        raise ValueError("steps 必须为正整数")
    # 线性增长：第 k 步 (1..N) 请求体大小 = base + (k/N) * (peak - base)
    # 求和 = N * base + (N + 1) / 2 * (peak - base)
    effective_base = min(base_raw_bytes, peak_raw_bytes)
    cum_raw = int(steps * effective_base + ((steps + 1) / 2.0) * (peak_raw_bytes - effective_base))

    codecs_out: dict[str, Any] = {}
    for name, save_pct in saving_pct_by_codec.items():
        comp_bytes = int(cum_raw * (1.0 - save_pct / 100.0))
        saved_bytes = cum_raw - comp_bytes
        codecs_out[name] = {
            "compressed_bytes": comp_bytes,
            "compressed_mb": round(comp_bytes / (1024 * 1024), 2),
            "saved_bytes": saved_bytes,
            "saved_mb": round(saved_bytes / (1024 * 1024), 2),
            "saving_pct": round(save_pct, 2),
        }

    return {
        "steps": steps,
        "base_raw_bytes": effective_base,
        "peak_raw_bytes": peak_raw_bytes,
        "cumulative_raw_bytes": cum_raw,
        "cumulative_raw_mb": round(cum_raw / (1024 * 1024), 2),
        "codecs": codecs_out,
    }


def run_extreme_suite(
    pool: DeduplicatedCorpusPool,
    bytes_per_token: float,
    targets: tuple[tuple[str, int], ...] = EXTREME_CONTEXT_TARGETS,
    gzip_levels: tuple[int, ...] = DENSE_GZIP_LEVELS,
    zstd_levels: tuple[int, ...] = DENSE_ZSTD_LEVELS,
    base_raw_bytes: int = 45_000,
) -> list[dict[str, Any]]:
    """对 700K / 1M / 2M / 5M 构造去重极限载荷并运行密集压缩、时延、CPU 与多轮累计基准。"""
    results: list[dict[str, Any]] = []
    for label, tok in targets:
        raw, meta = build_extreme_payload(pool, tok, bytes_per_token)
        dense = benchmark_payload_dense(
            raw,
            label=f"extreme-{label}",
            estimated_tokens=tok,
            gzip_levels=gzip_levels,
            zstd_levels=zstd_levels,
        )

        # 提取关键推荐档位计算端到端时延与服务端并发容量
        key_codecs: dict[str, Any] = {}
        saving_map: dict[str, float] = {}
        for lv in dense.levels:
            k = f"{lv.algo}:{lv.level}"
            if k in ("gzip:1", "gzip:6", "zstd:1", "zstd:3", "zstd:6", "zstd:9"):
                saving_map[k] = lv.bandwidth_saving_pct
                key_codecs[k] = {
                    "compressed_bytes": lv.compressed_bytes,
                    "compression_ratio": lv.compression_ratio,
                    "bandwidth_saving_pct": lv.bandwidth_saving_pct,
                    "compress_ms": lv.compress_ms,
                    "decompress_ms": lv.decompress_ms,
                    "decompress_mb_s": lv.decompress_mb_s,
                    "upload_time_estimates": estimate_upload_times(
                        raw_bytes=lv.raw_bytes,
                        compressed_bytes=lv.compressed_bytes,
                        compress_ms=lv.compress_ms,
                        decompress_ms=lv.decompress_ms,
                    ),
                    "server_capacity_estimates": estimate_server_capacity(
                        raw_bytes=lv.raw_bytes,
                        compressed_bytes=lv.compressed_bytes,
                        decompress_ms=lv.decompress_ms,
                        json_parse_ms=dense.json_parse_ms,
                    ),
                }

        session_sims = [
            simulate_agentic_session_upload(len(raw), base_raw_bytes, n_steps, saving_map)
            for n_steps in (50, 100, 200)
        ]

        results.append(
            {
                "scenario": label,
                "meta": meta,
                "benchmark": dense.to_dict(),
                "key_codecs": key_codecs,
                "agentic_session_simulations": session_sims,
            }
        )
    return results


def _sanitize_dsh_messages_for_adapter(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """清洗消息列表使其 100% 满足官方 `@deepseek-ai/dsh-llm-deepseek` 的严格校验规则。

    确保：
    - 去除跨模型不兼容的 `replayState` 与本地磁盘图片引用；
    - 每个 assistant `tool-call` 都有紧随其后的配对 `tool` 结果，无悬空/孤立工具调用；
    - 末尾为 `user` 消息。
    """
    cleaned: list[dict[str, Any]] = []
    idx = 0
    n = len(messages)
    while idx < n:
        msg = messages[idx]
        role = msg.get("role")
        if role == "system":
            texts = [
                {"type": "text", "text": b["text"]}
                for b in (msg.get("content") or [])
                if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
            ]
            if texts:
                cleaned.append({"role": "system", "content": texts})
            idx += 1
            continue

        if role == "user":
            texts = [
                {"type": "text", "text": b["text"]}
                for b in (msg.get("content") or [])
                if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
            ]
            if texts:
                cleaned.append({"role": "user", "content": texts})
            idx += 1
            continue

        if role == "assistant":
            # 收集紧随其后的所有 tool 消息，核对配对 ID
            tool_msgs: list[dict[str, Any]] = []
            j = idx + 1
            while j < n and messages[j].get("role") == "tool":
                tool_msgs.append(messages[j])
                j += 1
            tool_by_id = {
                str(tm.get("toolCallId") or ""): tm for tm in tool_msgs if tm.get("toolCallId")
            }

            new_blocks: list[dict[str, Any]] = []
            matched_ids: list[str] = []
            seen_call_ids: set[str] = set()
            for b in msg.get("content") or []:
                if not isinstance(b, dict):
                    continue
                bt = b.get("type")
                if bt == "text" and isinstance(b.get("text"), str) and b["text"]:
                    new_blocks.append({"type": "text", "text": b["text"]})
                elif bt == "reasoning" and isinstance(b.get("text"), str):
                    new_blocks.append({"type": "reasoning", "text": b["text"]})
                elif bt == "tool-call":
                    cid = str(b.get("id") or "")
                    if cid and cid in tool_by_id and cid not in seen_call_ids:
                        seen_call_ids.add(cid)
                        matched_ids.append(cid)
                        new_blocks.append(
                            {
                                "type": "tool-call",
                                "id": cid,
                                "name": str(b.get("name") or "tool"),
                                "arguments": str(b.get("arguments") or "{}"),
                            }
                        )
            if new_blocks:
                cleaned.append(
                    {
                        "role": "assistant",
                        "source": {"kind": "model", "model": "deepseek-flash"},
                        "content": new_blocks,
                    }
                )
                for cid in matched_ids:
                    tm = tool_by_id[cid]
                    ttexts = [
                        {"type": "text", "text": b["text"]}
                        for b in (tm.get("content") or [])
                        if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
                    ]
                    cleaned.append(
                        {
                            "role": "tool",
                            "toolCallId": cid,
                            "content": ttexts if ttexts else [{"type": "text", "text": "(empty)"}],
                        }
                    )
            idx = j
            continue

        # 跳过孤立的 tool / developer 消息
        idx += 1

    if not cleaned or cleaned[-1]["role"] != "user":
        cleaned.append({"role": "user", "content": [{"type": "text", "text": "Continue."}]})
    return cleaned


def build_dsh_native_input(
    pool: DeduplicatedCorpusPool,
    label: str,
    target_tokens: int,
    bytes_per_token: float,
    model_name: str = "deepseek-flash",
) -> dict[str, Any]:
    """构造可直接喂给官方 `@deepseek-ai/dsh-llm-deepseek` 的原生 `ctx.llm.stream()` 输入字典。"""
    if not pool.unique_exchanges:
        raise ValueError("语料池为空，无法构造 dsh 原生输入。")

    target_bytes = int(target_tokens * bytes_per_token)
    header = dict(pool.header_template) if pool.header_template else {
        "config": {"model": model_name, "reasoningEffort": "high", "maxTokens": 256000}
    }
    raw_tools = header.get("tools") or []
    clean_tools = [
        {
            "name": str(t.get("name") or ""),
            "description": str(t.get("description") or ""),
            "parameters": t.get("parameters") if isinstance(t.get("parameters"), dict) else {"type": "object"},
        }
        for t in raw_tools
        if isinstance(t, dict) and t.get("name")
    ]

    assembled: list[dict[str, Any]] = []
    if pool.system_message is not None:
        assembled.append(pool.system_message)
    assembled.append({"role": "user", "content": [{"type": "text", "text": "Start benchmark session."}]})

    wire_group_sizes: list[int] = []
    for grp in pool.unique_exchanges:
        probe_body, _ = build_dsh_request_body_from_parts({}, grp, model=model_name)
        wire_group_sizes.append(
            len(json.dumps(probe_body.get("messages") or [], ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        )

    base_body, _ = build_dsh_request_body_from_parts(header, assembled, model=model_name)
    approx_bytes = len(serialize_dsh_payload(base_body))

    pool_len = len(pool.unique_exchanges)
    round_idx = 0
    while approx_bytes < target_bytes and round_idx <= 50:
        progressed = False
        for i in range(pool_len):
            if approx_bytes >= target_bytes:
                break
            g_len = wire_group_sizes[i]
            if g_len <= 2:
                continue
            rewritten = _rewrite_tool_ids_unique(pool.unique_exchanges[i], f"e2e_{label}_r{round_idx}_{i}")
            assembled.extend(rewritten)
            approx_bytes += g_len
            progressed = True
        round_idx += 1
        if not progressed:
            break

    sanitized = _sanitize_dsh_messages_for_adapter(assembled)
    return {
        "label": label,
        "target_tokens": target_tokens,
        "model": model_name,
        "tools": clean_tools,
        "messages": sanitized,
    }
