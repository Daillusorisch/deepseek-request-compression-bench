"""DeepSeek Harness (`dsh`) v0 / v3 / v4 会话日志解析器。

核心能力：
1. 递归扫描会话目录，自动忽略 `session.lock`，对同一会话目录内多版本日志仅取最新版本。
2. 完整回放 `surfaceOp`（`append` 与 `replace` 范围覆盖），还原每一步发出前的真实上下文消息列表。
3. 兼容 v0 / v3 / v4 的 `request/header`、`system/message`、`tool/result` 结构差异。
4. 精确处理 `isSeeded=true` 分叉会话：`session/end-seed` (`data.inherited=true`) 之前的事件
   仅用于上下文回放，不重复计为本会话新发出的 API 请求。
5. 覆盖所有主会话 (`delegationDepth=0`) 与子 Agent (`delegationDepth>=1`)。
"""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .model_filter import ModelFilter
from .zstd_compat import open_zstd_read

_SESSION_FILE_RE = re.compile(r"^session(?:\.v(\d+))?\.jsonl(?:\.zstd)?$")

_SURFACE_TYPES = frozenset(
    {
        "system/message",
        "developer/message",
        "user/message",
        "assistant/message",
        "tool/result",
    }
)


@dataclass
class DiscoveredSession:
    """去重后的单个会话文件描述符。"""

    path: Path
    version_hint: int
    is_compressed: bool
    file_size_bytes: int


@dataclass
class StepUsage:
    """单步 API 调用的 token 用量统计。"""

    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    @property
    def prompt_tokens(self) -> int:
        direct = self.input_tokens + self.cache_read_tokens + self.cache_write_tokens
        if direct > 0:
            return direct
        if self.total_tokens > self.output_tokens:
            return self.total_tokens - self.output_tokens
        return 0

    @property
    def cache_hit_ratio(self) -> float | None:
        pt = self.prompt_tokens
        if pt <= 0:
            return None
        return self.cache_read_tokens / pt


@dataclass
class ReconstructedStep:
    """单个真实发出的 API 请求快照（紧邻模型生成前）。"""

    session_index: int
    schema_version: int
    delegation_depth: int
    is_subagent: bool
    turn: int
    step: int
    seq: int
    provider: str
    model: str
    model_family: str
    header: dict[str, Any]
    messages: list[dict[str, Any]]
    usage: StepUsage
    is_compacted_history: bool = False
    observed_ttft_ms: float | None = None


@dataclass
class SessionScanSummary:
    """单会话扫描后的匿名元数据（不含任何路径、ID 或文本原文）。"""

    schema_version: int = 0
    delegation_depth: int = 0
    is_subagent: bool = False
    is_seeded: bool = False
    inherited_cutoff_seq: int = -1
    missing_seed_cutoff: bool = False
    bad_jsonl_lines: int = 0
    total_events: int = 0
    total_assistant_steps: int = 0
    skipped_inherited_steps: int = 0
    skipped_unmatched_model_steps: int = 0
    matched_steps: int = 0
    compaction_events: int = 0
    subagent_spawns: int = 0
    file_size_bytes: int = 0
    model_families_seen: set[str] = field(default_factory=set)


def discover_session_files(sessions_dir: str | Path) -> list[DiscoveredSession]:
    """扫描会话根目录，按会话子目录去重（每个目录仅保留最高版本日志文件）。"""
    root = Path(sessions_dir)
    if not root.exists():
        raise FileNotFoundError(f"会话目录不存在: {root}")

    if root.is_file():
        m = _SESSION_FILE_RE.match(root.name)
        if not m:
            raise ValueError(f"不支持的会话文件名: {root.name}")
        ver = int(m.group(1)) if m.group(1) else 0
        return [
            DiscoveredSession(
                path=root,
                version_hint=ver,
                is_compressed=root.name.endswith(".zstd"),
                file_size_bytes=root.stat().st_size,
            )
        ]

    best_by_dir: dict[Path, DiscoveredSession] = {}
    for p in root.rglob("session*"):
        if not p.is_file():
            continue
        m = _SESSION_FILE_RE.match(p.name)
        if not m:
            continue
        ver = int(m.group(1)) if m.group(1) else 0
        is_zstd = p.name.endswith(".zstd")
        cand = DiscoveredSession(
            path=p,
            version_hint=ver,
            is_compressed=is_zstd,
            file_size_bytes=p.stat().st_size,
        )
        parent = p.parent
        prev = best_by_dir.get(parent)
        if prev is None:
            best_by_dir[parent] = cand
        else:
            # 优先更高 schema 版本；同版本优先 .zstd，再优先更大文件
            cand_key = (cand.version_hint, int(cand.is_compressed), cand.file_size_bytes)
            prev_key = (prev.version_hint, int(prev.is_compressed), prev.file_size_bytes)
            if cand_key > prev_key:
                best_by_dir[parent] = cand

    return sorted(best_by_dir.values(), key=lambda item: str(item.path))


def _iter_jsonl_events(
    path: Path,
    is_compressed: bool,
    bad_lines_out: list[int] | None = None,
) -> Iterator[dict[str, Any]]:
    """逐行流式读取 JSONL（支持纯文本或 zstd 压缩），并统计无法解析的坏行数量。"""
    if is_compressed:
        with open_zstd_read(path) as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    if bad_lines_out is not None:
                        bad_lines_out[0] += 1
                    continue
    else:
        with path.open("rb") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    if bad_lines_out is not None:
                        bad_lines_out[0] += 1
                    continue


def _normalize_tool_result_message(msg: dict[str, Any]) -> dict[str, Any]:
    """将 v0 / v3 嵌套 wrapper 形态的 tool/result 统一归一化为 v4 形态。"""
    if msg.get("role") == "tool" and "toolCallId" in msg:
        return msg

    content = msg.get("content")
    if isinstance(content, list) and len(content) == 1:
        first = content[0]
        if isinstance(first, dict) and first.get("type") == "tool-result":
            normalized: dict[str, Any] = {
                "role": "tool",
                "toolCallId": first.get("toolCallId", ""),
                "content": first.get("content", []),
            }
            if "isError" in first:
                normalized["isError"] = first["isError"]
            elif "isError" in msg:
                normalized["isError"] = msg["isError"]
            return normalized

    call_id = msg.get("toolCallId")
    if not call_id and isinstance(msg.get("source"), dict):
        call_id = msg["source"].get("callId", "")
    normalized_fallback: dict[str, Any] = {
        "role": "tool",
        "toolCallId": call_id or "",
        "content": content if isinstance(content, list) else [],
    }
    if "isError" in msg:
        normalized_fallback["isError"] = msg["isError"]
    return normalized_fallback


def _extract_surface_message(event: dict[str, Any]) -> dict[str, Any] | None:
    """从 surface 合法事件提取标准内部消息对象（对齐 dsh-session deriveEventMessage）。"""
    etype = event.get("type")
    data = event.get("data")
    if not isinstance(data, dict):
        return None

    if etype == "user/message":
        return data
    if etype in ("system/message", "developer/message", "assistant/message"):
        msg = data.get("message")
        if not isinstance(msg, dict):
            return None
        content = msg.get("content")
        if not isinstance(content, list) or len(content) == 0:
            return None
        return msg
    if etype == "tool/result":
        msg = data.get("message")
        if not isinstance(msg, dict):
            return None
        return _normalize_tool_result_message(msg)
    return None


def _extract_usage(event: dict[str, Any]) -> StepUsage:
    """提取 assistant/message 中的 token 用量（兼容直接 usage 与 stream 尾部 usage 块）。"""
    data = event.get("data")
    if not isinstance(data, dict):
        return StepUsage()

    usage = data.get("usage")
    if not isinstance(usage, dict):
        stream = data.get("stream")
        if isinstance(stream, list):
            for item in reversed(stream):
                if isinstance(item, dict) and item.get("type") == "chunk":
                    ch = item.get("chunk")
                    if isinstance(ch, dict) and ch.get("type") == "usage":
                        u = ch.get("usage")
                        if isinstance(u, dict):
                            usage = u
                            break
    if not isinstance(usage, dict):
        return StepUsage()

    return StepUsage(
        input_tokens=int(usage.get("inputTokens") or 0),
        cache_read_tokens=int(usage.get("cacheReadTokens") or 0),
        cache_write_tokens=int(usage.get("cacheWriteTokens") or 0),
        output_tokens=int(usage.get("outputTokens") or 0),
        total_tokens=int(usage.get("totalTokens") or 0),
    )


def _apply_surface_op(
    surface_seqs: list[int],
    messages_by_seq: dict[int, dict[str, Any]],
    event: dict[str, Any],
) -> None:
    """执行单条事件的 surface 折叠（append / replace 范围覆盖）。"""
    etype = event.get("type")
    if etype not in _SURFACE_TYPES:
        return
    op = event.get("surfaceOp")
    if op is None:
        return
    seq = event.get("seq")
    if not isinstance(seq, int):
        return

    msg = _extract_surface_message(event)
    if msg is not None:
        messages_by_seq[seq] = msg

    if op == "append":
        surface_seqs.append(seq)
        return

    if isinstance(op, dict) and op.get("op") == "replace":
        start_seq = op.get("startSeq")
        end_seq = op.get("endSeq")
        replaced_seqs: list[int] = []
        try:
            start_idx = surface_seqs.index(start_seq)
            end_idx = surface_seqs.index(end_seq)
        except ValueError:
            # 容错处理异常/截断日志中的 replace，回退为安全替换或追加
            if isinstance(start_seq, int) and isinstance(end_seq, int):
                new_seqs: list[int] = []
                inserted = False
                for s in surface_seqs:
                    if start_seq <= s <= end_seq:
                        replaced_seqs.append(s)
                        if not inserted:
                            new_seqs.append(seq)
                            inserted = True
                    else:
                        new_seqs.append(s)
                if not inserted:
                    new_seqs.append(seq)
                surface_seqs[:] = new_seqs
                for old_s in replaced_seqs:
                    if old_s != seq:
                        messages_by_seq.pop(old_s, None)
            return
        if start_idx <= end_idx:
            replaced_seqs = surface_seqs[start_idx : end_idx + 1]
            surface_seqs[start_idx : end_idx + 1] = [seq]
            for old_s in replaced_seqs:
                if old_s != seq:
                    messages_by_seq.pop(old_s, None)


def _find_inherited_cutoff(events: list[dict[str, Any]], is_seeded: bool) -> int:
    """定位分叉会话的继承前缀截止 seq。"""
    if not is_seeded:
        return -1
    cutoff = -1
    for ev in events:
        if ev.get("type") == "session/end-seed":
            data = ev.get("data")
            if isinstance(data, dict) and data.get("inherited") is True:
                seq = ev.get("seq")
                if isinstance(seq, int) and seq > cutoff:
                    cutoff = seq
    return cutoff


def _extract_observed_ttft_ms(
    event: dict[str, Any],
    last_request_context_time: int | float | None,
) -> float | None:
    """从 request/context 到 assistant/message 首个 stream chunk 的时间戳差提取实测端到端 TTFT（ms）。"""
    if last_request_context_time is None:
        return None
    data = event.get("data")
    if not isinstance(data, dict):
        return None
    stream = data.get("stream")
    if not isinstance(stream, list) or not stream:
        return None
    first = stream[0]
    if not isinstance(first, dict):
        return None
    t_first = first.get("time")
    if not isinstance(t_first, (int, float)):
        return None
    dt = float(t_first) - float(last_request_context_time)
    if 0.0 < dt < 120_000.0:
        return dt
    return None


def parse_session_steps(
    session: DiscoveredSession,
    model_filter: ModelFilter,
    session_index: int = 0,
    summary_out: SessionScanSummary | None = None,
) -> Iterator[ReconstructedStep]:
    """解析单个会话日志，按时间顺序产出所有命中模型的真实 API 请求快照。"""
    bad_counter = [0]
    events = list(_iter_jsonl_events(session.path, session.is_compressed, bad_lines_out=bad_counter))
    summary = summary_out if summary_out is not None else SessionScanSummary()
    summary.file_size_bytes = session.file_size_bytes
    summary.bad_jsonl_lines = bad_counter[0]
    if not events:
        return

    header_event = events[0]
    schema_version = int(header_event.get("version") or session.version_hint or 0)
    delegation_depth = int(header_event.get("delegationDepth") or 0)
    is_seeded = bool(header_event.get("isSeeded", False))
    inherited_cutoff = _find_inherited_cutoff(events, is_seeded)

    summary.schema_version = schema_version
    summary.delegation_depth = delegation_depth
    summary.is_subagent = delegation_depth > 0
    summary.is_seeded = is_seeded
    summary.inherited_cutoff_seq = inherited_cutoff
    if is_seeded and inherited_cutoff < 0:
        summary.missing_seed_cutoff = True
        warnings.warn(
            "分叉会话 (isSeeded=true) 缺失 session/end-seed(inherited=true) 事件，"
            "无法剥离继承前缀（可能为截断日志）。",
            UserWarning,
            stacklevel=2,
        )
    summary.total_events = len(events)

    surface_seqs: list[int] = []
    messages_by_seq: dict[int, dict[str, Any]] = {}
    current_header: dict[str, Any] = {}
    selected_provider = ""
    selected_model = ""
    has_compacted = False
    last_request_context_time: int | float | None = None

    for ev in events[1:]:
        etype = ev.get("type")
        seq = ev.get("seq")
        seq_int = seq if isinstance(seq, int) else -1
        data = ev.get("data") if isinstance(ev.get("data"), dict) else {}

        if etype == "request/context":
            t_val = ev.get("time")
            if isinstance(t_val, (int, float)):
                last_request_context_time = t_val
            continue

        if etype == "model/selection":
            selected_provider = str(data.get("provider") or selected_provider)
            selected_model = str(data.get("model") or selected_model)
            continue

        if etype == "request/header":
            hdr = data.get("header")
            if isinstance(hdr, dict):
                current_header = hdr
                cfg = hdr.get("config")
                if isinstance(cfg, dict):
                    if cfg.get("provider"):
                        selected_provider = str(cfg["provider"])
                    if cfg.get("model"):
                        selected_model = str(cfg["model"])
            continue

        if etype == "compaction/summary":
            summary.compaction_events += 1
            has_compacted = True
            continue

        if etype == "subagent/catalog":
            summary.subagent_spawns += 1
            continue

        if etype == "assistant/message":
            summary.total_assistant_steps += 1
            # 先基于“当前 assistant 回复写入之前”的 surface 构造该次请求快照
            is_inherited = is_seeded and inherited_cutoff >= 0 and seq_int <= inherited_cutoff
            if is_inherited:
                summary.skipped_inherited_steps += 1
            else:
                cfg = current_header.get("config") if isinstance(current_header.get("config"), dict) else {}
                provider = str(cfg.get("provider") or selected_provider or "")
                model = str(cfg.get("model") or selected_model or "")
                match = model_filter.match(model, provider)
                if not match.matched:
                    summary.skipped_unmatched_model_steps += 1
                else:
                    summary.matched_steps += 1
                    assert match.family is not None
                    summary.model_families_seen.add(match.family)
                    active_messages = [
                        messages_by_seq[s] for s in surface_seqs if s in messages_by_seq
                    ]
                    obs_ttft = _extract_observed_ttft_ms(ev, last_request_context_time)
                    yield ReconstructedStep(
                        session_index=session_index,
                        schema_version=schema_version,
                        delegation_depth=delegation_depth,
                        is_subagent=delegation_depth > 0,
                        turn=int(data.get("turn") or 0),
                        step=int(data.get("step") or 0),
                        seq=seq_int,
                        provider=provider,
                        model=model,
                        model_family=match.family,
                        header=current_header,
                        messages=active_messages,
                        usage=_extract_usage(ev),
                        is_compacted_history=has_compacted,
                        observed_ttft_ms=obs_ttft,
                    )
            last_request_context_time = None
            # 再将本条 assistant/message 折叠进 surface，供下一步请求携带
            _apply_surface_op(surface_seqs, messages_by_seq, ev)
            continue

        _apply_surface_op(surface_seqs, messages_by_seq, ev)
