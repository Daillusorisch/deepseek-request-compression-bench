"""DeepSeek Harness (`@deepseek-ai/dsh-llm-deepseek`) 官方请求体构造与序列化模块。

严格对齐 `dsh-llm-deepseek` 中 `serialize()` 的线协议（DeepSeek Messages API，
Anthropic 兼容 `/v1/messages`）与 Node.js `JSON.stringify(body)` 紧凑 UTF-8 编码。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .parser import ReconstructedStep

DEFAULT_MAX_TOKENS = 256_000


@dataclass(frozen=True)
class PayloadBreakdown:
    """单个请求体各组成部分的字节统计（完全脱敏，仅含字节数与块计数）。"""

    total_bytes: int
    system_bytes: int
    tools_bytes: int
    messages_bytes: int
    thinking_text_bytes: int
    tool_result_text_bytes: int
    tool_use_bytes: int
    assistant_text_bytes: int
    user_text_bytes: int
    message_count: int
    tool_definition_count: int
    image_ref_count: int


def _parse_tool_input(raw_args: Any) -> dict[str, Any]:
    """对齐 dsh-llm-deepseek toolInput()：将 tool-call 参数解析为 JSON 对象。"""
    if isinstance(raw_args, dict):
        return raw_args
    if not isinstance(raw_args, str):
        return {}
    try:
        parsed = json.loads(raw_args)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _extract_replay_signatures(message: dict[str, Any], target_model: str) -> dict[int, str]:
    """提取同模型 deepseek-messages 原生 thinking signature（对齐官方 validateReplay 校验）。"""
    src = message.get("source")
    if not isinstance(src, dict) or src.get("kind") != "model":
        return {}
    replay = src.get("replayState")
    if not isinstance(replay, dict):
        return {}
    resp = replay.get("response")
    if not isinstance(resp, dict):
        return {}
    if resp.get("kind") != "deepseek-messages" or resp.get("version") != 1:
        return {}
    if resp.get("model") != target_model:
        return {}
    blocks = replay.get("blocks")
    content = message.get("content")
    if not isinstance(blocks, list) or not isinstance(content, list) or len(blocks) != len(content):
        return {}
    sigs: dict[int, str] = {}
    for idx, (blk, content_blk) in enumerate(zip(blocks, content)):
        if not isinstance(blk, dict) or not isinstance(content_blk, dict):
            return {}
        btype = blk.get("type")
        if btype != content_blk.get("type") or btype not in ("text", "reasoning", "tool-call"):
            return {}
        if btype == "reasoning" and isinstance(blk.get("signature"), str):
            sigs[idx] = blk["signature"]
    return sigs


def _map_input_blocks(blocks: Any) -> tuple[list[dict[str, Any]], int]:
    """映射 user / tool-result 的内容块（text 与 Files API 图片引用）。"""
    if not isinstance(blocks, list):
        return [], 0
    out: list[dict[str, Any]] = []
    image_refs = 0
    for blk in blocks:
        if not isinstance(blk, dict):
            continue
        btype = blk.get("type")
        if btype == "text":
            text = blk.get("text")
            if isinstance(text, str) and text:
                out.append({"type": "text", "text": text})
        elif btype == "image":
            # DeepSeek Harness 默认走 Files API 引用上传图片，不内联巨型 base64
            image_refs += 1
            att = blk.get("attachment")
            att_id = att.get("attachmentId") if isinstance(att, dict) else None
            file_id = f"file_{att_id}" if isinstance(att_id, str) and att_id else "file_ref"
            out.append({"type": "text", "text": f"[image attachment {file_id}]"})
            out.append({"type": "image", "source": {"type": "file", "file_id": file_id}})
        # reasoning / tool-call 块在 user/tool-result 中忽略（与 dsh-llm-deepseek 一致）
    return out, image_refs


def _map_assistant_blocks(message: dict[str, Any], target_model: str) -> list[dict[str, Any]]:
    """映射 assistant 内容块（text / thinking / tool_use）。"""
    content = message.get("content")
    if not isinstance(content, list):
        return []
    sigs = _extract_replay_signatures(message, target_model)
    out: list[dict[str, Any]] = []
    for idx, blk in enumerate(content):
        if not isinstance(blk, dict):
            continue
        btype = blk.get("type")
        if btype == "text":
            text = blk.get("text")
            if isinstance(text, str) and len(text) > 0:
                out.append({"type": "text", "text": text})
        elif btype == "reasoning":
            text = blk.get("text")
            if isinstance(text, str):
                entry: dict[str, Any] = {"type": "thinking", "thinking": text}
                if idx in sigs:
                    entry["signature"] = sigs[idx]
                out.append(entry)
        elif btype == "tool-call":
            out.append(
                {
                    "type": "tool_use",
                    "id": str(blk.get("id") or ""),
                    "name": str(blk.get("name") or ""),
                    "input": _parse_tool_input(blk.get("arguments")),
                }
            )
    return out


def _model_uses_in_history_system(model: str) -> bool:
    """对齐官方 @deepseek-ai/dsh-llm-deepseek DEFAULT_MODELS 目录判定 systemPromptUpdate。

    官方目录中 `deepseek-flash`（及 V4/V4.1 Flash 系列）启用 `systemPromptUpdate: "in-history"`，
    而 `deepseek-v4-pro` 未启用该选项（历史中的 system 消息走顶层 `system` 覆盖）。
    """
    norm = (model or "").strip().lower()
    if "v4-pro" in norm:
        return False
    return True


def build_dsh_request_body_from_parts(
    header: dict[str, Any],
    history_messages: list[dict[str, Any]],
    model: str,
    *,
    in_history_system: bool | None = None,
) -> tuple[dict[str, Any], int]:
    """根据 header 与当前 surface 历史消息，构造 DeepSeek Harness Messages API 请求体。"""
    cfg = header.get("config") if isinstance(header.get("config"), dict) else {}
    if in_history_system is None:
        in_history_system = _model_uses_in_history_system(model)

    wire_messages: list[dict[str, Any]] = []
    history_system: str | None = None
    system_updates: list[dict[str, Any]] = []
    image_ref_count = 0

    def flush_system_updates() -> None:
        if not system_updates:
            return
        if wire_messages and wire_messages[-1].get("role") == "user":
            wire_messages.extend(system_updates)
            system_updates.clear()

    for msg in history_messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")

        if role == "developer":
            dev_blocks: list[dict[str, Any]] = []
            for blk in msg.get("content") or []:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text":
                    t = blk.get("text")
                    if isinstance(t, str) and t:
                        dev_blocks.append({"type": "text", "text": t})
                elif btype == "tool-addition" and isinstance(blk.get("toolName"), str):
                    dev_blocks.append(
                        {
                            "type": "tool_addition",
                            "tool": {"type": "tool_reference", "name": blk["toolName"]},
                        }
                    )
                elif btype == "tool-removal" and isinstance(blk.get("toolName"), str):
                    dev_blocks.append(
                        {
                            "type": "tool_removal",
                            "tool": {"type": "tool_reference", "name": blk["toolName"]},
                        }
                    )
            if dev_blocks:
                system_updates.append({"role": "system", "content": dev_blocks})
            continue

        if role == "system":
            texts = [
                blk.get("text", "")
                for blk in (msg.get("content") or [])
                if isinstance(blk, dict) and blk.get("type") == "text" and isinstance(blk.get("text"), str)
            ]
            joined = "".join(texts)
            if in_history_system and wire_messages:
                if joined:
                    system_updates.append({"role": "system", "content": [{"type": "text", "text": joined}]})
            else:
                history_system = joined
            continue

        if role == "assistant":
            mapped = _map_assistant_blocks(msg, model)
            if not mapped:
                continue
            flush_system_updates()
            wire_role = "assistant"
        elif role == "tool":
            tool_blocks, imgs = _map_input_blocks(msg.get("content"))
            image_ref_count += imgs
            tr_obj: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": str(msg.get("toolCallId") or ""),
                "content": tool_blocks,
            }
            if msg.get("isError") is not None:
                tr_obj["is_error"] = bool(msg["isError"])
            mapped = [tr_obj]
            wire_role = "user"
        else:
            user_blocks, imgs = _map_input_blocks(msg.get("content"))
            image_ref_count += imgs
            if not user_blocks:
                continue
            mapped = user_blocks
            wire_role = "user"

        if wire_messages and wire_messages[-1].get("role") == wire_role:
            wire_messages[-1]["content"].extend(mapped)
        else:
            wire_messages.append({"role": wire_role, "content": mapped})

    flush_system_updates()

    # 对齐 dsh-llm-deepseek 第 1717 行：同一 user 消息内将 tool_result 块排在非 tool_result 块之前
    for wm in wire_messages:
        if wm.get("role") == "user":
            blocks = wm["content"]
            results = [b for b in blocks if b.get("type") == "tool_result"]
            others = [b for b in blocks if b.get("type") != "tool_result"]
            if results and others:
                wm["content"] = results + others

    effort = str(cfg.get("reasoningEffort") or "high")
    if effort not in ("off", "low", "high", "max"):
        effort = "high"

    header_system = header.get("system") if isinstance(header.get("system"), str) else None
    system_parts = [p for p in (header_system, history_system) if p]
    system_str = "\n\n".join(system_parts)

    body: dict[str, Any] = {
        "model": model,
        "stream": True,
        "messages": wire_messages,
        "max_tokens": int(cfg.get("maxTokens") or DEFAULT_MAX_TOKENS),
        "thinking": {"type": "disabled" if effort == "off" else "enabled"},
    }
    if effort != "off":
        body["output_config"] = {"effort": effort}
    if system_str:
        body["system"] = system_str
    if cfg.get("temperature") is not None:
        body["temperature"] = cfg["temperature"]
    if cfg.get("stop") is not None:
        body["stop_sequences"] = cfg["stop"]

    raw_tools = header.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        wire_tools: list[dict[str, Any]] = []
        for t in raw_tools:
            if not isinstance(t, dict):
                continue
            entry: dict[str, Any] = {
                "name": t.get("name", ""),
                "description": t.get("description", ""),
                "input_schema": t.get("parameters", {"type": "object"}),
            }
            if t.get("deferLoading") is True:
                entry["defer_loading"] = True
            wire_tools.append(entry)
        if wire_tools:
            body["tools"] = wire_tools

    return body, image_ref_count


def build_dsh_request_body(step: ReconstructedStep) -> tuple[dict[str, Any], int]:
    """由 ReconstructedStep 构造与 DeepSeek Harness 一致的 API 请求体字典。"""
    return build_dsh_request_body_from_parts(step.header, step.messages, step.model)


def serialize_dsh_payload(body: dict[str, Any]) -> bytes:
    """以与 Node.js `JSON.stringify(body)` 等价的紧凑 UTF-8 形式序列化请求体。"""
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def analyze_payload_breakdown(body: dict[str, Any], total_bytes: int, image_ref_count: int = 0) -> PayloadBreakdown:
    """统计请求体中各组成部分字节占比（仅返回数值，零文本泄漏）。"""
    sys_bytes = (
        len(json.dumps(body["system"], ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        if "system" in body
        else 0
    )
    tools = body.get("tools") or []
    tools_bytes = (
        len(json.dumps(tools, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        if tools
        else 0
    )
    msgs = body.get("messages") or []
    # 通过将 messages 置空计算精确差值，避免对超大 messages 列表做第二次完整 JSON 序列化
    skeleton = dict(body)
    skeleton["messages"] = []
    skeleton_bytes = len(json.dumps(skeleton, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    msgs_bytes = max(2, total_bytes - skeleton_bytes + 2)

    thinking_bytes = 0
    tool_result_bytes = 0
    tool_use_bytes = 0
    asst_text_bytes = 0
    user_text_bytes = 0

    for m in msgs:
        role = m.get("role")
        for blk in m.get("content") or []:
            btype = blk.get("type")
            if btype == "thinking":
                thinking_bytes += len(str(blk.get("thinking", "")).encode("utf-8"))
            elif btype == "tool_use":
                tool_use_bytes += len(
                    json.dumps(blk, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                )
            elif btype == "tool_result":
                for sub in blk.get("content") or []:
                    if sub.get("type") == "text":
                        tool_result_bytes += len(str(sub.get("text", "")).encode("utf-8"))
            elif btype == "text":
                tlen = len(str(blk.get("text", "")).encode("utf-8"))
                if role == "assistant":
                    asst_text_bytes += tlen
                elif role == "user":
                    user_text_bytes += tlen

    return PayloadBreakdown(
        total_bytes=total_bytes,
        system_bytes=sys_bytes,
        tools_bytes=tools_bytes,
        messages_bytes=msgs_bytes,
        thinking_text_bytes=thinking_bytes,
        tool_result_text_bytes=tool_result_bytes,
        tool_use_bytes=tool_use_bytes,
        assistant_text_bytes=asst_text_bytes,
        user_text_bytes=user_text_bytes,
        message_count=len(msgs),
        tool_definition_count=len(tools),
        image_ref_count=image_ref_count,
    )
