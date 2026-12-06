"""DeepSeek Harness Messages API 请求体构造与序列化单元测试。"""

from __future__ import annotations

import json

from dsh_compress_bench.parser import ReconstructedStep, StepUsage
from dsh_compress_bench.payload_builder import (
    analyze_payload_breakdown,
    build_dsh_request_body,
    serialize_dsh_payload,
)


def test_build_dsh_messages_wire_format_exact() -> None:
    step = ReconstructedStep(
        session_index=0,
        schema_version=4,
        delegation_depth=0,
        is_subagent=False,
        turn=1,
        step=2,
        seq=10,
        provider="deepseek-official",
        model="deepseek-flash",
        model_family="deepseek-flash",
        header={
            "config": {
                "provider": "deepseek-official",
                "model": "deepseek-flash",
                "reasoningEffort": "high",
                "maxTokens": 64000,
            },
            "tools": [
                {
                    "name": "bash",
                    "description": "Execute shell",
                    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
                    "deferLoading": True,
                }
            ],
        },
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "You are a coding agent."}]},
            {"role": "user", "content": [{"type": "text", "text": "检查目录"}]},
            {
                "role": "assistant",
                "source": {
                    "kind": "model",
                    "model": "deepseek-flash",
                    "replayState": {
                        "response": {"kind": "deepseek-messages", "version": 1, "model": "deepseek-flash"},
                        "blocks": [
                            {"type": "reasoning", "signature": "sig_abc"},
                            {"type": "tool-call"},
                        ],
                    },
                },
                "content": [
                    {"type": "reasoning", "text": "先列目录"},
                    {"type": "tool-call", "id": "call_1", "name": "bash", "arguments": "{\"cmd\":\"ls\"}"},
                ],
            },
            # 紧邻 user 消息与 tool 结果：应合并到同一 wire user 消息，且 tool_result 前置
            {"role": "user", "content": [{"type": "text", "text": "补充说明"}]},
            {
                "role": "tool",
                "toolCallId": "call_1",
                "isError": False,
                "content": [{"type": "text", "text": "README.md\nsrc/"}],
            },
            {
                "role": "developer",
                "content": [{"type": "tool-removal", "toolName": "web_fetch"}],
            },
        ],
        usage=StepUsage(input_tokens=100, cache_read_tokens=500, output_tokens=50, total_tokens=650),
    )

    body, img_count = build_dsh_request_body(step)
    assert img_count == 0
    assert body["model"] == "deepseek-flash"
    assert body["stream"] is True
    assert body["max_tokens"] == 64000
    assert body["thinking"] == {"type": "enabled"}
    assert body["output_config"] == {"effort": "high"}
    assert body["system"] == "You are a coding agent."
    assert body["tools"][0]["input_schema"]["type"] == "object"
    assert body["tools"][0]["defer_loading"] is True

    # messages: user -> assistant -> merged user (tool_result first, then text) -> flushed developer system update
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user", "system"]
    asst_blocks = body["messages"][1]["content"]
    assert asst_blocks[0] == {"type": "thinking", "thinking": "先列目录", "signature": "sig_abc"}
    assert asst_blocks[1] == {"type": "tool_use", "id": "call_1", "name": "bash", "input": {"cmd": "ls"}}

    merged_user = body["messages"][2]["content"]
    assert merged_user[0]["type"] == "tool_result"
    assert merged_user[0]["tool_use_id"] == "call_1"
    assert merged_user[0]["is_error"] is False
    assert merged_user[1] == {"type": "text", "text": "补充说明"}

    dev_sys = body["messages"][3]["content"]
    assert dev_sys == [{"type": "tool_removal", "tool": {"type": "tool_reference", "name": "web_fetch"}}]

    raw = serialize_dsh_payload(body)
    # 确认紧凑 UTF-8，无 \uXXXX 转义，无多余空格
    assert "检查目录".encode("utf-8") in raw
    assert b": " not in raw
    assert json.loads(raw.decode("utf-8")) == body

    bd = analyze_payload_breakdown(body, len(raw), img_count)
    assert bd.total_bytes == len(raw)
    assert bd.system_bytes > 0
    assert bd.tools_bytes > 0
    assert bd.thinking_text_bytes == len("先列目录".encode("utf-8"))
    assert bd.tool_result_text_bytes == len("README.md\nsrc/".encode("utf-8"))
    assert bd.tool_definition_count == 1
