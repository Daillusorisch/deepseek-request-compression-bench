/**
 * Node ↔ Python 字节级差分测试：
 * 将完全相同的多轮会话 fixture 同时喂给官方 `@deepseek-ai/dsh-llm-deepseek`
 * 与本仓库 Python `dsh_compress_bench.payload_builder`，断言两端产出的紧凑 UTF-8
 * HTTP 请求体逐字节一致（Buffer.equals）。
 *
 * 覆盖：
 * 1. `deepseek-flash`（启用 `systemPromptUpdate: "in-history"`）：包含 system 更新、
 *    developer `tool-addition`、中文 UTF-8 文本、reasoning + replayState signature、
 *    tool-call / tool_result 排序前置、以及带 deferLoading 的 tools 定义；
 * 2. `deepseek-v4-pro`（未启用 in-history，历史中后续 system 覆盖顶层 `system` 字段）。
 */

import test from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { Context } from "@deepseek-ai/cordis";
import LlmRuntime from "@deepseek-ai/dsh-llm";
import * as dshDeepSeekApiKey from "@deepseek-ai/dsh-llm-deepseek-api-key";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "../..");

async function captureOfficialWireBody(requestOptions) {
  const prevKey = process.env.DEEPSEEK_API_KEY;
  process.env.DEEPSEEK_API_KEY = "sk-bench-local-test-key";

  const ctx = new Context();
  const fLlm = ctx.plugin(LlmRuntime);
  const fDs = ctx.plugin(dshDeepSeekApiKey, { baseURL: "https://127.0.0.1:1/anthropic" });

  let capturedBody = null;
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : (input?.url ?? "");
    if (url.includes("/messages")) {
      capturedBody = Buffer.from(init.body, "utf8");
      const sse =
        'event: message_start\ndata: {"type":"message_start","message":{"id":"m1","type":"message","role":"assistant","content":[],"model":"deepseek-flash","stop_reason":null,"usage":{"input_tokens":1,"output_tokens":0}}}\n\n' +
        'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n' +
        'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n' +
        'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n' +
        'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}\n\n' +
        'event: message_stop\ndata: {"type":"message_stop"}\n\n';
      return new Response(sse, {
        status: 200,
        headers: { "content-type": "text/event-stream; charset=utf-8" },
      });
    }
    return origFetch(input, init);
  };

  try {
    await new Promise((r) => setTimeout(r, 30));
    for await (const chunk of ctx.llm.stream(requestOptions)) {
      if (chunk.type === "finish" && chunk.reason?.kind === "error") {
        throw new Error(`official dsh error: ${JSON.stringify(chunk.reason)}`);
      }
    }
  } finally {
    globalThis.fetch = origFetch;
    await fDs.dispose();
    await fLlm.dispose();
    if (prevKey === undefined) delete process.env.DEEPSEEK_API_KEY;
    else process.env.DEEPSEEK_API_KEY = prevKey;
  }

  assert.ok(capturedBody, "应拦截到官方 dsh-llm-deepseek 发出的请求体");
  return capturedBody;
}

function buildPythonWireBody(fixture) {
  const pyCode = [
    "import json, sys",
    "from dsh_compress_bench.payload_builder import build_dsh_request_body_from_parts, serialize_dsh_payload",
    "fx = json.loads(sys.stdin.read())",
    "body, _ = build_dsh_request_body_from_parts(fx['header'], fx['messages'], fx['model'])",
    "sys.stdout.buffer.write(serialize_dsh_payload(body))",
  ].join("\n");

  return execFileSync("uv", ["run", "python", "-c", pyCode], {
    cwd: REPO_ROOT,
    input: JSON.stringify(fixture),
    maxBuffer: 16 * 1024 * 1024,
  });
}

test("Node↔Python 字节级差分：deepseek-flash (in-history system + replay signature + tool_result 前置)", async () => {
  const tools = [
    {
      name: "bash",
      description: "执行命令",
      parameters: { type: "object", properties: { command: { type: "string" } }, required: ["command"] },
    },
    {
      name: "grep",
      description: "代码检索",
      parameters: { type: "object", properties: { query: { type: "string" } } },
      deferLoading: true,
    },
  ];
  const messages = [
    { role: "system", content: [{ type: "text", text: "You are DeepSeek Harness." }] },
    { role: "user", content: [{ type: "text", text: "请检查日志解析器并验证压缩收益。" }] },
    {
      role: "assistant",
      source: {
        kind: "model",
        provider: "deepseek-official",
        model: "deepseek-flash",
        replayState: {
          response: { kind: "deepseek-messages", version: 1, model: "deepseek-flash" },
          blocks: [{ type: "reasoning", signature: "sig_diff_test_001" }, { type: "tool-call" }],
        },
      },
      content: [
        { type: "reasoning", text: "先调用 bash 检查测试。" },
        { type: "tool-call", id: "call_diff_1", name: "bash", arguments: '{"command":"pytest -q"}' },
      ],
    },
    { role: "user", content: [{ type: "text", text: "附带一条补充说明" }] },
    { role: "tool", toolCallId: "call_diff_1", isError: false, content: [{ type: "text", text: "52 passed" }] },
    { role: "system", content: [{ type: "text", text: "Updated system notice." }] },
    { id: "dev_1", role: "developer", content: [{ type: "tool-addition", toolName: "grep" }] },
    {
      role: "assistant",
      source: { kind: "model", provider: "deepseek-official", model: "deepseek-flash" },
      content: [{ type: "text", text: "全部通过。" }],
    },
    { role: "user", content: [{ type: "text", text: "继续下一轮。" }] },
  ];

  const officialBuf = await captureOfficialWireBody({
    provider: "deepseek-official",
    model: "deepseek-flash",
    messages,
    tools,
    toolHistory: {
      tools,
      updates: [{ messageId: "dev_1", additions: [tools[1]] }],
    },
    maxTokens: 4096,
    reasoningEffort: "high",
    temperature: 0.2,
  });

  const pythonBuf = buildPythonWireBody({
    model: "deepseek-flash",
    header: {
      config: { maxTokens: 4096, reasoningEffort: "high", temperature: 0.2 },
      tools,
    },
    messages,
  });

  assert.equal(
    Buffer.compare(officialBuf, pythonBuf),
    0,
    `deepseek-flash 字节级差分不一致!\nOfficial: ${officialBuf.toString("utf8")}\nPython:   ${pythonBuf.toString("utf8")}`
  );
});

test("Node↔Python 字节级差分：deepseek-v4-pro (顶层 system 覆盖，不走 in-history)", async () => {
  const messages = [
    { role: "system", content: [{ type: "text", text: "Initial system prompt v1" }] },
    { role: "user", content: [{ type: "text", text: "第一轮问题" }] },
    { role: "system", content: [{ type: "text", text: "Overridden system prompt v2" }] },
    {
      role: "assistant",
      source: { kind: "model", model: "deepseek-v4-pro" },
      content: [{ type: "text", text: "第一轮回答" }],
    },
    { role: "user", content: [{ type: "text", text: "第二轮问题" }] },
  ];

  const officialBuf = await captureOfficialWireBody({
    provider: "deepseek-official",
    model: "deepseek-v4-pro",
    messages,
    maxTokens: 8192,
    reasoningEffort: "high",
  });

  const pythonBuf = buildPythonWireBody({
    model: "deepseek-v4-pro",
    header: {
      config: { maxTokens: 8192, reasoningEffort: "high" },
    },
    messages,
  });

  assert.equal(
    Buffer.compare(officialBuf, pythonBuf),
    0,
    `deepseek-v4-pro 字节级差分不一致!\nOfficial: ${officialBuf.toString("utf8")}\nPython:   ${pythonBuf.toString("utf8")}`
  );
});
