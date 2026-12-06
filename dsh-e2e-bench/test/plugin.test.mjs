/**
 * 端到端单元测试：验证官方 @deepseek-ai/cordis + @deepseek-ai/dsh-llm +
 * @deepseek-ai/dsh-llm-deepseek-api-key + 我们的 dsh-request-compression 插件
 * 通过真实 HTTPS (TLS 1.3) 服务器完成 none / gzip / zstd 全链路收发与 SSE 解码。
 */

import test from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import { Context } from "@deepseek-ai/cordis";
import LlmRuntime from "@deepseek-ai/dsh-llm";
import * as dshDeepSeekApiKey from "@deepseek-ai/dsh-llm-deepseek-api-key";
import RequestCompressionService from "../src/plugin-request-compression.mjs";
import { createEphemeralLocalCert } from "../src/self-signed-cert.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));

function spawnMockServer(cert) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [join(__dirname, "../src/https-mock-server.mjs")], {
      env: {
        ...process.env,
        DSH_BENCH_KEY_PATH: cert.keyPath,
        DSH_BENCH_CERT_PATH: cert.certPath,
        DSH_BENCH_PORT: "0",
      },
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stderr = "";
    child.stderr.on("data", (d) => {
      stderr += d.toString();
    });
    child.stdout.once("data", (chunk) => {
      try {
        const info = JSON.parse(chunk.toString().trim().split("\n")[0]);
        resolve({ child, port: info.port, pid: info.pid });
      } catch (e) {
        reject(new Error(`Server start parse failed: ${e}\n${stderr}`));
      }
    });
    child.once("exit", (code) => {
      if (code !== 0 && code !== null) reject(new Error(`Server exited ${code}: ${stderr}`));
    });
  });
}

test("官方 dsh-llm-deepseek + Cordis 压缩插件在真实 TLS 1.3 服务端跑通 none/gzip/zstd", async () => {
  const cert = createEphemeralLocalCert();
  const srv = await spawnMockServer(cert);
  const prevReject = process.env.NODE_TLS_REJECT_UNAUTHORIZED;
  process.env.NODE_TLS_REJECT_UNAUTHORIZED = "0";
  process.env.DEEPSEEK_API_KEY = "sk-bench-local-test-key";

  const ctx = new Context();
  const fLlm = ctx.plugin(LlmRuntime);
  const fDs = ctx.plugin(dshDeepSeekApiKey, {
    baseURL: `https://127.0.0.1:${srv.port}/anthropic`,
  });
  const fComp = ctx.plugin(RequestCompressionService, {
    encoding: "none",
    level: 3,
    minBytes: 128,
  });

  try {
    // 等待 Cordis 异步依赖注入完成
    await new Promise((r) => setTimeout(r, 30));
    assert.ok(ctx.llm, "LlmRuntime 服务应就绪");
    assert.ok(ctx.requestCompression, "RequestCompressionService 插件服务应就绪");

    const sampleMessages = [
      { role: "system", content: [{ type: "text", text: "You are a benchmark test agent." }] },
      {
        role: "user",
        content: [
          {
            type: "text",
            text: "检查当前模块性能并分析 JSON 压缩收益。".repeat(80),
          },
        ],
      },
    ];
    const sampleTools = [
      {
        name: "bash",
        description: "Execute a shell command in workspace.",
        parameters: { type: "object", properties: { cmd: { type: "string" } } },
      },
    ];

    for (const [encoding, level] of [
      ["none", 0],
      ["gzip", 6],
      ["zstd", 3],
    ]) {
      ctx.requestCompression.clearRecords();
      ctx.requestCompression.updateSettings({ encoding, level });

      const chunks = [];
      for await (const chunk of ctx.llm.stream({
        provider: "deepseek-official",
        model: "deepseek-flash",
        messages: sampleMessages,
        tools: sampleTools,
        maxTokens: 1024,
        reasoningEffort: "high",
      })) {
        chunks.push(chunk);
      }

      // 确认真实 @deepseek-ai/dsh-llm-deepseek 正确解析服务端 SSE 并产出文本块与 finish
      const textChunks = chunks.filter((c) => c.type === "text-delta");
      assert.equal(textChunks.length, 1);
      assert.equal(textChunks[0].text, "ok");

      const finish = chunks.find((c) => c.type === "finish");
      assert.equal(finish?.reason?.kind, "stop");

      const recs = ctx.requestCompression.getRecords();
      assert.equal(recs.length, 1);
      assert.equal(recs[0].encoding, encoding);
      assert.ok(recs[0].rawBytes > 2000);
      if (encoding !== "none") {
        assert.ok(recs[0].wireBytes < recs[0].rawBytes * 0.25);
      } else {
        assert.equal(recs[0].wireBytes, recs[0].rawBytes);
      }
    }

    // 校验独立服务端进程返回真实 TLS 1.3 与 OS CPU 统计
    const metricsRes = await fetch(`https://127.0.0.1:${srv.port}/__metrics`);
    const metrics = await metricsRes.json();
    assert.equal(metrics.requestCount, 3);
    assert.equal(metrics.lastRequest.encoding, "zstd");
    assert.equal(metrics.lastRequest.tlsProtocol, "TLSv1.3");
    assert.ok(metrics.cpuTotalMs >= 0);
  } finally {
    await fComp.dispose();
    await fDs.dispose();
    await fLlm.dispose();
    try {
      await fetch(`https://127.0.0.1:${srv.port}/__shutdown`, { method: "POST" });
    } catch {
      srv.child.kill("SIGKILL");
    }
    cert.cleanup();
    if (prevReject === undefined) delete process.env.NODE_TLS_REJECT_UNAUTHORIZED;
    else process.env.NODE_TLS_REJECT_UNAUTHORIZED = prevReject;
  }
});
