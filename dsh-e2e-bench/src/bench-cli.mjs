/**
 * 真实 DeepSeek Harness (`@deepseek-ai/dsh-llm-deepseek` + Cordis 压缩插件)
 * 端到端网络栈基准测试 CLI。
 *
 * 包含两大实测套件：
 * 1. `server_cpu_tls`（直连本地独立 HTTPS TLS 1.3 服务端进程，不限速）：
 *    对比 `none` vs `gzip` vs `zstd` 真实服务端 OS 总 CPU（user + system ms/req，完整覆盖
 *    内核 TCP recv + OpenSSL TLS 1.3 AES-GCM 解密 + 流式解压 + JSON.parse + SSE 响应），
 *    直接用 OS 实测验证“TLS + 内核 I/O CPU 抵消效应”。
 * 2. `network_shaping_e2e`（经 Layer-4 TCP 限速与 RTT 代理连接独立 HTTPS TLS 1.3 服务端）：
 *    在 5 / 10 / 20 / 50 / 100 Mbps + 真实 RTT 下实测 `ctx.llm.stream()` 从发包到收到首个
 *    解码 SSE chunk 的真实网络端到端时延，并叠加 DeepSeek DeepInfer 官方公布的推理 TTFT
 *    （P50 = 277 ms、P90 = 459 ms，以及 1,000 ms 保守长上下文对照）精确计算真实总 TTFT 降幅。
 */

import { spawn } from "node:child_process";
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { cpus, platform, arch } from "node:os";
import { dirname, join } from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

import { Context } from "@deepseek-ai/cordis";
import LlmRuntime from "@deepseek-ai/dsh-llm";
import * as dshDeepSeekApiKey from "@deepseek-ai/dsh-llm-deepseek-api-key";
import RequestCompressionService from "./plugin-request-compression.mjs";
import { createEphemeralLocalCert } from "./self-signed-cert.mjs";
import { startTcpShaperProxy } from "./tcp-shaper-proxy.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));

// DeepSeek 官方 DeepInfer 公布的 DeepSeek-V4.1-Flash 推理 TTFT（~98K 输入，~97.2% Cache 命中）
// 以及长上下文高负载保守参考值
export const INFERENCE_TTFT_ANCHORS_MS = {
  deepinfer_v41_flash_p50_ms: 277,
  deepinfer_v41_flash_p90_ms: 459,
  heavy_long_context_ref_ms: 1000,
};

export const DEFAULT_NETWORK_PROFILES = [
  { id: "mobile-5m", label: "移动弱网 5 Mbps / 60ms RTT", uplinkMbps: 5, downlinkMbps: 30, rttMs: 60 },
  { id: "home-10m", label: "家宽上行 10 Mbps / 30ms RTT", uplinkMbps: 10, downlinkMbps: 100, rttMs: 30 },
  { id: "broadband-20m", label: "宽带上行 20 Mbps / 25ms RTT", uplinkMbps: 20, downlinkMbps: 200, rttMs: 25 },
  { id: "office-50m", label: "办公光纤 50 Mbps / 15ms RTT", uplinkMbps: 50, downlinkMbps: 500, rttMs: 15 },
  { id: "enterprise-100m", label: "企业专线 100 Mbps / 10ms RTT", uplinkMbps: 100, downlinkMbps: 1000, rttMs: 10 },
];

export const DEFAULT_CPU_CODECS = [
  { encoding: "none", level: 0, name: "none" },
  { encoding: "gzip", level: 1, name: "gzip:1" },
  { encoding: "gzip", level: 3, name: "gzip:3" },
  { encoding: "gzip", level: 6, name: "gzip:6" },
  { encoding: "gzip", level: 9, name: "gzip:9" },
  { encoding: "zstd", level: 1, name: "zstd:1" },
  { encoding: "zstd", level: 2, name: "zstd:2" },
  { encoding: "zstd", level: 3, name: "zstd:3" },
  { encoding: "zstd", level: 4, name: "zstd:4" },
  { encoding: "zstd", level: 6, name: "zstd:6" },
  { encoding: "zstd", level: 9, name: "zstd:9" },
  { encoding: "zstd", level: 12, name: "zstd:12" },
];

export const DEFAULT_NET_CODECS = [
  { encoding: "none", level: 0, name: "none" },
  { encoding: "gzip", level: 6, name: "gzip:6" },
  { encoding: "zstd", level: 3, name: "zstd:3" },
  { encoding: "zstd", level: 6, name: "zstd:6" },
];

function median(values) {
  if (!values.length) return 0;
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 0 ? (s[mid - 1] + s[mid]) / 2 : s[mid];
}

function round(v, digits = 3) {
  const f = 10 ** digits;
  return Math.round(v * f) / f;
}

function spawnMockServer(cert) {
  return new Promise((resolve, reject) => {
    const child = spawn(
      process.execPath,
      ["--expose-gc", join(__dirname, "https-mock-server.mjs")],
      {
        env: {
          ...process.env,
          DSH_BENCH_KEY_PATH: cert.keyPath,
          DSH_BENCH_CERT_PATH: cert.certPath,
          DSH_BENCH_PORT: "0",
        },
        stdio: ["ignore", "pipe", "pipe"],
      }
    );
    let stderr = "";
    child.stderr.on("data", (d) => {
      stderr += d.toString();
    });
    child.stdout.once("data", (chunk) => {
      try {
        const info = JSON.parse(chunk.toString().trim().split("\n")[0]);
        resolve({ child, port: info.port, pid: info.pid });
      } catch (e) {
        reject(new Error(`Mock server startup error: ${e}\n${stderr}`));
      }
    });
    child.once("exit", (code) => {
      if (code !== 0 && code !== null) reject(new Error(`Mock server exited ${code}: ${stderr}`));
    });
  });
}

/**
 * 构造纯合成的 DeepSeek Harness 原生消息输入（供外部无本地日志时直接复现测试）。
 */
export function buildSyntheticDshInput(label, targetBytes) {
  const tools = [
    {
      name: "bash",
      description: "Execute a shell command inside the development workspace and capture stdout/stderr.",
      parameters: {
        type: "object",
        properties: {
          command: { type: "string", description: "Shell command to run." },
          timeoutMs: { type: "integer", description: "Timeout in milliseconds." },
        },
        required: ["command"],
      },
    },
    {
      name: "read_file",
      description: "Read a UTF-8 source code or log file from disk with optional line range.",
      parameters: {
        type: "object",
        properties: {
          path: { type: "string" },
          startLine: { type: "integer" },
          endLine: { type: "integer" },
        },
        required: ["path"],
      },
    },
  ];
  const messages = [
    {
      role: "system",
      content: [
        {
          type: "text",
          text: "You are an AI software engineering agent powered by DeepSeek Harness. Inspect files, run tests, and report verified metrics.",
        },
      ],
    },
    {
      role: "user",
      content: [{ type: "text", text: "请系统检查项目吞吐、序列化性能与并发瓶颈。" }],
    },
  ];

  let approx = 1500;
  let i = 0;
  while (approx < targetBytes) {
    const callId = `call_syn_${i}`;
    const reasoning = `步骤 ${i}: 检查模块 mod_${i % 97}.py 中的函数 pipeline_stage_${i}，比对输入大小 ${4096 + (i * 137) % 8192}B 与延迟 ${(i * 19) % 120}ms。`;
    const toolOut = Array.from(
      { length: 8 },
      (_, j) =>
        `src/module_${(i + j) % 53}/worker_${j}.py:${100 + i + j}: def handle_batch_${i}_${j}(payload, ctx): return dispatch(payload, limit=${(i + 1) * (j + 2)}) # status=ok elapsed=${((i * 7 + j * 13) % 95) + 1}ms`
    ).join("\n");
    messages.push({
      role: "assistant",
      source: { kind: "model", model: "deepseek-flash" },
      content: [
        { type: "reasoning", text: reasoning },
        { type: "tool-call", id: callId, name: "bash", arguments: JSON.stringify({ command: `pytest tests/test_mod_${i % 40}.py -k case_${i}` }) },
      ],
    });
    messages.push({
      role: "tool",
      toolCallId: callId,
      content: [{ type: "text", text: toolOut }],
    });
    approx += Buffer.byteLength(reasoning, "utf8") + Buffer.byteLength(toolOut, "utf8") + 280;
    i += 1;
  }
  return {
    label,
    target_tokens: Math.round(targetBytes / 3.5),
    model: "deepseek-flash",
    tools,
    messages,
  };
}

/**
 * 加载测试输入：指定 `--input-dir` 时读取真实去重 dsh 输入 JSON；否则构造合成样例。
 */
function loadInputs(inputDir, quick) {
  if (inputDir) {
    const files = readdirSync(inputDir)
      .filter((f) => f.endsWith(".json"))
      .sort();
    return files.map((f) => JSON.parse(readFileSync(join(inputDir, f), "utf8")));
  }
  if (quick) {
    return [
      buildSyntheticDshInput("100K", 350 * 1024),
      buildSyntheticDshInput("700K", 2340 * 1024),
    ];
  }
  return [
    buildSyntheticDshInput("100K", 350 * 1024),
    buildSyntheticDshInput("250K", 875 * 1024),
    buildSyntheticDshInput("700K", 2340 * 1024),
    buildSyntheticDshInput("1M", 3510 * 1024),
  ];
}

async function runSingleDshCall(ctx, inputPayload) {
  const tStart = performance.now();
  let firstChunkMs = null;
  let chunkCount = 0;

  for await (const chunk of ctx.llm.stream({
    provider: "deepseek-official",
    model: inputPayload.model || "deepseek-flash",
    messages: inputPayload.messages,
    tools: inputPayload.tools,
    maxTokens: 4096,
    reasoningEffort: "high",
  })) {
    chunkCount += 1;
    if (firstChunkMs === null && (chunk.type === "text-delta" || chunk.type === "reasoning-delta" || chunk.type === "block-start")) {
      firstChunkMs = performance.now() - tStart;
    }
    if (chunk.type === "finish" && chunk.reason?.kind === "error") {
      throw new Error(`dsh stream error: ${JSON.stringify(chunk.reason)}`);
    }
  }
  const totalMs = performance.now() - tStart;
  return {
    firstChunkMs: firstChunkMs ?? totalMs,
    totalMs,
    chunkCount,
  };
}

function buildTrueTtftTable(rawNetMs, compNetMs) {
  const out = {};
  for (const [k, inferMs] of Object.entries(INFERENCE_TTFT_ANCHORS_MS)) {
    const rawTotal = rawNetMs + inferMs;
    const compTotal = compNetMs + inferMs;
    const savedMs = rawTotal - compTotal;
    out[k] = {
      inference_ttft_ms: inferMs,
      uncompressed_total_ttft_ms: round(rawTotal, 2),
      compressed_total_ttft_ms: round(compTotal, 2),
      ttft_saved_ms: round(savedMs, 2),
      ttft_reduction_pct: rawTotal > 0 ? round((savedMs / rawTotal) * 100, 2) : 0,
      speedup_x: compTotal > 0 ? round(rawTotal / compTotal, 2) : 0,
    };
  }
  return out;
}

export async function runRealE2eBenchmark({
  inputDir = null,
  hostLabel = "local",
  quick = false,
  cpuCodecs = DEFAULT_CPU_CODECS,
  netCodecs = DEFAULT_NET_CODECS,
  networkProfiles = DEFAULT_NETWORK_PROFILES,
  outputPath = null,
} = {}) {
  const inputs = loadInputs(inputDir, quick);
  const cert = createEphemeralLocalCert();
  const srv = await spawnMockServer(cert);
  const proxy = await startTcpShaperProxy({ targetPort: srv.port });

  const prevReject = process.env.NODE_TLS_REJECT_UNAUTHORIZED;
  process.env.NODE_TLS_REJECT_UNAUTHORIZED = "0";
  process.env.DEEPSEEK_API_KEY = "sk-bench-e2e-dummy-key";

  const directUrl = `https://127.0.0.1:${srv.port}`;
  const proxiedUrl = `https://127.0.0.1:${proxy.port}`;

  // 启动两组真实 Cordis 上下文：一组直连 HTTPS 服务端测 OS CPU，一组经 Layer-4 TCP 限速代理测真实网络栈
  const ctxDirect = new Context();
  const fLlmD = ctxDirect.plugin(LlmRuntime);
  const fDsD = ctxDirect.plugin(dshDeepSeekApiKey, { baseURL: `${directUrl}/anthropic` });
  const fCompD = ctxDirect.plugin(RequestCompressionService, {
    encoding: "none",
    level: 0,
    minBytes: 128,
    targetOrigin: directUrl,
  });

  const ctxNet = new Context();
  const fLlmN = ctxNet.plugin(LlmRuntime);
  const fDsN = ctxNet.plugin(dshDeepSeekApiKey, { baseURL: `${proxiedUrl}/anthropic` });
  const fCompN = ctxNet.plugin(RequestCompressionService, {
    encoding: "none",
    level: 0,
    minBytes: 128,
    targetOrigin: proxiedUrl,
  });

  try {
    await new Promise((r) => setTimeout(r, 50));

    // =========================================================================
    // 套件 A：真实 HTTPS (TLS 1.3) 独立服务端进程 OS 总 CPU（user + sys ms/req）
    // =========================================================================
    const serverCpuBench = [];
    for (const payload of inputs) {
      // 先探测该载荷的真实 dsh 序列化字节数
      ctxDirect.requestCompression.clearRecords();
      ctxDirect.requestCompression.updateSettings({ encoding: "none", level: 0 });
      await runSingleDshCall(ctxDirect, payload);
      const probeRec = ctxDirect.requestCompression.getRecords()[0];
      const rawBytes = probeRec.rawBytes;

      // 增大批次并先做 2 次热身 + 清理 GC，显著压低 V8 内存波动噪声
      const batchRuns = quick
        ? 3
        : rawBytes >= 10 * 1024 * 1024
          ? 8
          : rawBytes >= 5 * 1024 * 1024
            ? 12
            : 20;

      const codecRows = [];
      let baselineServerCpuMs = null;

      for (const codec of cpuCodecs) {
        ctxDirect.requestCompression.clearRecords();
        ctxDirect.requestCompression.updateSettings({ encoding: codec.encoding, level: codec.level });

        // 2 次热身，确保 V8 JIT 与 TLS 通道完全稳定
        await runSingleDshCall(ctxDirect, payload);
        await runSingleDshCall(ctxDirect, payload);
        ctxDirect.requestCompression.clearRecords();

        await fetch(`${directUrl}/__reset`, { method: "POST" });

        const clientFirstChunkSamples = [];
        for (let r = 0; r < batchRuns; r++) {
          const res = await runSingleDshCall(ctxDirect, payload);
          clientFirstChunkSamples.push(res.firstChunkMs);
        }

        const metrics = await (await fetch(`${directUrl}/__metrics`)).json();
        const recs = ctxDirect.requestCompression.getRecords();
        const wireBytes = recs[0]?.wireBytes ?? rawBytes;
        const compMsMedian = median(recs.map((x) => x.compressMs));
        const dshTtftMedian = median(clientFirstChunkSamples);

        if (codec.name === "none") {
          baselineServerCpuMs = metrics.cpuMsPerRequest;
        }
        const deltaCpu =
          baselineServerCpuMs !== null ? round(metrics.cpuMsPerRequest - baselineServerCpuMs, 4) : 0;

        codecRows.push({
          codec: codec.name,
          encoding: codec.encoding,
          level: codec.level,
          batch_runs: batchRuns,
          raw_bytes: rawBytes,
          wire_bytes: wireBytes,
          compression_ratio: round(rawBytes / wireBytes, 3),
          bandwidth_saving_pct: round((1 - wireBytes / rawBytes) * 100, 2),
          client_compress_ms: round(compMsMedian, 3),
          client_dsh_loopback_ttft_ms: round(dshTtftMedian, 3),
          server_os_cpu_total_ms_per_req: metrics.cpuMsPerRequest,
          server_os_cpu_user_ms_per_req: metrics.cpuUserMsPerRequest,
          server_os_cpu_sys_ms_per_req: metrics.cpuSystemMsPerRequest,
          server_delta_cpu_vs_none_ms: deltaCpu,
          server_avg_decompress_ms: metrics.avgDecompressMs ?? 0,
          server_avg_utf8_ms: metrics.avgUtf8Ms ?? 0,
          server_avg_json_parse_ms: metrics.avgJsonParseMs,
          server_avg_recv_decomp_ms: metrics.avgRecvDecompMs,
          tls_protocol: metrics.lastRequest?.tlsProtocol ?? null,
          tls_cipher: metrics.lastRequest?.tlsCipher ?? null,
        });
      }

      serverCpuBench.push({
        scenario: payload.label,
        target_tokens: payload.target_tokens,
        raw_bytes: rawBytes,
        raw_mb: round(rawBytes / (1024 * 1024), 3),
        codecs: codecRows,
      });
    }

    // =========================================================================
    // 套件 B：真实 Layer-4 TCP 限速 + RTT 整形链路下的 dsh 全栈 E2E TTFT 实测
    // =========================================================================
    const networkE2eBench = [];
    const activeProfiles = quick ? networkProfiles.slice(0, 2) : networkProfiles;

    for (const payload of inputs) {
      const scenarioProfileRows = [];

      for (const prof of activeProfiles) {
        proxy.updateProfile(prof);

        // 先跑 1 次热身建立代理与 TLS 路径（不计入时间）
        ctxNet.requestCompression.updateSettings({ encoding: "zstd", level: 3 });
        await runSingleDshCall(ctxNet, payload);

        const codecEntries = {};
        for (const codec of netCodecs) {
          ctxNet.requestCompression.clearRecords();
          ctxNet.requestCompression.updateSettings({ encoding: codec.encoding, level: codec.level });

          // 按实际预期线上传输耗时动态选择重复次数（>5s 测 1 次，1.5-5s 测 2 次，<1.5s 测 3 次）
          const probeRawBytes =
            serverCpuBench.find((x) => x.scenario === payload.label)?.raw_bytes ?? 1_000_000;
          const estBytes = codec.name === "none" ? probeRawBytes : probeRawBytes * 0.27;
          const estWireSec = (estBytes * 8) / (prof.uplinkMbps * 1_000_000);
          const repeats = quick ? 1 : estWireSec >= 5 ? 1 : estWireSec >= 1.5 ? 2 : 3;

          const ttftSamples = [];
          const upCipherSamples = [];

          for (let r = 0; r < repeats; r++) {
            proxy.resetStats();
            const callRes = await runSingleDshCall(ctxNet, payload);
            const pStats = proxy.getStats();
            ttftSamples.push(callRes.firstChunkMs);
            upCipherSamples.push(pStats.totalUpCipherBytes);
          }

          const recs = ctxNet.requestCompression.getRecords();
          codecEntries[codec.name] = {
            repeats,
            raw_bytes: recs[0]?.rawBytes ?? probeRawBytes,
            http_wire_bytes: recs[0]?.wireBytes ?? probeRawBytes,
            tls_l4_cipher_bytes: Math.round(median(upCipherSamples)),
            client_compress_ms: round(median(recs.map((x) => x.compressMs)), 3),
            measured_dsh_net_ttft_ms: round(median(ttftSamples), 2),
          };
        }

        const rawNetMs = codecEntries["none"].measured_dsh_net_ttft_ms;
        for (const [cname, entry] of Object.entries(codecEntries)) {
          entry.net_saved_ms = round(rawNetMs - entry.measured_dsh_net_ttft_ms, 2);
          entry.net_saved_pct =
            rawNetMs > 0 ? round(((rawNetMs - entry.measured_dsh_net_ttft_ms) / rawNetMs) * 100, 2) : 0;
          entry.true_e2e_ttft = buildTrueTtftTable(rawNetMs, entry.measured_dsh_net_ttft_ms);
        }

        scenarioProfileRows.push({
          profile_id: prof.id,
          profile_label: prof.label,
          uplink_mbps: prof.uplinkMbps,
          downlink_mbps: prof.downlinkMbps,
          rtt_ms: prof.rttMs,
          codecs: codecEntries,
        });
      }

      networkE2eBench.push({
        scenario: payload.label,
        target_tokens: payload.target_tokens,
        profiles: scenarioProfileRows,
      });
    }

    const report = {
      schema_version: 1,
      anonymized: true,
      generated_at_utc: new Date().toISOString(),
      measured_on: hostLabel,
      input_mode: inputDir ? "real-deduplicated-dsh-corpus" : "synthetic",
      stack: {
        dsh_packages: {
          cordis: "~4.1.0",
          dsh_llm: "0.2.2-rc.5",
          dsh_llm_deepseek: "0.2.2-rc.5",
          dsh_llm_deepseek_api_key: "0.2.2-rc.5",
          custom_plugin: "dsh-request-compression (Cordis Service)",
        },
        transport: "Node.js native fetch (undici) + OpenSSL TLS 1.3 + Layer-4 TCP Shaper",
        node_version: process.version,
        os: platform(),
        arch: arch(),
        cpu_logical_cores: cpus().length,
      },
      inference_ttft_anchors_ms: INFERENCE_TTFT_ANCHORS_MS,
      server_cpu_tls_bench: serverCpuBench,
      network_shaping_e2e_bench: networkE2eBench,
    };

    if (outputPath) {
      mkdirSync(dirname(outputPath), { recursive: true });
      writeFileSync(outputPath, JSON.stringify(report, null, 2) + "\n", "utf8");
    }
    return report;
  } finally {
    await fCompD.dispose();
    await fDsD.dispose();
    await fLlmD.dispose();
    await fCompN.dispose();
    await fDsN.dispose();
    await fLlmN.dispose();
    await proxy.close();
    try {
      await fetch(`${directUrl}/__shutdown`, { method: "POST" });
    } catch {
      srv.child.kill("SIGKILL");
    }
    cert.cleanup();
    if (prevReject === undefined) delete process.env.NODE_TLS_REJECT_UNAUTHORIZED;
    else process.env.NODE_TLS_REJECT_UNAUTHORIZED = prevReject;
  }
}

// CLI 入口
if (process.argv[1] && process.argv[1].endsWith("bench-cli.mjs")) {
  const args = process.argv.slice(2);
  let inputDir = null;
  let hostLabel = "local";
  let outputPath = null;
  let quick = false;

  for (let i = 0; i < args.length; i++) {
    if (args[i] === "--input-dir") inputDir = args[++i];
    else if (args[i] === "--host-label") hostLabel = args[++i];
    else if (args[i] === "--output" || args[i] === "-o") outputPath = args[++i];
    else if (args[i] === "--quick") quick = true;
    else if (args[i] === "--help" || args[i] === "-h") {
      console.log(
        "Usage: node src/bench-cli.mjs [--input-dir <dir>] [--host-label <label>] [--output <file.json>] [--quick]"
      );
      process.exit(0);
    }
  }

  const report = await runRealE2eBenchmark({ inputDir, hostLabel, outputPath, quick });
  if (!outputPath) {
    console.log(JSON.stringify(report, null, 2));
  } else {
    console.error(`Wrote real dsh E2E benchmark to ${outputPath}`);
  }
}
