/**
 * 独立 OS 进程的真实 HTTPS (TLS 1.3) DeepSeek Messages API 服务端。
 *
 * 完整执行真实服务端接入层管线：
 *   Linux/OS 内核 TCP recv -> OpenSSL TLS 1.3 AES-GCM 解密
 *   -> 流式 Content-Encoding (gzip / zstd / identity) 解压
 *   -> UTF-8 解码与 JSON.parse() 反序列化
 *   -> 输出标准 DeepSeek Messages API SSE 响应流（兼容 @deepseek-ai/dsh-llm-deepseek translate()）
 *
 * 并提供 `/__metrics` 与 `/__reset` 管理接口，返回进程级 OS `process.cpuUsage()`（user + system 微秒）
 * 与每次请求的内部耗时拆分，直接实测服务端真实总 CPU 开销与 TLS 抵消效应。
 */

import https from "node:https";
import { readFileSync } from "node:fs";
import { performance } from "node:perf_hooks";
import { gunzipSync, zstdDecompressSync } from "node:zlib";

function readAndDecompressBody(req) {
  return new Promise((resolve, reject) => {
    const encoding = (req.headers["content-encoding"] || "identity").toLowerCase().trim();
    const wireChunks = [];
    let wireBytes = 0;
    const tFirstRead = performance.now();

    req.on("data", (chunk) => {
      wireBytes += chunk.byteLength;
      wireChunks.push(chunk);
    });
    req.on("error", reject);
    req.on("end", () => {
      try {
        const tWireDone = performance.now();
        const wireBuf = wireChunks.length === 1 ? wireChunks[0] : Buffer.concat(wireChunks, wireBytes);
        const tDecomp0 = performance.now();
        let rawBuf;
        if (encoding === "gzip") {
          rawBuf = gunzipSync(wireBuf);
        } else if (encoding === "zstd") {
          if (typeof zstdDecompressSync !== "function") {
            throw new Error("当前 Node.js 版本不支持 zstdDecompressSync");
          }
          rawBuf = zstdDecompressSync(wireBuf);
        } else if (encoding === "identity" || encoding === "") {
          rawBuf = wireBuf;
        } else {
          throw new Error(`不支持的 Content-Encoding: ${encoding}`);
        }
        const tDecomp1 = performance.now();
        resolve({
          encoding: encoding || "identity",
          wireBytes,
          rawBuf,
          recvWireMs: tWireDone - tFirstRead,
          decompressMs: tDecomp1 - tDecomp0,
          recvAndDecompressMs: tDecomp1 - tFirstRead,
        });
      } catch (err) {
        reject(err);
      }
    });
  });
}

function buildSseResponsePayload(modelName, inputTokensHint) {
  const msgStart = JSON.stringify({
    type: "message_start",
    message: {
      id: "msg_e2e_bench",
      type: "message",
      role: "assistant",
      content: [],
      model: modelName || "deepseek-flash",
      stop_reason: null,
      usage: {
        input_tokens: inputTokensHint,
        output_tokens: 0,
        cache_read_input_tokens: 0,
      },
    },
  });
  const blkStart = JSON.stringify({
    type: "content_block_start",
    index: 0,
    content_block: { type: "text", text: "" },
  });
  const blkDelta = JSON.stringify({
    type: "content_block_delta",
    index: 0,
    delta: { type: "text_delta", text: "ok" },
  });
  const blkStop = JSON.stringify({
    type: "content_block_stop",
    index: 0,
  });
  const msgDelta = JSON.stringify({
    type: "message_delta",
    delta: { stop_reason: "end_turn" },
    usage: { output_tokens: 1 },
  });
  const msgStop = JSON.stringify({ type: "message_stop" });

  return (
    `event: message_start\ndata: ${msgStart}\n\n` +
    `event: content_block_start\ndata: ${blkStart}\n\n` +
    `event: content_block_delta\ndata: ${blkDelta}\n\n` +
    `event: content_block_stop\ndata: ${blkStop}\n\n` +
    `event: message_delta\ndata: ${msgDelta}\n\n` +
    `event: message_stop\ndata: ${msgStop}\n\n`
  );
}

export function startHttpsMockServer({ keyPem, certPem, host = "127.0.0.1", port = 0 }) {
  let baselineCpu = process.cpuUsage();
  let baselineWallMs = performance.now();
  let requestCount = 0;
  let totalWireBytes = 0;
  let totalRawBytes = 0;
  let totalJsonParseMs = 0;
  let totalUtf8Ms = 0;
  let totalDecompressMs = 0;
  let totalRecvDecompMs = 0;
  let lastRequest = null;

  const server = https.createServer(
    {
      key: keyPem,
      cert: certPem,
      minVersion: "TLSv1.3",
      maxVersion: "TLSv1.3",
    },
    async (req, res) => {
      try {
        if (req.method === "POST" && req.url === "/__shutdown") {
          res.writeHead(200, { "content-type": "application/json" });
          res.end(JSON.stringify({ ok: true }));
          setImmediate(() => {
            server.close(() => process.exit(0));
            server.closeAllConnections?.();
          });
          return;
        }

        if (req.method === "POST" && req.url === "/__reset") {
          // 若以 --expose-gc 启动，先清理历史堆内存再记基线，消除跨批次 V8 GC 漂移
          if (typeof globalThis.gc === "function") {
            globalThis.gc();
          }
          baselineCpu = process.cpuUsage();
          baselineWallMs = performance.now();
          requestCount = 0;
          totalWireBytes = 0;
          totalRawBytes = 0;
          totalJsonParseMs = 0;
          totalUtf8Ms = 0;
          totalDecompressMs = 0;
          totalRecvDecompMs = 0;
          lastRequest = null;
          res.writeHead(200, { "content-type": "application/json" });
          res.end(JSON.stringify({ ok: true }));
          return;
        }

        if (req.method === "GET" && req.url === "/__metrics") {
          const cpuDelta = process.cpuUsage(baselineCpu);
          const wallMs = performance.now() - baselineWallMs;
          const userMs = cpuDelta.user / 1000;
          const systemMs = cpuDelta.system / 1000;
          const totalCpuMs = userMs + systemMs;
          res.writeHead(200, { "content-type": "application/json" });
          res.end(
            JSON.stringify({
              requestCount,
              totalWireBytes,
              totalRawBytes,
              wallMs: Number(wallMs.toFixed(3)),
              cpuUserMs: Number(userMs.toFixed(3)),
              cpuSystemMs: Number(systemMs.toFixed(3)),
              cpuTotalMs: Number(totalCpuMs.toFixed(3)),
              cpuMsPerRequest: requestCount > 0 ? Number((totalCpuMs / requestCount).toFixed(4)) : 0,
              cpuUserMsPerRequest: requestCount > 0 ? Number((userMs / requestCount).toFixed(4)) : 0,
              cpuSystemMsPerRequest: requestCount > 0 ? Number((systemMs / requestCount).toFixed(4)) : 0,
              avgJsonParseMs: requestCount > 0 ? Number((totalJsonParseMs / requestCount).toFixed(4)) : 0,
              avgUtf8Ms: requestCount > 0 ? Number((totalUtf8Ms / requestCount).toFixed(4)) : 0,
              avgDecompressMs: requestCount > 0 ? Number((totalDecompressMs / requestCount).toFixed(4)) : 0,
              avgRecvDecompMs: requestCount > 0 ? Number((totalRecvDecompMs / requestCount).toFixed(4)) : 0,
              lastRequest,
            })
          );
          return;
        }

        if (req.method === "POST" && req.url && req.url.endsWith("/messages")) {
          const { encoding, wireBytes, rawBuf, recvWireMs, decompressMs, recvAndDecompressMs } =
            await readAndDecompressBody(req);
          const tUtf0 = performance.now();
          const rawStr = rawBuf.toString("utf8");
          const tParse0 = performance.now();
          const parsed = JSON.parse(rawStr);
          const tParse1 = performance.now();
          const utf8Ms = tParse0 - tUtf0;
          const jsonParseMs = tParse1 - tParse0;

          const tlsCipher = req.socket?.getCipher?.() ?? null;
          const tlsProtocol = req.socket?.getProtocol?.() ?? null;

          requestCount += 1;
          totalWireBytes += wireBytes;
          totalRawBytes += rawBuf.byteLength;
          totalUtf8Ms += utf8Ms;
          totalJsonParseMs += jsonParseMs;
          totalDecompressMs += decompressMs;
          totalRecvDecompMs += recvAndDecompressMs;
          lastRequest = {
            encoding,
            wireBytes,
            rawBytes: rawBuf.byteLength,
            messageCount: Array.isArray(parsed.messages) ? parsed.messages.length : 0,
            model: parsed.model ?? "",
            recvWireMs: Number(recvWireMs.toFixed(4)),
            decompressMs: Number(decompressMs.toFixed(4)),
            utf8Ms: Number(utf8Ms.toFixed(4)),
            recvAndDecompressMs: Number(recvAndDecompressMs.toFixed(4)),
            jsonParseMs: Number(jsonParseMs.toFixed(4)),
            tlsProtocol,
            tlsCipher: tlsCipher?.name ?? null,
          };

          const sseBody = buildSseResponsePayload(parsed.model, Math.round(rawBuf.byteLength / 3.5));
          res.writeHead(200, {
            "content-type": "text/event-stream; charset=utf-8",
            "cache-control": "no-cache",
            "x-deepseek-request-id": `req_bench_${requestCount}`,
          });
          res.end(sseBody);
          return;
        }

        res.writeHead(404, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: { type: "not_found", message: "unknown route" } }));
      } catch (err) {
        res.writeHead(400, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            error: {
              type: "invalid_request_error",
              message: err instanceof Error ? err.message : String(err),
            },
          })
        );
      }
    }
  );

  return new Promise((resolve, reject) => {
    server.on("error", reject);
    server.listen(port, host, () => {
      const addr = server.address();
      resolve({
        server,
        host,
        port: addr.port,
        close: () => new Promise((res) => server.close(() => res())),
      });
    });
  });
}

// 作为独立 OS 子进程启动入口（用于隔离服务端 OS CPU 测量）
if (process.argv[1] && process.argv[1].endsWith("https-mock-server.mjs")) {
  const keyPath = process.env.DSH_BENCH_KEY_PATH;
  const certPath = process.env.DSH_BENCH_CERT_PATH;
  const port = Number(process.env.DSH_BENCH_PORT || "0");
  if (!keyPath || !certPath) {
    console.error("缺少 DSH_BENCH_KEY_PATH / DSH_BENCH_CERT_PATH");
    process.exit(1);
  }
  const keyPem = readFileSync(keyPath, "utf8");
  const certPem = readFileSync(certPath, "utf8");
  const handle = await startHttpsMockServer({ keyPem, certPem, port });
  // 通过 stdout 通知父进程监听端口
  process.stdout.write(JSON.stringify({ ready: true, port: handle.port, pid: process.pid }) + "\n");
  process.on("SIGTERM", async () => {
    await handle.close();
    process.exit(0);
  });
}
