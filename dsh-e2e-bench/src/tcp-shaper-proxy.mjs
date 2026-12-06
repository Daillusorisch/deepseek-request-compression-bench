/**
 * Layer-4 真实 TCP 密文限速与 RTT 传播延迟代理（不终结 TLS！）。
 *
 * 工作机制：
 * - 监听本地 TCP 端口，将来自客户端（Node.js Undici + TLS 1.3）的原始加密 TCP 字节流
 *   原样转发至上游 HTTPS (TLS 1.3) 服务端；
 * - 上行方向按严格令牌桶速率（`uplinkMbps`）切分为 16KB 块逐块放行，并叠加单向传播延迟
 *   （`rttMs / 2`），当待发队列超过高水位时对客户端 socket 调用 `pause()`，将真实的
 *   TCP 流控背压传导至内核 TCP 窗口与客户端 `fetch`；
 * - 下行方向同样施加单向传播延迟（`rttMs / 2`），使 TLS 握手与 HTTP 请求-响应完整经历真实 RTT；
 * - 精确统计 Layer-4 真实传输的加密密文字节数（含 TLS 记录头、MAC 与 HTTP 头）。
 */

import net from "node:net";
import { performance } from "node:perf_hooks";

const CHUNK_SIZE = 16 * 1024;
const HIGH_WATER_BYTES = 64 * 1024;

function createPacedPipe(src, dst, getRateMbps, getOneWayMs, onBytes) {
  let queue = [];
  let queuedBytes = 0;
  let nextReleaseAt = 0;
  let timer = null;
  let ended = false;
  let paused = false;

  function scheduleDrain() {
    if (timer !== null) return;
    if (queue.length === 0) {
      if (ended && !dst.destroyed) {
        dst.end();
      }
      return;
    }

    const now = performance.now();
    const head = queue[0];
    const waitMs = Math.max(0, head.releaseAt - now);

    if (waitMs <= 0.5) {
      while (queue.length > 0 && queue[0].releaseAt <= performance.now() + 0.5) {
        const item = queue.shift();
        queuedBytes -= item.buf.byteLength;
        if (!dst.destroyed) {
          dst.write(item.buf);
        }
      }
      if (paused && queuedBytes < HIGH_WATER_BYTES / 2 && !src.destroyed) {
        paused = false;
        src.resume();
      }
      if (queue.length > 0) {
        scheduleDrain();
      } else if (ended && !dst.destroyed) {
        dst.end();
      }
      return;
    }

    timer = setTimeout(() => {
      timer = null;
      scheduleDrain();
    }, Math.ceil(waitMs));
  }

  src.on("data", (buf) => {
    onBytes(buf.byteLength);
    const rateMbps = getRateMbps();
    const oneWayMs = getOneWayMs();

    if (!rateMbps && !oneWayMs) {
      if (!dst.destroyed) dst.write(buf);
      return;
    }

    const now = performance.now();
    for (let offset = 0; offset < buf.byteLength; offset += CHUNK_SIZE) {
      const slice = buf.subarray(offset, Math.min(offset + CHUNK_SIZE, buf.byteLength));
      const serMs = rateMbps > 0 ? (slice.byteLength * 8) / (rateMbps * 1000) : 0;
      const base = Math.max(now, nextReleaseAt);
      nextReleaseAt = base + serMs;
      const releaseAt = nextReleaseAt + oneWayMs;
      queue.push({ buf: slice, releaseAt });
      queuedBytes += slice.byteLength;
    }

    if (!paused && queuedBytes >= HIGH_WATER_BYTES && !src.destroyed) {
      paused = true;
      src.pause();
    }
    scheduleDrain();
  });

  src.on("end", () => {
    ended = true;
    scheduleDrain();
  });

  src.on("error", () => {
    if (timer !== null) clearTimeout(timer);
    if (!dst.destroyed) dst.destroy();
  });

  dst.on("error", () => {
    if (timer !== null) clearTimeout(timer);
    if (!src.destroyed) src.destroy();
  });
}

export function startTcpShaperProxy({
  targetHost = "127.0.0.1",
  targetPort,
  listenHost = "127.0.0.1",
  listenPort = 0,
  uplinkMbps = 0,
  downlinkMbps = 0,
  rttMs = 0,
}) {
  let profile = { uplinkMbps, downlinkMbps, rttMs };
  let totalUpCipherBytes = 0;
  let totalDownCipherBytes = 0;
  let connections = 0;
  const activeSockets = new Set();

  const server = net.createServer((clientSock) => {
    connections += 1;
    clientSock.setNoDelay(true);
    const upstreamSock = net.connect({ host: targetHost, port: targetPort });
    upstreamSock.setNoDelay(true);

    activeSockets.add(clientSock);
    activeSockets.add(upstreamSock);
    clientSock.on("close", () => activeSockets.delete(clientSock));
    upstreamSock.on("close", () => activeSockets.delete(upstreamSock));

    createPacedPipe(
      clientSock,
      upstreamSock,
      () => profile.uplinkMbps,
      () => profile.rttMs / 2,
      (n) => {
        totalUpCipherBytes += n;
      }
    );

    createPacedPipe(
      upstreamSock,
      clientSock,
      () => profile.downlinkMbps,
      () => profile.rttMs / 2,
      (n) => {
        totalDownCipherBytes += n;
      }
    );
  });

  return new Promise((resolve, reject) => {
    server.on("error", reject);
    server.listen(listenPort, listenHost, () => {
      const addr = server.address();
      resolve({
        port: addr.port,
        updateProfile(next) {
          profile = {
            uplinkMbps: next.uplinkMbps ?? profile.uplinkMbps,
            downlinkMbps: next.downlinkMbps ?? profile.downlinkMbps,
            rttMs: next.rttMs ?? profile.rttMs,
          };
        },
        resetStats() {
          totalUpCipherBytes = 0;
          totalDownCipherBytes = 0;
          connections = 0;
        },
        getStats() {
          return {
            connections,
            totalUpCipherBytes,
            totalDownCipherBytes,
            profile: { ...profile },
          };
        },
        close() {
          for (const s of activeSockets) s.destroy();
          return new Promise((res) => server.close(() => res()));
        },
      });
    });
  });
}
