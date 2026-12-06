/**
 * DeepSeek Harness 官方 Cordis Service 插件：为发往 DeepSeek Messages API 的 HTTP 请求体
 * 自动启用 `Content-Encoding: gzip` 或 `Content-Encoding: zstd` 压缩。
 *
 * 设计要点：
 * - 继承 `@deepseek-ai/cordis` 的 `Service`，声明 `@deepseek-ai/schemastery` `Config`；
 * - 零侵入：不修改 `@deepseek-ai/dsh-llm-deepseek` 任何源码，通过 `ctx.effect()` 生命周期
 *   安全拦截发往 `/messages` 的 POST JSON 请求，使用 Node.js 原生 `node:zlib` 完成压缩；
 * - 插件卸载（fiber dispose）时自动恢复原始 `globalThis.fetch`。
 */

import { promisify } from "node:util";
import {
  constants as zlibConstants,
  gzip,
  gzipSync,
  zstdCompress,
  zstdCompressSync,
} from "node:zlib";
import { performance } from "node:perf_hooks";
import { Service } from "@deepseek-ai/cordis";
import z from "@deepseek-ai/schemastery";

const gzipAsync = promisify(gzip);
const zstdCompressAsync = typeof zstdCompress === "function" ? promisify(zstdCompress) : null;

export const name = "dsh-request-compression";

export const Config = z.object({
  encoding: z.union(["none", "gzip", "zstd"]).default("zstd"),
  level: z.number().step(1).default(3),
  minBytes: z.number().step(1).min(0).default(1024),
  urlPattern: z.string().default("/messages"),
  targetOrigin: z.string().default(""),
});

/**
 * 使用 Node.js 原生 node:zlib 对请求体字节进行压缩。
 * @param {Buffer} rawBuf
 * @param {"none"|"gzip"|"zstd"} encoding
 * @param {number} level
 * @returns {Buffer}
 */
export function compressPayloadBuffer(rawBuf, encoding, level) {
  if (encoding === "none") {
    return rawBuf;
  }
  if (encoding === "gzip") {
    return gzipSync(rawBuf, { level });
  }
  if (encoding === "zstd") {
    if (typeof zstdCompressSync !== "function") {
      throw new Error("当前 Node.js 版本不支持原生 node:zlib zstdCompressSync（需要 Node >= 22.15）");
    }
    return zstdCompressSync(rawBuf, {
      params: {
        [zlibConstants.ZSTD_c_compressionLevel]: level,
      },
    });
  }
  throw new Error(`不支持的请求体编码: ${encoding}`);
}

/**
 * 使用 Node.js 原生异步 node:zlib（libuv 线程池）压缩请求体，避免阻塞主事件循环。
 * @param {Buffer} rawBuf
 * @param {"none"|"gzip"|"zstd"} encoding
 * @param {number} level
 * @returns {Promise<Buffer>}
 */
export async function compressPayloadBufferAsync(rawBuf, encoding, level) {
  if (encoding === "none") {
    return rawBuf;
  }
  if (encoding === "gzip") {
    return await gzipAsync(rawBuf, { level });
  }
  if (encoding === "zstd") {
    if (typeof zstdCompressAsync !== "function") {
      throw new Error("当前 Node.js 版本不支持原生 node:zlib zstdCompress（需要 Node >= 22.15）");
    }
    return await zstdCompressAsync(rawBuf, {
      params: {
        [zlibConstants.ZSTD_c_compressionLevel]: level,
      },
    });
  }
  throw new Error(`不支持的请求体编码: ${encoding}`);
}

/**
 * 挂接为 `ctx.requestCompression` 的标准 Cordis 服务插件。
 */
export class RequestCompressionService extends Service {
  static name = "dsh-request-compression";
  static Config = Config;

  constructor(ctx, config) {
    super(ctx, "requestCompression", true);
    this._settings = {
      encoding: config?.encoding ?? "zstd",
      level: config?.level ?? 3,
      minBytes: config?.minBytes ?? 1024,
      urlPattern: config?.urlPattern ?? "/messages",
      targetOrigin: config?.targetOrigin ?? "",
    };
    this._records = [];

    ctx.effect(() => {
      const originalFetch = globalThis.fetch;

      globalThis.fetch = async (input, init) => {
        const url =
          typeof input === "string"
            ? input
            : input instanceof URL
              ? input.href
              : (input?.url ?? "");
        const method = (init?.method ?? "GET").toUpperCase();
        const shouldIntercept =
          method === "POST" &&
          url.includes(this._settings.urlPattern) &&
          (!this._settings.targetOrigin || url.startsWith(this._settings.targetOrigin)) &&
          typeof init?.body === "string";

        if (!shouldIntercept) {
          return originalFetch(input, init);
        }

        const rawBuf = Buffer.from(init.body, "utf8");
        const rawBytes = rawBuf.byteLength;
        const encoding = rawBytes >= this._settings.minBytes ? this._settings.encoding : "none";

        const tCompStart = performance.now();
        const wireBuf = await compressPayloadBufferAsync(rawBuf, encoding, this._settings.level);
        const compressMs = performance.now() - tCompStart;

        const headers = new Headers(init.headers ?? {});
        if (encoding !== "none") {
          headers.set("content-encoding", encoding);
        } else {
          headers.delete("content-encoding");
        }

        const tFetchStart = performance.now();
        const response = await originalFetch(input, {
          ...init,
          headers,
          body: encoding === "none" ? rawBuf : wireBuf,
        });
        const responseHeadersMs = performance.now() - tFetchStart;

        this._records.push({
          encoding,
          level: encoding === "none" ? 0 : this._settings.level,
          rawBytes,
          wireBytes: wireBuf.byteLength,
          compressMs: Number(compressMs.toFixed(4)),
          responseHeadersMs: Number(responseHeadersMs.toFixed(4)),
          totalToHeadersMs: Number((compressMs + responseHeadersMs).toFixed(4)),
          status: response.status,
        });

        return response;
      };

      return () => {
        globalThis.fetch = originalFetch;
      };
    }, "dsh-request-compression: fetch interceptor");
  }

  getSettings() {
    return { ...this._settings };
  }

  updateSettings(patch) {
    if (patch.encoding !== undefined) this._settings.encoding = patch.encoding;
    if (patch.level !== undefined) this._settings.level = patch.level;
    if (patch.minBytes !== undefined) this._settings.minBytes = patch.minBytes;
    if (patch.urlPattern !== undefined) this._settings.urlPattern = patch.urlPattern;
  }

  getRecords() {
    return [...this._records];
  }

  clearRecords() {
    this._records.length = 0;
  }
}

export default RequestCompressionService;
