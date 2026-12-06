/**
 * 纯 Node.js `node:crypto` 运行时动态生成临时本地 127.0.0.1 ECDSA P-256 X.509 v3 TLS 证书。
 * 零外部二进制依赖（Windows / Linux / macOS 通用），且不向仓库提交任何固定私钥。
 */

import { generateKeyPairSync, randomBytes, sign } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

function derLen(len) {
  if (len < 0x80) return Buffer.from([len]);
  const bytes = [];
  let n = len;
  while (n > 0) {
    bytes.unshift(n & 0xff);
    n >>= 8;
  }
  return Buffer.from([0x80 | bytes.length, ...bytes]);
}

function derTag(tag, content) {
  return Buffer.concat([Buffer.from([tag]), derLen(content.length), content]);
}

function derSeq(...items) {
  return derTag(0x30, Buffer.concat(items));
}

function derSet(...items) {
  return derTag(0x31, Buffer.concat(items));
}

function derInt(buf) {
  let b = Buffer.isBuffer(buf) ? buf : Buffer.from(buf);
  while (b.length > 1 && b[0] === 0 && (b[1] & 0x80) === 0) b = b.subarray(1);
  if (b[0] & 0x80) b = Buffer.concat([Buffer.from([0x00]), b]);
  return derTag(0x02, b);
}

function derBitString(buf) {
  return derTag(0x03, Buffer.concat([Buffer.from([0x00]), buf]));
}

function derOid(oidStr) {
  const parts = oidStr.split(".").map(Number);
  const out = [parts[0] * 40 + parts[1]];
  for (let i = 2; i < parts.length; i++) {
    let v = parts[i];
    const enc = [v & 0x7f];
    v >>= 7;
    while (v > 0) {
      enc.unshift((v & 0x7f) | 0x80);
      v >>= 7;
    }
    out.push(...enc);
  }
  return derTag(0x06, Buffer.from(out));
}

function derUtcTime(date) {
  const pad = (n) => String(n).padStart(2, "0");
  const s =
    pad(date.getUTCFullYear() % 100) +
    pad(date.getUTCMonth() + 1) +
    pad(date.getUTCDate()) +
    pad(date.getUTCHours()) +
    pad(date.getUTCMinutes()) +
    pad(date.getUTCSeconds()) +
    "Z";
  return derTag(0x17, Buffer.from(s, "ascii"));
}

function derToPem(label, derBuf) {
  const b64 = derBuf.toString("base64");
  const lines = b64.match(/.{1,64}/g) ?? [];
  return `-----BEGIN ${label}-----\n${lines.join("\n")}\n-----END ${label}-----\n`;
}

/**
 * 生成仅用于本地 127.0.0.1 / localhost 回环测试的临时自签 ECDSA P-256 TLS 证书。
 */
export function createEphemeralLocalCert() {
  const { privateKey, publicKey } = generateKeyPairSync("ec", {
    namedCurve: "prime256v1",
  });

  const spkiDer = publicKey.export({ type: "spki", format: "der" });
  const keyPem = privateKey.export({ type: "pkcs8", format: "pem" }).toString();

  // ecdsa-with-SHA256: 1.2.840.10045.4.3.2
  const sigAlg = derSeq(derOid("1.2.840.10045.4.3.2"));
  const serial = derInt(Buffer.concat([Buffer.from([0x01]), randomBytes(8)]));
  // CN=localhost
  const cnAttr = derSeq(derOid("2.5.4.3"), derTag(0x0c, Buffer.from("localhost", "utf8")));
  const name = derSeq(derSet(cnAttr));

  const now = new Date(Date.now() - 60_000);
  const later = new Date(Date.now() + 24 * 3600_000);
  const validity = derSeq(derUtcTime(now), derUtcTime(later));

  // Extensions: BasicConstraints (CA=TRUE) + SAN (DNS:localhost, IP:127.0.0.1)
  const basicConstraints = derSeq(
    derOid("2.5.29.19"),
    derTag(0x01, Buffer.from([0xff])), // critical=true
    derTag(0x04, derSeq(derTag(0x01, Buffer.from([0xff])))) // cA=TRUE
  );
  const sanValue = derSeq(
    derTag(0x82, Buffer.from("localhost", "ascii")), // dNSName
    derTag(0x87, Buffer.from([127, 0, 0, 1])) // iPAddress
  );
  const sanExt = derSeq(derOid("2.5.29.17"), derTag(0x04, sanValue));
  const extensions = derTag(0xa3, derSeq(basicConstraints, sanExt));

  const version = derTag(0xa0, derInt(Buffer.from([0x02]))); // v3
  const tbsCert = derSeq(version, serial, sigAlg, name, validity, name, spkiDer, extensions);
  const signature = sign("sha256", tbsCert, privateKey);
  const certDer = derSeq(tbsCert, sigAlg, derBitString(signature));
  const certPem = derToPem("CERTIFICATE", certDer);

  const dir = mkdtempSync(join(tmpdir(), "dsh-e2e-tls-"));
  const keyPath = join(dir, "server.key.pem");
  const certPath = join(dir, "server.cert.pem");
  writeFileSync(keyPath, keyPem, "utf8");
  writeFileSync(certPath, certPem, "utf8");

  return {
    dir,
    keyPath,
    certPath,
    keyPem,
    certPem,
    cleanup() {
      rmSync(dir, { recursive: true, force: true });
    },
  };
}
