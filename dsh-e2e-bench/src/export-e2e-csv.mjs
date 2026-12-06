/**
 * 将 `e2e_network_bench.json` 确定性导出为 `e2e_network_summary.csv`（含样本次数与 P25/P75/IQR 离散度）。
 *
 * 用法：
 *   node src/export-e2e-csv.mjs <input.json> <output.csv>
 */

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";

export const E2E_CSV_HEADERS = [
  "scenario",
  "target_tokens",
  "profile_id",
  "uplink_mbps",
  "rtt_ms",
  "codec",
  "repeats",
  "raw_bytes",
  "http_wire_bytes",
  "tls_l4_cipher_bytes",
  "client_compress_ms",
  "measured_dsh_net_ttft_ms",
  "measured_dsh_net_ttft_p25_ms",
  "measured_dsh_net_ttft_p75_ms",
  "measured_dsh_net_ttft_iqr_ms",
  "measured_dsh_net_ttft_min_ms",
  "measured_dsh_net_ttft_max_ms",
  "net_saved_pct",
  "total_ttft_infer277_ms",
  "ttft_reduction_infer277_pct",
  "total_ttft_infer459_ms",
  "ttft_reduction_infer459_pct",
  "total_ttft_infer1000_ms",
  "ttft_reduction_infer1000_pct",
];

function csvCell(val) {
  if (val === undefined || val === null) return "";
  const s = String(val);
  if (s.includes(",") || s.includes('"') || s.includes("\n")) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function buildE2eSummaryCsv(report) {
  const lines = [E2E_CSV_HEADERS.join(",")];
  for (const sc of report.network_shaping_e2e_bench ?? []) {
    for (const prof of sc.profiles ?? []) {
      for (const [cname, c] of Object.entries(prof.codecs ?? {})) {
        const t277 = c.true_e2e_ttft?.deepinfer_v41_flash_p50_ms ?? {};
        const t459 = c.true_e2e_ttft?.deepinfer_v41_flash_p90_ms ?? {};
        const t1000 = c.true_e2e_ttft?.heavy_long_context_ref_ms ?? {};
        const row = [
          sc.scenario,
          sc.target_tokens,
          prof.profile_id,
          prof.uplink_mbps,
          prof.rtt_ms,
          cname,
          c.repeats ?? 1,
          c.raw_bytes,
          c.http_wire_bytes,
          c.tls_l4_cipher_bytes,
          c.client_compress_ms,
          c.measured_dsh_net_ttft_ms,
          c.measured_dsh_net_ttft_p25_ms ?? c.measured_dsh_net_ttft_ms,
          c.measured_dsh_net_ttft_p75_ms ?? c.measured_dsh_net_ttft_ms,
          c.measured_dsh_net_ttft_iqr_ms ?? 0,
          c.measured_dsh_net_ttft_min_ms ?? c.measured_dsh_net_ttft_ms,
          c.measured_dsh_net_ttft_max_ms ?? c.measured_dsh_net_ttft_ms,
          c.net_saved_pct,
          t277.compressed_total_ttft_ms ?? "",
          t277.ttft_reduction_pct ?? "",
          t459.compressed_total_ttft_ms ?? "",
          t459.ttft_reduction_pct ?? "",
          t1000.compressed_total_ttft_ms ?? "",
          t1000.ttft_reduction_pct ?? "",
        ];
        lines.push(row.map(csvCell).join(","));
      }
    }
  }
  return lines.join("\n") + "\n";
}

export function writeE2eSummaryCsv(report, outputCsvPath) {
  mkdirSync(dirname(outputCsvPath), { recursive: true });
  writeFileSync(outputCsvPath, buildE2eSummaryCsv(report), "utf8");
}

if (process.argv[1] && process.argv[1].endsWith("export-e2e-csv.mjs")) {
  const [inJson, outCsv] = process.argv.slice(2);
  if (!inJson || !outCsv) {
    console.error("Usage: node src/export-e2e-csv.mjs <e2e_network_bench.json> <e2e_network_summary.csv>");
    process.exit(1);
  }
  const report = JSON.parse(readFileSync(inJson, "utf8"));
  writeE2eSummaryCsv(report, outCsv);
  console.error(`Wrote E2E summary CSV to ${outCsv}`);
}
