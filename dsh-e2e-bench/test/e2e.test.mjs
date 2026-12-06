/**
 * 端到端网络栈基准测试：验证 Layer-4 TCP 限速/RTT 代理 + 独立 TLS 1.3 HTTPS 服务端
 * + 官方 @deepseek-ai/dsh-llm-deepseek + Cordis 压缩插件完整运行并产出脱敏统计结果。
 */

import test from "node:test";
import assert from "node:assert/strict";
import { runRealE2eBenchmark } from "../src/bench-cli.mjs";

test("真实 dsh 网络栈（TLS 1.3 + TCP 限速代理 + 服务端 OS CPU）快速端到端闭环测试", async () => {
  const report = await runRealE2eBenchmark({
    hostLabel: "test-node",
    quick: true,
    cpuCodecs: [
      { encoding: "zstd", level: 3, name: "zstd:3" },
      { encoding: "none", level: 0, name: "none" },
      { encoding: "gzip", level: 6, name: "gzip:6" },
    ],
    netCodecs: [
      { encoding: "none", level: 0, name: "none" },
      { encoding: "zstd", level: 3, name: "zstd:3" },
    ],
    networkProfiles: [
      { id: "home-10m", label: "10 Mbps / 30ms RTT", uplinkMbps: 10, downlinkMbps: 100, rttMs: 30 },
      { id: "office-50m", label: "50 Mbps / 15ms RTT", uplinkMbps: 50, downlinkMbps: 500, rttMs: 15 },
    ],
  });

  assert.equal(report.anonymized, true);
  assert.equal(report.server_cpu_tls_bench.length, 2);
  assert.equal(report.network_shaping_e2e_bench.length, 2);

  // 校验 Suite A 多轮中位数/IQR 字段以及 none 不在首位时的基线配对计算（A2/B7）
  const cpu700 = report.server_cpu_tls_bench.find((x) => x.scenario === "700K");
  const cpuNone = cpu700.codecs.find((c) => c.codec === "none");
  const cpuZ3 = cpu700.codecs.find((c) => c.codec === "zstd:3");
  assert.equal(cpuNone.rounds, 2);
  assert.equal(cpuNone.server_delta_cpu_vs_none_ms, 0);
  assert.equal(typeof cpuZ3.server_os_cpu_iqr_ms, "number");
  assert.equal(typeof cpuZ3.server_delta_cpu_paired_median_ms, "number");
  assert.equal(typeof cpuZ3.server_tls_tcp_residual_saved_ms, "number");

  // 校验 700K 在 10 Mbps + 30ms RTT 下，开启 zstd:3 后实测真实网络栈耗时显著下降
  const s700 = report.network_shaping_e2e_bench.find((x) => x.scenario === "700K");
  assert.ok(s700);
  const p10 = s700.profiles.find((p) => p.profile_id === "home-10m");
  const rawMs = p10.codecs["none"].measured_dsh_net_ttft_ms;
  const z3Ms = p10.codecs["zstd:3"].measured_dsh_net_ttft_ms;
  assert.ok(rawMs > 1000, `700K 未压缩在 10Mbps 下应 > 1000ms，实测 ${rawMs}ms`);
  assert.ok(z3Ms < rawMs * 0.5, `700K zstd:3 应显著快于未压缩，实测 ${z3Ms}ms vs ${rawMs}ms`);
  assert.ok(p10.codecs["zstd:3"].tls_l4_cipher_bytes < p10.codecs["none"].tls_l4_cipher_bytes * 0.4);
  assert.ok(p10.codecs["zstd:3"].true_e2e_ttft.deepinfer_v41_flash_p50_ms.ttft_reduction_pct > 40);

  // 校验高带宽 50 Mbps 不会因 BDP 饥饿掉速：700K (~2.4MB) 理论耗时 ~384ms + 15ms RTT ≈ 400ms，实测应在 600ms 以内
  const p50 = s700.profiles.find((p) => p.profile_id === "office-50m");
  const raw50Ms = p50.codecs["none"].measured_dsh_net_ttft_ms;
  assert.ok(raw50Ms >= 360 && raw50Ms <= 600, `50 Mbps 700K 明文耗时应贴近理论 ~400ms，实测 ${raw50Ms}ms`);
});

test("缺少 none 基线档位时应显式报错（B7）", async () => {
  await assert.rejects(
    () =>
      runRealE2eBenchmark({
        quick: true,
        cpuCodecs: [{ encoding: "zstd", level: 3, name: "zstd:3" }],
        skipSuiteB: true,
      }),
    /none/
  );
  await assert.rejects(
    () =>
      runRealE2eBenchmark({
        quick: true,
        cpuCodecs: [{ encoding: "none", level: 0, name: "none" }],
        netCodecs: [{ encoding: "zstd", level: 3, name: "zstd:3" }],
      }),
    /none/
  );
});
