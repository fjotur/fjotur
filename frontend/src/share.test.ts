import { expect, test } from "vitest";
import type { CatalogReport } from "./host";
import { MAX_URL, shareText, shareTitle, shareUrl } from "./share";

const report: CatalogReport = {
  format: 1, fjotur: "1.2.0",
  test: { model: "Qwen/Qwen2.5-14B-Instruct", revision: "3680d0ca4103", temperature: 0, max_tokens: 256, prompt_sha256: "p" },
  machines: 2,
  devices: [
    { device: 1, kind: "mac", model: "Apple M4 Pro", memory_gb: 64, os: "macOS 26", layers: [1, 30], helper: false },
    { device: 2, kind: "nvidia", model: "NVIDIA GeForce RTX 4070 Ti", memory_gb: 12, os: "Windows 11", layers: [31, 48], helper: false },
    { device: 3, kind: "cpu", model: null, memory_gb: 32, os: "Windows 11", layers: null, helper: true },
  ],
  speed: { read_tokens_per_s: 100, write_tokens_per_s: 25, input_tokens: 40, output_tokens: 256 },
  answer_sha256: "a",
};

test("a nickname is added only when given, trimmed and kept short", () => {
  expect(JSON.parse(shareText(report, "  ")).nickname).toBeUndefined();
  expect(JSON.parse(shareText(report, " alice ")).nickname).toBe("alice");
  expect(JSON.parse(shareText(report, "x".repeat(100))).nickname).toHaveLength(40);
});

test("the title names the main line's devices and the model, not the helpers", () => {
  expect(shareTitle(report)).toBe("Device catalog: Apple M4 Pro + NVIDIA GeForce RTX 4070 Ti · Qwen2.5-14B-Instruct");
});

test("no repo yet, or an address too long, means copying only", () => {
  expect(shareUrl(report, "", null)).toBeNull();
  const url = shareUrl(report, "alice", "https://github.com/o/r/issues");
  expect(url).toContain("template=device-catalog.yml");
  expect(decodeURIComponent(url!.split("&report=")[1])).toBe(shareText(report, "alice"));
  const huge = { ...report, devices: Array.from({ length: 200 }, (_, i) => ({ ...report.devices[0], device: i })) };
  expect(shareUrl(huge, "", "https://github.com/o/r/issues")).toBeNull();
  expect(MAX_URL).toBe(8000);
});
