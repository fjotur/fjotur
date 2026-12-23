// Opens the site's built pages in a real browser at phone sizes and reports what breaks: anything wider than the
// screen, a link or control smaller than 44px to touch, text under 12px, and where the #install and #pricing links
// land under the header. Exits 1 if anything does. Needs Google Chrome.
//
//   node site/devices.mjs                  every language, 360 and 390 wide: run before the site goes out
//   node site/devices.mjs --all            every language, on every size below (several minutes)
//   node site/devices.mjs --site <folder>  another copy of the site folder, such as an older one
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { dirname, extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const args = process.argv.slice(2);
let all = false, site = dirname(fileURLToPath(import.meta.url));
while (args.length) {
  const a = args.shift();
  if (a === "--all") all = true;
  else if (a === "--site" && args.length) site = resolve(args.shift());
  else { console.error("usage: node site/devices.mjs [--all] [--site <folder>]"); process.exit(2); }
}
// The languages are the ones the pages are made from; English is at the root, each other one in its own folder.
const languages = Object.keys(JSON.parse(readFileSync(join(site, "template", "strings.json"), "utf-8")));
const types = { ".html": "text/html; charset=utf-8", ".svg": "image/svg+xml", ".json": "application/json", ".png": "image/png" };
const server = createServer((q, r) => {
  let path = normalize(decodeURIComponent(new URL(q.url, "http://x").pathname));
  if (path.endsWith("/")) path += "index.html";
  try { const body = readFileSync(join(site, path)); r.writeHead(200, { "content-type": types[extname(path)] ?? "application/octet-stream" }); r.end(body); }
  catch { r.writeHead(404); r.end(); }
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const origin = `http://127.0.0.1:${server.address().port}`;
const chromePath = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const phones = [["phone", 360, 800], ["phone", 390, 844]];
const devices = !all ? phones : [...phones,
  ["iPhone SE", 375, 667], ["iPhone", 393, 852], ["iPhone Pro Max", 440, 956], ["iPhone on its side", 852, 393],
  ["small Android", 360, 800], ["Pixel", 412, 915], ["iPad mini", 744, 1133], ["iPad Air", 820, 1180],
  ["iPad Pro", 1032, 1376], ["iPad on its side", 1180, 820],
  // iPhone Duo, folded and open. Apple has not published its viewport; these are the figures third-party testers give,
  // the larger without Safari's bars (466×678, 626×890) and the smaller with them (382×580, 669×825).
  ["iPhone Duo folded", 466, 678], ["iPhone Duo folded, in Safari", 382, 580],
  ["iPhone Duo open", 626, 890], ["iPhone Duo open, in Safari", 669, 825],
  ["iPhone Duo open on its side", 890, 626], ["iPhone Duo open on its side, in Safari", 951, 669],
];
// Chrome picks a free port itself and writes it into its own folder: a port picked here could be another Chrome's,
// and the check would then drive that one.
const folder = mkdtempSync(tmpdir() + "/site-devices-");
const chrome = spawn(chromePath, ["--headless=new", "--hide-scrollbars", "--remote-debugging-port=0", `--user-data-dir=${folder}`, "about:blank"], { stdio: "ignore" });
process.on("exit", () => chrome.kill()); // even when the output is cut off early
process.stdout.on("error", () => process.exit(1));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const measure = `(() => {
  const W = document.documentElement.clientWidth, wide = [], small = [], tiny = [];
  for (const e of document.querySelectorAll("body *")) {
    const b = e.getBoundingClientRect();
    // A box that scrolls on its own (the install command) may be wider than what shows of it.
    const scrolls = (n) => n && n !== document.body && (getComputedStyle(n).overflowX === "auto" || getComputedStyle(n).overflowX === "scroll" || scrolls(n.parentElement));
    if (b.width && (b.right > W + 1 || b.left < -1) && !scrolls(e.parentElement)) wide.push(e.tagName + (e.id ? "#" + e.id : ""));
  }
  for (const e of document.querySelectorAll("a, button, select, summary")) {
    const b = e.getBoundingClientRect(), s = getComputedStyle(e);
    // An inline link's touch target is its line box plus its padding.
    const h = s.display === "inline" ? parseFloat(s.lineHeight || 0) + parseFloat(s.paddingTop) + parseFloat(s.paddingBottom) : b.height;
    if (b.width && b.height && h < 44) small.push((e.textContent || e.tagName).trim().split("\\n")[0].slice(0, 16) + " " + Math.round(h) + "px");
  }
  for (const e of document.querySelectorAll("p, li, h1, h2, h3, a, span")) if (e.textContent.trim() && parseFloat(getComputedStyle(e).fontSize) < 12) tiny.push(e.tagName);
  return { lang: document.documentElement.lang, W, scrollW: document.documentElement.scrollWidth, wide, small: [...new Set(small)], tiny: [...new Set(tiny)] };
})()`;
const landing = (target) => `(async () => {
  const a = document.querySelector('.cta a[href="#${target}"]') || document.querySelector('a[href="#${target}"]');
  if (!a) return null;
  a.click(); await new Promise((r) => setTimeout(r, 1500));
  const header = document.querySelector("header");
  const below = getComputedStyle(header).position === "sticky" ? header.getBoundingClientRect().bottom : 0;
  return Math.round(document.querySelector("#${target} h2").getBoundingClientRect().top - below);
})()`;
let bad = 0;
try {
  let list;
  for (let i = 0; i < 50 && !list; i++) {
    try {
      const port = readFileSync(join(folder, "DevToolsActivePort"), "utf-8").split("\n")[0];
      list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    } catch { await sleep(200); }
  }
  if (!list) throw new Error("Chrome did not start");
  const ws = new WebSocket(list.find((t) => t.type === "page").webSocketDebuggerUrl);
  await new Promise((r) => (ws.onopen = r));
  let id = 0; const waiting = new Map();
  ws.onmessage = (m) => { const d = JSON.parse(m.data); if (waiting.has(d.id)) { waiting.get(d.id)(d.result); waiting.delete(d.id); } };
  const send = (method, params = {}) => new Promise((r) => { waiting.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
  const run = async (expression) => (await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true })).result.value;
  await send("Page.enable"); await send("Runtime.enable");
  const { userAgent } = await send("Browser.getVersion");
  for (const lang of languages) {
    const url = `${origin}/${lang === "en" ? "" : lang.toLowerCase() + "/"}`;
    // The English page sends a reader on to the browser's own language, so the browser asks for the one being checked.
    await send("Emulation.setUserAgentOverride", { userAgent, acceptLanguage: lang });
    for (const [name, w, h] of devices) {
      await send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: true });
      await send("Emulation.setTouchEmulationEnabled", { enabled: true, maxTouchPoints: 5 });
      await send("Page.navigate", { url }); await sleep(1500);
      const m = await run(measure);
      if (m.lang !== lang) { bad++; console.log(`${lang} ${name} ${w}×${h}: NOT CHECKED, ${url} opened the page in "${m.lang}"`); continue; }
      const lands = [];
      for (const target of ["install", "pricing"]) {
        await send("Page.navigate", { url }); await sleep(1200);
        const below = await run(landing(target));
        // A heading hidden under the header is the fault; landing lower is the page running out to scroll.
        if (below !== null) lands.push(`#${target} ${below}px${below < 0 ? " UNDER THE HEADER" : ""}`);
        if (below !== null && below < 0) bad++;
      }
      const faults = [m.scrollW > m.W && `page ${m.scrollW}px wide`, m.wide.length && "too wide: " + m.wide.join(", "),
        m.small.length && "small to touch: " + m.small.join(", "), m.tiny.length && "text under 12px: " + m.tiny.join(", ")].filter(Boolean);
      bad += faults.length;
      console.log(`${lang} ${name} ${w}×${h}: ${faults.join("; ") || "fits"} | ${lands.join(", ")}`);
    }
  }
  ws.close();
} finally { chrome.kill(); server.close(); }
process.exit(bad ? 1 : 0);
