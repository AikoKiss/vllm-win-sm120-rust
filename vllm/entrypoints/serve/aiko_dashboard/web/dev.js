"use strict";
/* Developer Telemetry Inspector & Toggle Modal (BTDev).
   Controls /v1/dev/telemetry (0 ns lock-free bypass when OFF; microsecond stage waterfall,
   ITL jitter percentiles, and 11-category automatic bug/anomaly detection when ON). */

const BTDev = (typeof document === "undefined") ? null : (function () {
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const num = v => typeof v === "number" && Number.isFinite(v);
  const fmtMs = (v, d = 2) => num(v) ? v.toFixed(d) : "-";
  const ICON_CLOSE = `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>`;

  let host = null, timer = 0, snap = null, busy = false, copiedCli = false, returnTo = null;

  const apiKey = () => (typeof BTLock !== "undefined" && BTLock ? BTLock.key() || "" : "");
  const headers = (jsonBody = false) => {
    const h = {};
    const k = apiKey();
    if (k) h.Authorization = `Bearer ${k}`;
    if (jsonBody) h["Content-Type"] = "application/json";
    return h;
  };

  async function refresh() {
    if (!host) return;
    try {
      const r = await fetch("v1/dev/telemetry?limit=30", { cache: "no-store", headers: headers() });
      if (r.ok) {
        snap = await r.json();
        draw();
      }
    } catch (_) { /* keep current view */ }
  }

  async function toggle() {
    if (busy) return;
    busy = true;
    const next = !(snap && snap.enabled);
    try {
      const r = await fetch("v1/dev/telemetry", {
        method: "POST",
        headers: headers(true),
        body: JSON.stringify({ enabled: next }),
      });
      if (r.ok) await refresh();
    } finally {
      busy = false;
      draw();
    }
  }

  async function clearTraces() {
    if (busy) return;
    busy = true;
    try {
      const r = await fetch("v1/dev/telemetry/clear", { method: "POST", headers: headers(true) });
      if (r.ok) await refresh();
    } finally {
      busy = false;
      draw();
    }
  }

  async function exportBundle() {
    try {
      const r = await fetch("v1/dev/telemetry/export", { cache: "no-store", headers: headers() });
      if (!r.ok) return;
      const blob = await r.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `aiko-dev-telemetry-${Date.now()}.json`;
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1500);
    } catch (_) { /* ignore */ }
  }

  function copySidecarCli() {
    const cmd = `aiko-dev-bench --url ${location.origin} --suite all --out dev_bench_report.json`;
    if (typeof BTBar !== "undefined" && BTBar.copy) {
      BTBar.copy(cmd).then(ok => {
        if (!ok) return;
        copiedCli = true;
        draw();
        setTimeout(() => { copiedCli = false; if (host) draw(); }, 1600);
      });
    }
  }

  function stageRowsHtml(sp) {
    if (!sp) return "";
    const defs = [
      ["http_parse_ms", "HTTP Body + JSON", "ms", 2],
      ["tokenize_ms", "Chat Render + Tokenize", "ms", 2],
      ["queue_wait_ms", "Worker Queue Wait", "ms", 2],
      ["gpu_prefill_ms", "GPU Prefill Forward", "ms", 2],
      ["ttfm_ms", "Wire TTFM (End-to-End)", "ms", 2],
      ["parser_holdback_ms", "Parser Tag Holdback", "ms", 2],
      ["itl_p50_ms", "Decode ITL (Median)", "ms", 2],
      ["itl_max_ms", "Decode ITL (Max Spike)", "ms", 2],
      ["prefill_tok_s", "Prefill Throughput", "tok/s", 0],
      ["decode_tok_s", "Decode Throughput", "tok/s", 1],
      ["spec_accept_pct", "Speculative Acceptance", "%", 1],
      ["tokens_per_step", "Tokens / Target Step", "x", 2],
    ];
    return defs.map(([k, label, unit, d]) => {
      const o = sp[k];
      if (!o) return "";
      return `<tr><td>${esc(label)}</td><td class="r">${fmtMs(o.p50, d)}</td><td class="r">${fmtMs(o.p95, d)}</td><td class="r">${fmtMs(o.max, d)} <span class="u">${esc(unit)}</span></td></tr>`;
    }).filter(Boolean).join("");
  }

  function panelHtml() {
    const en = !!(snap && snap.enabled);
    const total = snap ? (snap.total_captured || 0) : 0;
    const anoms = (snap && Array.isArray(snap.anomalies)) ? snap.anomalies : [];
    const traces = (snap && Array.isArray(snap.traces)) ? snap.traces : [];
    const sRows = stageRowsHtml(snap && snap.stage_percentiles);

    const anomBlock = !anoms.length
      ? `<div class="dv-ok">0 bugs or anomalies flagged across ${total} captured trace${total === 1 ? "" : "s"}.</div>`
      : `<div class="dv-anoms">${anoms.slice(0, 8).map(a =>
          `<div class="dv-anom ${a.severity === "error" ? "err" : "warn"}"><b>${esc(a.kind)}</b><span>${esc(a.message)}</span></div>`
        ).join("")}</div>`;

    const traceBlock = !traces.length
      ? `<div class="dv-empty">${en ? "Waiting for /v1 requests — run a prompt, Chat, Bench, or aiko-dev-bench." : "Toggle Dev Telemetry ON to capture microsecond request waterfalls & bug checks."}</div>`
      : `<div class="dv-tscroll"><table class="dv-tbl"><thead><tr><th>ID</th><th class="r">Tok (P/C/O)</th><th class="r">Parse+Tok</th><th class="r">Queue</th><th class="r">Prefill</th><th class="r">TTFM</th><th class="r">ITL p50/max</th><th class="r">Decode</th><th>Status</th></tr></thead><tbody>`
        + traces.slice(0, 14).map(r => {
          const ptc = `${r.prompt_tokens}/${r.cached_tokens}/${r.output_tokens}`;
          const ptok = (r.http_parse_ms + r.tokenize_ms).toFixed(2);
          const itl = r.itl_p50_ms != null ? `${r.itl_p50_ms.toFixed(1)}/${(r.itl_max_ms || 0).toFixed(1)}` : "-";
          const dec = r.decode_tok_s != null ? `${r.decode_tok_s.toFixed(1)}` : "-";
          const hasAnom = Array.isArray(r.anomalies) && r.anomalies.length > 0;
          const badge = r.http_status >= 400 ? `<span class="err">HTTP ${r.http_status}</span>`
            : hasAnom ? `<span class="warn">${esc(r.anomalies[0].split(":")[0])}</span>`
            : `<span class="ok">${esc(r.finish_reason)}</span>`;
          return `<tr><td>${esc(r.req_id)}</td><td class="r">${esc(ptc)}</td><td class="r">${ptok}</td><td class="r">${r.queue_wait_ms.toFixed(2)}</td><td class="r">${r.gpu_prefill_ms.toFixed(2)}</td><td class="r">${r.ttfm_ms != null ? r.ttfm_ms.toFixed(2) : "-"}</td><td class="r">${itl}</td><td class="r">${dec}</td><td>${badge}</td></tr>`;
        }).join("") + `</tbody></table></div>`;

    const jpath = snap && snap.jsonl_path ? String(snap.jsonl_path) : "";
    const jline = jpath
      ? `<p class="dv-sub">Flight recorder (JSONL): <code>${esc(jpath)}</code></p>`
      : "";

    return `<div class="bnp dvp" role="dialog" aria-modal="true" aria-label="Developer Telemetry" tabindex="-1">`
      + `<div class="bh"><div><h2>Developer Telemetry &amp; Diagnostics</h2><p class="dv-sub">${en ? "ACTIVE · capturing microsecond stage waterfalls, ITL jitter &amp; 11 bug checks" : "OFF · 0 ns lock-free atomic bypass on /v1 hot path"}</p>${jline}</div>`
      + `<div class="dv-hact"><button type="button" class="btn sm ${en ? "dv-on" : ""}" id="dv-toggle">${en ? "Telemetry: ON" : "Enable Telemetry"}</button><button type="button" class="xb" id="dv-close" aria-label="Close">${ICON_CLOSE}</button></div></div>`
      + anomBlock
      + (sRows ? `<div class="dv-sec"><h3>Stage Waterfall Percentiles (${total} traces)</h3><table class="dv-tbl"><thead><tr><th>Stage / Metric</th><th class="r">p50</th><th class="r">p95</th><th class="r">Max</th></tr></thead><tbody>${sRows}</tbody></table></div>` : "")
      + `<div class="dv-sec"><h3>Recent Request Waterfalls (ms)</h3>${traceBlock}</div>`
      + `<div class="bf dv-ft"><div class="dv-btns"><button type="button" class="btn sm" id="dv-bench">Open Web Bench</button><button type="button" class="btn q sm" id="dv-cli">${copiedCli ? "Copied CLI!" : "Copy aiko-dev-bench CLI"}</button></div>`
      + `<div class="dv-btns"><button type="button" class="btn q sm" id="dv-clear"${total || anoms.length ? "" : " disabled"}>Clear</button><button type="button" class="btn q sm" id="dv-export">Export JSON</button></div></div>`
      + `</div>`;
  }

  function draw() {
    if (!host) return;
    const sc = host.querySelector(".dv-tscroll");
    const st = sc ? sc.scrollTop : 0;
    host.innerHTML = panelHtml();
    const sc2 = host.querySelector(".dv-tscroll");
    if (sc2 && st) sc2.scrollTop = st;
    host.querySelector("#dv-close").onclick = close;
    host.querySelector("#dv-toggle").onclick = toggle;
    host.querySelector("#dv-clear").onclick = clearTraces;
    host.querySelector("#dv-export").onclick = exportBundle;
    host.querySelector("#dv-cli").onclick = copySidecarCli;
    host.querySelector("#dv-bench").onclick = async () => {
      if (!(snap && snap.enabled)) {
        await fetch("v1/dev/telemetry", { method: "POST", headers: headers(true), body: JSON.stringify({ enabled: true }) }).catch(() => {});
      }
      close();
      if (typeof BTBench !== "undefined" && BTBench && typeof BTBar !== "undefined") {
        BTBench.open(BTBar.rig);
      }
    };
  }

  function onKey(e) {
    if (e.key === "Escape" && host) {
      e.stopPropagation();
      close();
    }
  }

  function close() {
    if (!host) return;
    clearInterval(timer);
    timer = 0;
    host.remove();
    host = null;
    document.removeEventListener("keydown", onKey, true);
    if (returnTo && document.contains(returnTo)) returnTo.focus();
  }

  function open() {
    if (host) { close(); return; }
    returnTo = document.activeElement;
    host = document.createElement("div");
    host.className = "shr";
    host.onclick = e => { if (e.target === host) close(); };
    document.body.append(host);
    document.addEventListener("keydown", onKey, true);
    draw();
    const dlg = host.querySelector(".dvp");
    if (dlg) dlg.focus();
    refresh();
    timer = setInterval(refresh, 1200);
  }

  return { open, close };
})();
