"use strict";
/* Developer Telemetry Inspector & Toggle Modal (BTDev).
   Controls /v1/dev/telemetry (0 ns lock-free bypass when OFF; microsecond stage waterfall,
   ITL jitter percentiles, and 11-category automatic bug/anomaly detection when ON). */

const BTDev = (typeof document === "undefined") ? null : (function () {
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const num = v => typeof v === "number" && Number.isFinite(v);
  const fmtMs = (v, d = 2) => num(v) ? v.toFixed(d) : "-";
  const ICON_CLOSE = `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>`;

  let host = null, timer = 0, snap = null, busy = false, copiedCli = false, copiedPath = false, returnTo = null;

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
      const r = await fetch("v1/dev/telemetry?limit=40", { cache: "no-store", headers: headers() });
      if (r.ok) {
        snap = await r.json();
        draw();
      }
    } catch (_) { /* keep current view */ }
  }

  async function toggle() {
    if (busy) return;
    busy = true;
    drawChrome();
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
      drawChrome();
    }
  }

  async function clearTraces() {
    if (busy) return;
    busy = true;
    drawChrome();
    try {
      const r = await fetch("v1/dev/telemetry/clear", { method: "POST", headers: headers(true) });
      if (r.ok) await refresh();
    } finally {
      busy = false;
      drawChrome();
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

  function copyText(txt, onOk) {
    if (typeof BTBar !== "undefined" && BTBar.copy) {
      BTBar.copy(txt).then(ok => { if (ok) onOk(); });
    } else if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).then(onOk).catch(() => {});
    }
  }

  function copySidecarCli() {
    const cmd = `aiko-dev-bench --url ${location.origin} --suite all --out dev_bench_report.json`;
    copyText(cmd, () => {
      copiedCli = true;
      drawChrome();
      setTimeout(() => { copiedCli = false; if (host) drawChrome(); }, 1600);
    });
  }

  function copyJsonlPath() {
    const p = snap && snap.jsonl_path ? String(snap.jsonl_path) : "";
    if (!p) return;
    copyText(p, () => {
      copiedPath = true;
      drawChrome();
      setTimeout(() => { copiedPath = false; if (host) drawChrome(); }, 1400);
    });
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

  function bodyHtml() {
    const en = !!(snap && snap.enabled);
    const total = snap ? (snap.total_captured || 0) : 0;
    const retained = snap ? (snap.retained_traces || 0) : 0;
    const totalAnoms = snap ? (snap.total_anomalies || 0) : 0;
    const anoms = (snap && Array.isArray(snap.anomalies)) ? snap.anomalies : [];
    const byKind = (snap && snap.anomalies_by_kind && typeof snap.anomalies_by_kind === "object") ? snap.anomalies_by_kind : {};
    const traces = (snap && Array.isArray(snap.traces)) ? snap.traces : [];
    const sp = snap && snap.stage_percentiles ? snap.stage_percentiles : null;
    const sRows = stageRowsHtml(sp);

    const ttfmKpi = sp && sp.ttfm_ms ? `${fmtMs(sp.ttfm_ms.p50, 1)} <span class="u">/ ${fmtMs(sp.ttfm_ms.p95, 1)} ms</span>` : "-";
    const decP50 = sp && sp.decode_tok_s ? `${fmtMs(sp.decode_tok_s.p50, 1)} <span class="u">tok/s</span>` : "-";
    const itlSub = sp && sp.itl_p50_ms ? `ITL p50 ${fmtMs(sp.itl_p50_ms.p50, 2)} ms` : "awaiting multi-tok decode";
    const hasErr = anoms.some(a => a.severity === "error");

    const kpiHtml = `<div class="dv-kpis">`
      + `<div class="dv-kpi"><span class="k">Captured Traces</span><b>${retained} <span class="u">/ ${total.toLocaleString()}</span></b><small>${en ? "ring buffer active" : "telemetry paused"}</small></div>`
      + `<div class="dv-kpi"><span class="k">Wire TTFM (p50 / p95)</span><b>${ttfmKpi}</b><small>${sp && sp.queue_wait_ms ? `queue p50 ${fmtMs(sp.queue_wait_ms.p50, 2)} ms` : "end-to-end first byte"}</small></div>`
      + `<div class="dv-kpi"><span class="k">Median Decode</span><b>${decP50}</b><small>${esc(itlSub)}</small></div>`
      + `<div class="dv-kpi ${totalAnoms ? (hasErr ? "err" : "warn") : "ok"}"><span class="k">Watchdog Status</span><b>${totalAnoms ? `${totalAnoms} flagged` : "0 anomalies"}</b><small>11 runtime checks</small></div>`
      + `</div>`;

    const kindChips = Object.entries(byKind)
      .filter(([, cnt]) => cnt > 0)
      .map(([k, cnt]) => `<span class="dv-chip">${esc(k)} <b>&times;${cnt}</b></span>`)
      .join("");

    const anomBlock = !anoms.length
      ? `<div class="dv-ok">0 bugs or anomalies flagged across ${total.toLocaleString()} captured trace${total === 1 ? "" : "s"}.</div>`
      : `<div class="dv-sec"><div class="dv-shd"><h3>Watchdog Anomaly Feed (${anoms.length} recent)</h3><div class="dv-chips">${kindChips}</div></div>`
        + `<div class="dv-anoms">${anoms.slice(0, 24).map(a =>
            `<div class="dv-anom ${a.severity === "error" ? "err" : "warn"}"><b>${esc(a.kind)}</b><span>${esc(a.message)}</span></div>`
          ).join("")}</div></div>`;

    const stagePane = `<div class="dv-sec"><h3>Stage Waterfall Percentiles (${retained} window)</h3>`
      + (sRows
          ? `<div class="dv-box"><table class="dv-tbl"><thead><tr><th>Stage / Metric</th><th class="r">p50</th><th class="r">p95</th><th class="r">Max</th></tr></thead><tbody>${sRows}</tbody></table></div>`
          : `<div class="dv-empty">No stage percentiles yet — send a /v1 request while telemetry is ON.</div>`)
      + `</div>`;

    const tracePane = `<div class="dv-sec"><h3>Recent Request Waterfalls (ms)</h3>`
      + (!traces.length
          ? `<div class="dv-empty">${en ? "Waiting for /v1 requests — run a prompt, Chat, Bench, or aiko-dev-bench." : "Toggle Dev Telemetry ON to capture microsecond request waterfalls & bug checks."}</div>`
          : `<div class="dv-tscroll"><table class="dv-tbl dv-rtbl"><thead><tr><th>ID</th><th class="r">Tok (P/C/O)</th><th class="r">Parse+Tok</th><th class="r">Queue</th><th class="r">Prefill</th><th class="r">TTFM</th><th class="r">ITL p50/max</th><th class="r">Decode</th><th class="st">Status</th></tr></thead><tbody>`
            + traces.slice(0, 30).map(r => {
              const ptc = `${r.prompt_tokens}/${r.cached_tokens}/${r.output_tokens}`;
              const ptok = (r.http_parse_ms + r.tokenize_ms).toFixed(2);
              const itl = r.itl_p50_ms != null ? `${r.itl_p50_ms.toFixed(1)}/${(r.itl_max_ms || 0).toFixed(1)}` : "-";
              const dec = r.decode_tok_s != null ? `${r.decode_tok_s.toFixed(1)}` : "-";
              const hasAnom = Array.isArray(r.anomalies) && r.anomalies.length > 0;
              const badge = r.http_status >= 400 ? `<span class="err">HTTP ${r.http_status}</span>`
                : hasAnom ? `<span class="warn">${esc(r.anomalies[0].split(":")[0])}</span>`
                : `<span class="ok">${esc(r.finish_reason)}</span>`;
              return `<tr><td class="id">${esc(r.req_id)}</td><td class="r">${esc(ptc)}</td><td class="r">${ptok}</td><td class="r">${r.queue_wait_ms.toFixed(2)}</td><td class="r">${r.gpu_prefill_ms.toFixed(2)}</td><td class="r">${r.ttfm_ms != null ? r.ttfm_ms.toFixed(2) : "-"}</td><td class="r">${itl}</td><td class="r">${dec}</td><td class="st">${badge}</td></tr>`;
            }).join("") + `</tbody></table></div>`)
      + `</div>`;

    return kpiHtml + anomBlock + `<div class="dv-grid">${stagePane}${tracePane}</div>`;
  }

  function shellHtml() {
    return `<div class="bnp dvp" role="dialog" aria-modal="true" aria-label="Developer Telemetry" tabindex="-1">`
      + `<div class="bh dv-hd"><div class="dv-title-wrap">`
      + `<div class="dv-trow"><h2>Developer Telemetry &amp; Diagnostics</h2><span class="dv-state" id="dv-state"></span></div>`
      + `<p class="dv-sub" id="dv-sub"></p>`
      + `<button type="button" class="dv-jpath" id="dv-jpath" hidden></button>`
      + `</div>`
      + `<div class="dv-hact"><button type="button" class="btn sm" id="dv-toggle"></button><button type="button" class="xb" id="dv-close" aria-label="Close">${ICON_CLOSE}</button></div></div>`
      + `<div class="dv-body" id="dv-dyn"></div>`
      + `<div class="bf dv-ft"><div class="dv-btns"><button type="button" class="btn sm" id="dv-bench">Open Web Bench</button><button type="button" class="btn q sm" id="dv-cli">Copy aiko-dev-bench CLI</button></div>`
      + `<div class="dv-btns"><button type="button" class="btn q sm" id="dv-clear">Clear</button><button type="button" class="btn q sm" id="dv-export">Export JSON</button></div></div>`
      + `</div>`;
  }

  function drawChrome() {
    if (!host) return;
    const en = !!(snap && snap.enabled);
    const total = snap ? (snap.total_captured || 0) : 0;
    const anoms = (snap && Array.isArray(snap.anomalies)) ? snap.anomalies : [];
    const jpath = snap && snap.jsonl_path ? String(snap.jsonl_path) : "";

    const stEl = host.querySelector("#dv-state");
    if (stEl) {
      stEl.className = `dv-state ${en ? "on" : "off"}`;
      stEl.textContent = en ? "ACTIVE" : "BYPASS (0 ns)";
    }
    const subEl = host.querySelector("#dv-sub");
    if (subEl) {
      subEl.textContent = en
        ? "Capturing microsecond stage waterfalls, ITL jitter percentiles & 11 runtime bug checks"
        : "Lock-free atomic bypass active on /v1 hot path (zero allocations, zero syscalls)";
    }
    const jpEl = host.querySelector("#dv-jpath");
    if (jpEl) {
      if (jpath) {
        jpEl.hidden = false;
        jpEl.title = `Click to copy JSONL path: ${jpath}`;
        jpEl.innerHTML = `<span class="k">JSONL</span><code>${esc(jpath)}</code><span class="cp">${copiedPath ? "copied" : "copy"}</span>`;
      } else {
        jpEl.hidden = true;
      }
    }
    const tog = host.querySelector("#dv-toggle");
    if (tog) {
      tog.className = `btn sm ${en ? "dv-on" : ""}`;
      tog.textContent = en ? "Telemetry: ON" : "Enable Telemetry";
      tog.disabled = busy;
    }
    const cli = host.querySelector("#dv-cli");
    if (cli) cli.textContent = copiedCli ? "Copied CLI!" : "Copy aiko-dev-bench CLI";
    const clr = host.querySelector("#dv-clear");
    if (clr) clr.disabled = busy || (!total && !anoms.length);
  }

  function draw() {
    if (!host) return;
    drawChrome();
    const dyn = host.querySelector("#dv-dyn");
    if (!dyn) return;
    const sel = window.getSelection && window.getSelection();
    if (sel && !sel.isCollapsed && dyn.contains(sel.anchorNode)) return;
    const bodySt = dyn.scrollTop;
    const anomEl = dyn.querySelector(".dv-anoms");
    const anomSt = anomEl ? anomEl.scrollTop : 0;
    const tscEl = dyn.querySelector(".dv-tscroll");
    const tscSt = tscEl ? tscEl.scrollTop : 0;

    dyn.innerHTML = bodyHtml();

    if (bodySt) dyn.scrollTop = bodySt;
    const anomEl2 = dyn.querySelector(".dv-anoms");
    if (anomEl2 && anomSt) anomEl2.scrollTop = anomSt;
    const tscEl2 = dyn.querySelector(".dv-tscroll");
    if (tscEl2 && tscSt) tscEl2.scrollTop = tscSt;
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
    host.className = "scrim";
    host.innerHTML = shellHtml();
    host.addEventListener("mousedown", e => { if (e.target === host) close(); });
    document.body.append(host);
    document.addEventListener("keydown", onKey, true);

    host.querySelector("#dv-close").onclick = close;
    host.querySelector("#dv-toggle").onclick = toggle;
    host.querySelector("#dv-clear").onclick = clearTraces;
    host.querySelector("#dv-export").onclick = exportBundle;
    host.querySelector("#dv-cli").onclick = copySidecarCli;
    host.querySelector("#dv-jpath").onclick = copyJsonlPath;
    host.querySelector("#dv-bench").onclick = async () => {
      if (!(snap && snap.enabled)) {
        await fetch("v1/dev/telemetry", { method: "POST", headers: headers(true), body: JSON.stringify({ enabled: true }) }).catch(() => {});
      }
      close();
      if (typeof BTBench !== "undefined" && BTBench && typeof BTBar !== "undefined") {
        BTBench.open(BTBar.rig);
      }
    };

    draw();
    const dlg = host.querySelector(".dvp");
    if (dlg) dlg.focus();
    refresh();
    timer = setInterval(refresh, 1200);
  }

  if (typeof window !== "undefined") {
    window.addEventListener("DOMContentLoaded", () => {
      try {
        if (location.hash === "#dev" || new URLSearchParams(location.search).get("dev") === "1") {
          setTimeout(open, 150);
        }
      } catch (_) { /* ignore */ }
    });
  }

  return { open, close };
})();
