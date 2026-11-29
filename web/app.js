"use strict";
const $ = (s, r = document) => r.querySelector(s);
const main = $("#main"), tip = $("#tip");
const C = { blue: "#2a78d6", orange: "#eb6834", aqua: "#1baf7a", yellow: "#eda100", mag: "#e87ba4", grey: "#9aa5b8" };
const PAL = [C.blue, C.orange, C.aqua, C.yellow, C.mag, "#6d5bd0", "#2d9cab", "#9b6b3a", C.grey];
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const pct = x => (100 * x).toFixed(0) + "%";
const cache = {};
const get = async u => cache[u] || (cache[u] = await (await fetch(u)).json());

// ---- tooltips (hover on any element with data-tip)
document.addEventListener("mousemove", e => {
  const t = e.target.closest("[data-tip]");
  if (!t) { tip.hidden = true; return; }
  tip.textContent = t.getAttribute("data-tip"); tip.hidden = false;
  tip.style.left = Math.min(e.clientX + 14, innerWidth - 300) + "px"; tip.style.top = e.clientY + 14 + "px";
});

// ---- tiny SVG helpers
function hbars(rows, { w = 560, label = r => r.label, value = r => r.value, max, fmt = v => v.toFixed(2), color = () => C.blue, ci, ref } = {}) {
  const lw = Math.max(150, 12 + 7.2 * Math.max(...rows.map(r => String(label(r)).length))), rh = 30, m = max || Math.max(...rows.map(r => (ci ? ci(r)[1] : 0) || value(r))) * 1.08, h = rows.length * rh + 26;
  const x = v => lw + (w - lw - 70) * v / m;
  let s = `<svg viewBox="0 0 ${w} ${h}" role="img">`;
  for (let i = 0; i <= 4; i++) { const v = m * i / 4; s += `<line class="grid" x1="${x(v)}" x2="${x(v)}" y1="0" y2="${h - 20}"/><text x="${x(v)}" y="${h - 6}" text-anchor="middle">${fmt(v)}</text>`; }
  if (ref != null) s += `<line x1="${x(ref)}" x2="${x(ref)}" y1="0" y2="${h - 20}" stroke="#1d2433" stroke-dasharray="4 3"/>`;
  rows.forEach((r, i) => {
    const y = i * rh + 4, v = value(r);
    s += `<text x="${lw - 8}" y="${y + 16}" text-anchor="end">${esc(label(r))}</text>`;
    s += `<rect x="${x(0)}" y="${y + 3}" width="${Math.max(2, x(v) - x(0))}" height="18" rx="4" fill="${color(r)}" data-tip="${esc(label(r))}: ${fmt(v)}${ci ? ` (95% CI ${fmt(ci(r)[0])}–${fmt(ci(r)[1])})` : ""}"/>`;
    if (ci) { const [a, b] = ci(r); s += `<line x1="${x(a)}" x2="${x(b)}" y1="${y + 12}" y2="${y + 12}" stroke="#1d2433" stroke-width="2"/><line x1="${x(a)}" x2="${x(a)}" y1="${y + 7}" y2="${y + 17}" stroke="#1d2433" stroke-width="2"/><line x1="${x(b)}" x2="${x(b)}" y1="${y + 7}" y2="${y + 17}" stroke="#1d2433" stroke-width="2"/>`; }
    s += `<text x="${x(ci ? ci(r)[1] : v) + 6}" y="${y + 16}">${fmt(v)}</text>`;
  });
  return s + "</svg>";
}
function table(head, rows) { return `<table><thead><tr>${head.map(h => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`; }
function heat(rowsObj, cols, rowKey, labels) {
  const mx = Math.max(...rowsObj.flatMap(r => cols.map(c => r[c] || 0)));
  const head = `<tr><th></th>${cols.map(c => `<th>${esc(labels[c] || c)}</th>`).join("")}</tr>`;
  const body = rowsObj.map(r => `<tr><th style="text-transform:none;font-size:13px;color:inherit">${esc(r[rowKey])}</th>${cols.map(c => { const v = r[c] || 0, a = v / mx; return `<td style="background:rgba(42,120,214,${(0.08 + 0.8 * a).toFixed(2)});color:${a > .55 ? "#fff" : "#1d2433"}" data-tip="${esc(r[rowKey])} · ${esc(labels[c] || c)}: ${pct(v)} of comments">${(100 * v).toFixed(0)}%</td>`; }).join("")}</tr>`).join("");
  return `<table class="heat">${head}${body}</table>`;
}

const views = {
  async content() {
    const d = await get("/api/content"), k = d.kruskal;
    const rows = d.table;
    const typeColor = Object.fromEntries(rows.map((r, i) => [r.content_type, PAL[i % PAL.length]]));
    main.innerHTML = `<div class="card"><h2>Which content attracts attention?</h2>
      <p class="muted">Engagement index = (likes + 3×comments) ÷ followers, divided by the median of posts on the <b>same platform and age</b>. 1.0 = a typical post. Whiskers: 95% bootstrap interval of the median.</p>
      ${hbars(rows, { label: r => r.content_type, value: r => r.index_median, ci: r => [r.ci_low, r.ci_high], ref: 1, color: r => typeColor[r.content_type] })}
      <p class="small muted">Kruskal-Wallis H = ${k.H.toFixed(0)}, p = ${k.p.toExponential(1)}, effect size ε² = ${k.epsilon2.toFixed(2)} (${k.n} posts). ${d.pairwise.filter(p => p.p_holm < .05).length} of ${d.pairwise.length} pairs differ after Holm correction.</p></div>
      <div class="card"><h3>The raw numbers, separately</h3>${table(["Content type", "Posts", "Median likes", "Median comments", "Median shares", "Median views"],
        rows.map(r => [r.content_type, r.posts, Math.round(r.likes_median).toLocaleString(), Math.round(r.comments_median).toLocaleString(),
          r.shares_median == null ? "–" : Math.round(r.shares_median).toLocaleString() + ` <span class="muted small">(${pct(r.shares_available)} posts)</span>`,
          r.views_median == null ? "–" : Math.round(r.views_median).toLocaleString() + ` <span class="muted small">(${pct(r.views_available)} posts)</span>`]))}
        <p class="small muted">Shares and views exist only where the platform shows them (Instagram hides most shares; photos have no views), so they are not used in the index.</p></div>
      <div class="card"><h3>Index by platform (median)</h3>${table(["Platform", ...rows.map(r => r.content_type)], d.by_platform.map(p => [p.platform, ...rows.map(r => (p[r.content_type] ?? "–"))]))}</div>`;
  },
  async wants() {
    const d = await get("/api/wants"), m = await get("/api/meta"), L = m.topic_labels;
    const rows = Object.entries(d.topic_share).map(([k, v]) => ({ label: L[k] || k, value: v, k }));
    const cols = Object.keys(d.topic_share).filter(t => t !== "other");
    main.innerHTML = `<div class="card"><h2>What does the audience want?</h2><p class="muted">${d.n_comments.toLocaleString()} comments, each given a language, topic, sentiment and purchase intent.</p>
      ${hbars(rows, { label: r => r.label, value: r => r.value, fmt: v => (100 * v).toFixed(0) + "%", color: (r, i) => C.blue })}
      <p>${Object.entries(d.language_share).map(([k, v]) => `<span class="pill">${esc(k)} ${pct(v)}</span>`).join("")} ${Object.entries(d.intent_share).map(([k, v]) => `<span class="pill" style="background:#e3f6ee">${esc(k)} ${pct(v)}</span>`).join("")}</p></div>
      <div class="card"><h3>Topic mix by campaign</h3>${heat(d.by_campaign, cols, "campaign", L)}</div>
      <div class="card"><h3>Topic mix by content type</h3>${heat(d.by_content_type, cols, "content_type", L)}</div>
      <div class="card"><h3>Delivery complaints by campaign</h3>${hbars(Object.entries(d.delivery_negative_by_campaign).sort((a, b) => b[1] - a[1]).map(([k, v]) => ({ label: k, value: v })), { fmt: v => (100 * v).toFixed(0) + "%", color: () => C.orange, max: 1 })}
      <p class="small muted">Share of delivery comments that are negative (complaints about orders already placed).</p></div>`;
  },
  async unusual() {
    const d = await get("/api/unusual");
    const W = 640, H = 340, P = 46, pts = d.points;
    const xs = pts.map(p => Math.log(p.x)), ys = pts.map(p => Math.log(p.y + 1e-4));
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const X = v => P + (W - P - 12) * (v - x0) / (x1 - x0), Y = v => H - P - (H - P - 12) * (v - y0) / (y1 - y0);
    let s = `<svg viewBox="0 0 ${W} ${H}"><line class="axis" x1="${P}" x2="${W - 12}" y1="${H - P}" y2="${H - P}"/><line class="axis" x1="${P}" x2="${P}" y1="12" y2="${H - P}"/>`;
    [0.25, 0.5, 1, 2, 4, 8, 16, 32].filter(v => Math.log(v) > x0 && Math.log(v) < x1).forEach(v => s += `<line class="grid" x1="${X(Math.log(v))}" x2="${X(Math.log(v))}" y1="12" y2="${H - P}"/><text x="${X(Math.log(v))}" y="${H - P + 16}" text-anchor="middle">${v}×</text>`);
    [0.005, 0.01, 0.02, 0.05, 0.1].filter(v => Math.log(v) > y0 && Math.log(v) < y1).forEach(v => s += `<line class="grid" x1="${P}" x2="${W - 12}" y1="${Y(Math.log(v))}" y2="${Y(Math.log(v))}"/><text x="${P - 6}" y="${Y(Math.log(v)) + 4}" text-anchor="end">${(100 * v).toFixed(1)}%</text>`);
    pts.filter(p => !p.f).forEach(p => s += `<circle cx="${X(Math.log(p.x)).toFixed(1)}" cy="${Y(Math.log(p.y + 1e-4)).toFixed(1)}" r="2.2" fill="#9aa5b8" opacity=".5"/>`);
    pts.filter(p => p.f).forEach(p => s += `<circle cx="${X(Math.log(p.x)).toFixed(1)}" cy="${Y(Math.log(p.y + 1e-4)).toFixed(1)}" r="4.5" fill="${C.orange}" stroke="#fff" stroke-width="1.5" data-tip="${p.id} · ${esc(p.t)} · index ${p.x}×"/>`);
    s += `<text x="${(W + P) / 2}" y="${H - 6}" text-anchor="middle">engagement vs comparable posts →</text><text transform="translate(12 ${H / 2}) rotate(-90)" text-anchor="middle">comments per like</text></svg>`;
    main.innerHTML = `<div class="card"><h2>Which marketing patterns are unusual?</h2>
      <p class="muted">Each post is compared with comparable posts (same platform and content type; comment mix also by campaign). <b>${d.n_flagged} of ${d.n_posts}</b> are flagged (orange): extreme engagement, comment volume or comment topic. A flag means “look at this post”, not “something is wrong”.</p>${s}</div>
      <div class="card"><h3>Flagged posts, most extreme first</h3>${table(["Post", "Platform / type", "Campaign", "Why it was flagged"], d.flagged.slice(0, 40).map(r => [r.post_id, esc(r.platform + " · " + r.content_type), esc(r.campaign), esc(r.reasons.join("; "))]))}
      ${d.flagged.length > 40 ? `<p class="small muted">Top 40 of ${d.flagged.length}; all are in outputs/tables/unusual_posts.csv.</p>` : ""}</div>`;
  },
  async needs() {
    const d = await get("/api/needs");
    main.innerHTML = `<div class="card"><h2>Which audience needs should the brand address?</h2>
      <p class="muted">Comments are clustered by meaning (TF-IDF → SVD → k-means, ${d.k} groups chosen by silhouette ${d.silhouette.toFixed(2)}; words in English, Roman Urdu and Urdu script that mean the same thing share a concept token).</p>
      ${hbars(d.segments.map(s => ({ label: s.name, value: s.share, s })), { fmt: v => (100 * v).toFixed(0) + "%", color: r => r.s.negative_share > .2 ? C.orange : C.blue, w: 700 })}
      <p class="small muted">Orange = more than 20% negative comments.</p></div>
      <div class="cols">${d.segments.map(s => `<div class="card"><h3>${esc(s.name)} <span class="muted small">${s.size.toLocaleString()} comments</span></h3>
        <p class="small">${Object.entries(s.languages).map(([k, v]) => `<span class="pill">${esc(k)} ${pct(v)}</span>`).join("")}<span class="pill">negative ${pct(s.negative_share)}</span><span class="pill">ready to buy ${pct(s.ready_to_buy)}</span></p>
        <p class="small muted">Most over-represented in <b>${esc(s.top_campaign)}</b> (${s.top_campaign_lift.toFixed(1)}× its overall share).</p>
        <p class="small">“${s.examples.slice(0, 3).map(esc).join("” · “")}”</p></div>`).join("")}</div>`;
  },
  async recs() {
    const r = await get("/api/recommendations");
    main.innerHTML = `<div class="card"><h2>What should the marketing team do next?</h2><p class="muted">Every recommendation carries the numbers behind it and a way to check whether it worked.</p>
      ${r.map((x, i) => `<div class="rec"><b>${i + 1}. <span class="pill">${esc(x.area)}</span> ${esc(x.action)}</b><ul>${x.evidence.map(e => `<li>${esc(e)}</li>`).join("")}</ul><div class="small muted">How to check: ${esc(x.check)}</div></div>`).join("")}</div>`;
  },
  async try() {
    main.innerHTML = `<div class="card"><h2>Try a comment</h2><p class="muted">Paste a comment in English, Roman Urdu or Urdu script.</p>
      <input type="text" id="c" value="Delivery kitne din mein hogi?" aria-label="Comment text"><button class="go" id="go">Analyse</button><div id="out"></div></div>`;
    const run = async () => {
      const t = $("#c").value; if (!t.trim()) return;
      const r = await (await fetch("/api/classify", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: t }) })).json();
      $("#out").innerHTML = r.error ? `<p>${esc(r.error)}</p>` : `<div class="res"><div><small>Language</small><b>${esc(r.language_type)}</b></div><div><small>Topic</small><b>${esc(r.topic_label)}</b></div><div><small>Sentiment</small><b>${esc(r.sentiment)}</b></div><div><small>Purchase intent</small><b>${esc(r.purchase_intent)}</b></div><div><small>Audience group</small><b>${esc(r.segment || "–")}</b></div></div>`;
    };
    $("#go").onclick = run; $("#c").addEventListener("keydown", e => e.key === "Enter" && run()); run();
  },
  async method() {
    const m = await get("/api/meta"), a = m.accuracy, o = m.overview;
    const u = (await get("/api/unusual")).check, n = await get("/api/needs");
    main.innerHTML = `<div class="card"><h2>Data &amp; method</h2>
      <p>${o.n_posts.toLocaleString()} posts, ${o.n_comments.toLocaleString()} comments · brands ${o.brands.join(", ")} · ${o.platforms.join(", ")}.</p>
      ${o.synthetic ? `<p><b>All data here is simulated</b> (is_synthetic = True). The method is real and runs unchanged on real data with the same columns; the findings describe the simulator, not any real brand.</p>` : ""}
      ${a ? `<h3>Accuracy against the planted truth (simulated data only)</h3><p>Topic ${(100 * a.topic).toFixed(1)}% · sentiment ${(100 * a.sentiment).toFixed(1)}% · intent ${(100 * a.intent).toFixed(1)}% · language ${(100 * a.language).toFixed(1)}%.
      ${u ? ` Unusual posts: found ${u.found} of ${u.planted} planted (recall ${pct(u.recall)}), precision ${pct(u.precision)}.` : ""}${n.check_ari != null ? ` Audience groups vs planted topics: adjusted Rand index ${n.check_ari.toFixed(2)}.` : ""}</p>
      <p class="muted small">These are optimistic: the keyword rules were written while looking at this simulated language, and the simulator is cleaner than real comments. On real data, hand-label about 200 comments and re-measure before trusting the topic shares.</p>` : ""}</div>`;
  },
};
async function show(name) {
  document.querySelectorAll("#tabs button").forEach(b => b.classList.toggle("on", b.dataset.tab === name));
  main.innerHTML = `<p class="muted">Loading…</p>`;
  try { await views[name](); } catch (e) { main.innerHTML = `<div class="card">Something went wrong: ${esc(e.message)}</div>`; }
  history.replaceState(null, "", "#" + name);
}
$("#tabs").addEventListener("click", e => { const b = e.target.closest("button"); if (b) show(b.dataset.tab); });
get("/api/meta").then(m => { if (m.overview.synthetic) $("#badge").textContent = "Simulated data"; });
show(location.hash.slice(1) in views ? location.hash.slice(1) : "content");
