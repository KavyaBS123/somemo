/* Live memory graph for the playground: notes (blue), topic files and Core (dark), original messages (green),
   and the citation lines between them. Built with a D3 force layout; it grows as the memory grows. */
window.PGGraph = (() => {
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const plain = t => String(t).replace(/\[\^[^\]\s]+\]/g, "").replace(/\[([^\]\n]*)\]\([^)\s]*\)/g, "$1").replace(/\*\*/g, "");
  let el, svg, gz, gl, gn, tip, hint, sim, zoom, W = 600, H = 420, userZoomed = false, pinned = null, fitTimer = null;
  let nodes = new Map(), links = [], linkKeys = new Set(), snapRef = null;

  function xTarget(d) { return W * ({ root: .5, file: .16, note: .33, session: .84, msg: .68 }[d.type] || .5); }
  const snip = (t, n) => { const s = plain(t).replace(/\s+/g, " ").trim(); return s.length > n ? s.slice(0, n - 1).trimEnd() + "…" : s; };
  const pillW = (label, px, pad) => Math.round(label.length * px + pad);

  function init(container) {
    el = container; el.innerHTML = "";
    svg = d3.select(el).append("svg").attr("class", "gsvg").attr("aria-hidden", "true");
    gz = svg.append("g"); gl = gz.append("g"); gn = gz.append("g");
    tip = d3.select(el).append("div").attr("class", "gtip").attr("hidden", true);
    hint = d3.select(el).append("p").attr("class", "ghint").text("Send a message and watch the memory grow here.");
    const lg = d3.select(el).append("div").attr("class", "glegend");
    lg.html('<span><i class="lc"></i>Core / topic file</span><span><i class="ln"></i>Note by the Writer</span><span><i class="lm"></i>Original message</span><span><i class="ll"></i>Cites</span>');
    d3.select(el).append("button").attr("type", "button").attr("class", "gfit").text("Fit").on("click", () => { userZoomed = false; fit(true); });
    zoom = d3.zoom().scaleExtent([0.3, 3]).on("zoom", e => { gz.attr("transform", e.transform); if (e.sourceEvent) userZoomed = true; if (!tip.attr("hidden")) placeTip(); });
    svg.call(zoom).on("dblclick.zoom", null);
    svg.on("click", e => { if (e.target === svg.node()) unpin(); });
    sim = d3.forceSimulation()
      .force("link", d3.forceLink().id(d => d.id).distance(l => l.dist).strength(l => l.str))
      .force("charge", d3.forceManyBody().strength(d => d.type === "msg" ? -90 : d.type === "note" ? -200 : -320))
      .force("collide", d3.forceCollide(d => d.r + 6).iterations(2))
      .force("x", d3.forceX(xTarget).strength(d => d.type === "root" ? .3 : d.type === "file" || d.type === "session" ? .14 : .06))
      .force("y", d3.forceY(() => H / 2).strength(.07))
      .alphaDecay(reduce ? .2 : .03)
      .on("tick", tick).on("end", () => { if (!userZoomed) fit(true); });
    new ResizeObserver(() => { const b = el.getBoundingClientRect(); if (!b.width) return; W = b.width; H = b.height; sim.force("x").x(xTarget); sim.force("y").y(H / 2); sim.alpha(.3).restart(); }).observe(el);
  }

  function build(snap) {
    const N = [], L = [], msgIds = new Set(snap.source.map(r => r.id));
    N.push({ id: "root", type: "root", label: "memory/", w: 92, h: 32, r: 40 });
    snap.files.forEach(f => {
      const fid = "f:" + f.path, core = f.path === snap.core;
      const paras = f.blocks.filter(b => b.k === "p" && b.pid);
      const flabel = core ? "Core" : f.path.replace(/^topics\//, "").replace(/\.md$/, "");
      const fw = Math.max(64, pillW(flabel, 8, 30));
      N.push({ id: fid, type: "file", core, label: flabel, path: f.path, count: paras.length, w: fw, h: 30, r: fw * .45 });
      L.push({ source: "root", target: fid, kind: "tree", dist: 95, str: .5 });
      paras.forEach(b => {
        const nid = "n:" + b.pid;
        const nlabel = snip(b.text, 26), nw = Math.min(210, pillW(nlabel, 6.6, 26));
        N.push({ id: nid, type: "note", pid: b.pid, text: b.text, cites: b.cites, path: f.path, parent: fid, label: nlabel, w: nw, h: 26, r: nw * .42 });
        L.push({ source: fid, target: nid, kind: "has", dist: 70, str: .8 });
        const seen = new Set();
        b.cites.forEach(c => c.sources.forEach(s => { if (msgIds.has(s) && !seen.has(s)) { seen.add(s); L.push({ source: nid, target: "m:" + s, kind: "cite", dist: 150, str: .18 }); } }));
        for (const m of b.text.matchAll(/\]\([^)\s]*#\^([0-9a-f]{8})\)/g)) L.push({ source: nid, target: "n:" + m[1], kind: "rel", dist: 70, str: .4 });
      });
    });
    const bySess = {};
    snap.source.forEach(r => (bySess[r.session] = bySess[r.session] || []).push(r));
    Object.entries(bySess).forEach(([s, rs]) => {
      const sid = "s:" + s;
      N.push({ id: sid, type: "session", label: "D" + s, date: rs[0].observed, count: rs.length, r: 17 });
      L.push({ source: "root", target: sid, kind: "tree", dist: 110, str: .4 });
      rs.forEach(r => { N.push({ id: "m:" + r.id, type: "msg", rid: r.id, label: r.id, speaker: r.speaker, text: r.text, date: r.observed, parent: sid, w: pillW(r.id, 7, 18), h: 20, r: 20 }); L.push({ source: sid, target: "m:" + r.id, kind: "sess", dist: 42, str: 1 }); });
    });
    const ids = new Set(N.map(n => n.id));
    return { N, L: L.filter(l => ids.has(l.source) && ids.has(l.target)) };
  }

  function update(snap, changed = {}) {
    if (!el) return;
    snapRef = snap;
    const { N, L } = build(snap), fresh = new Set(), next = new Map();
    N.forEach(d => {
      const old = nodes.get(d.id);
      if (old) { Object.assign(old, d); next.set(d.id, old); return; }
      const p = d.parent && (nodes.get(d.parent) || next.get(d.parent));
      d.x = p ? p.x + (Math.random() - .5) * 40 : xTarget(d) + (Math.random() - .5) * 40;
      d.y = p ? p.y + (Math.random() - .5) * 40 : H / 2 + (Math.random() - .5) * 80;
      d.born = true; fresh.add(d.id); next.set(d.id, d);
    });
    nodes = next;
    const key = l => `${l.source}>${l.target}`;
    L.forEach(l => { l.key = key(l); l.born = !linkKeys.has(l.key) && linkKeys.size > 0; });
    linkKeys = new Set(L.map(l => l.key)); links = L;
    render();
    sim.nodes([...nodes.values()]); sim.force("link").links(links);
    sim.alpha(fresh.size ? .9 : .35).restart();
    Object.entries(changed).forEach(([pid, kind]) => { if (kind === "upd") flash(gn.selectAll(".gn").filter(d => d.id === "n:" + pid), "pulse-upd", 1400); });
    hint.attr("hidden", snap.source.length ? true : null);
    setTimeout(() => { nodes.forEach(d => { d.born = false; }); links.forEach(l => { l.born = false; }); gn.selectAll(".gn").classed("pop", false); gl.selectAll("path").classed("born", false); }, 1600);
    clearTimeout(fitTimer); fitTimer = setTimeout(() => { if (!userZoomed) fit(true); }, 900);
  }

  function render() {
    gl.selectAll("path").data(links, d => d.key).join(
      e => e.append("path").attr("class", d => `gl ${d.kind}${d.born ? " born" : ""}`),
      u => u.attr("class", d => `gl ${d.kind}${d.born ? " born" : ""}`), x => x.remove());
    const arr = [...nodes.values()];
    gn.selectAll("g.gn").data(arr, d => d.id).join(enter => {
      const g = enter.append("g").attr("class", d => `gn ${d.type}${d.core ? " core" : ""}${d.born ? " pop" : ""}`)
        .on("mouseenter", (e, d) => { if (!pinned) showTip(d); }).on("mouseleave", () => { if (!pinned) hideTip(); })
        .on("click", (e, d) => { e.stopPropagation(); if (pinned === d) unpin(); else { pinned = d; showTip(d); tip.classed("pinned", true); } })
        .call(d3.drag().on("start", (e, d) => { if (!e.active) sim.alphaTarget(.25).restart(); d.fx = d.x; d.fy = d.y; })
          .on("drag", (e, d) => { d.fx = e.x; d.fy = e.y; if (pinned === d || !pinned) placeTip(); })
          .on("end", (e, d) => { if (!e.active) sim.alphaTarget(0); d.fx = null; d.fy = null; }));
      g.append("g").attr("class", "gi");
      return g;
    }, u => u.attr("class", d => `gn ${d.type}${d.core ? " core" : ""}`), x => x.transition().duration(300).style("opacity", 0).remove());
    gn.selectAll("g.gn").select(".gi").each(function (d) {
      const sig = `${d.type}|${d.label || ""}|${d.w || d.r}`;
      if (this.__sig === sig) return;
      this.__sig = sig;
      const s = d3.select(this); s.selectAll("*").remove();
      if (d.type === "session") {
        s.append("circle").attr("class", "ring").attr("r", d.r + 3);
        s.append("circle").attr("class", "body").attr("r", d.r);
        s.append("text").attr("text-anchor", "middle").attr("dy", 4.5).text(d.label);
      } else {
        s.append("rect").attr("class", "ring").attr("x", -d.w / 2 - 3).attr("y", -d.h / 2 - 3).attr("width", d.w + 6).attr("height", d.h + 6).attr("rx", (d.h + 6) / 2);
        s.append("rect").attr("class", "body").attr("x", -d.w / 2).attr("y", -d.h / 2).attr("width", d.w).attr("height", d.h).attr("rx", d.type === "note" ? 8 : d.h / 2);
        s.append("text").attr("text-anchor", "middle").attr("dy", d.type === "msg" ? 4 : 4.5).text(d.label);
      }
    });
  }

  function tick() {
    gl.selectAll("path").attr("d", l => {
      const s = l.source, t = l.target;
      if (!s || s.x === undefined) return "";
      if (l.kind !== "cite") return `M${s.x},${s.y}L${t.x},${t.y}`;
      const mx = (s.x + t.x) / 2, my = (s.y + t.y) / 2 - Math.min(60, Math.abs(t.x - s.x) * .18);
      return `M${s.x},${s.y}Q${mx},${my} ${t.x},${t.y}`;
    });
    gn.selectAll("g.gn").attr("transform", d => `translate(${d.x},${d.y})`);
    if (pinned || !tip.attr("hidden")) placeTip();
  }

  let tipNode = null;
  function showTip(d) {
    tipNode = d;
    let h = "";
    if (d.type === "note") {
      const src = [...new Set((d.cites || []).flatMap(c => c.sources))];
      h = `<div class="gk">Note <code>^${esc(d.pid)}</code> in <code>${esc(d.path)}</code></div><div>${esc(plain(d.text))}</div>` +
        (src.length ? `<div class="gk" style="margin-top:6px">Cites ${src.map(s => `<code>${esc(s)}</code>`).join(" ")}</div>` : "");
    } else if (d.type === "msg") {
      h = `<div class="gk"><code>${esc(d.rid)}</code> · ${esc(d.speaker)} · ${esc(d.date)}</div><div>${esc(d.text)}</div>`;
    } else if (d.type === "session") {
      h = `<div class="gk">Session ${esc(d.label)} · ${esc(d.date)}</div><div>${d.count} message${d.count === 1 ? "" : "s"}, saved word for word</div>`;
    } else {
      h = `<div class="gk"><code>${esc(d.path)}</code></div><div>${d.core ? "Core, shown with every request. " : ""}${d.count} note${d.count === 1 ? "" : "s"}</div>`;
    }
    tip.html(h).attr("hidden", null); placeTip();
    gl.selectAll("path").classed("hot", l => l.source.id === d.id || l.target.id === d.id);
  }
  function placeTip() {
    if (!tipNode || tipNode.x === undefined) return;
    const t = d3.zoomTransform(svg.node()), x = t.applyX(tipNode.x), y = t.applyY(tipNode.y);
    const tw = tip.node().offsetWidth, th = tip.node().offsetHeight;
    tip.style("left", Math.max(8, Math.min(W - tw - 8, x + 16)) + "px").style("top", Math.max(8, Math.min(H - th - 8, y - th / 2)) + "px");
  }
  function hideTip() { tip.attr("hidden", true); tipNode = null; gl.selectAll("path").classed("hot", false); }
  function unpin() { pinned = null; tip.classed("pinned", false); hideTip(); }

  function fit(animate) {
    const arr = [...nodes.values()];
    if (!arr.length || !svg) return;
    const xs = arr.map(d => d.x), ys = arr.map(d => d.y);
    const x0 = Math.min(...xs) - 60, x1 = Math.max(...xs) + 60, y0 = Math.min(...ys) - 50, y1 = Math.max(...ys) + 50;
    const k = Math.max(.3, Math.min(1.5, W / (x1 - x0), (H - 40) / (y1 - y0)));
    const tr = d3.zoomIdentity.translate(W / 2 - k * (x0 + x1) / 2, (H - 30) / 2 - k * (y0 + y1) / 2).scale(k);
    (animate && !reduce ? svg.transition().duration(650) : svg).call(zoom.transform, tr);
  }

  function flash(sel, cls, ms) {
    sel.each(function () { this.classList.remove(cls); void this.getBoundingClientRect(); this.classList.add(cls); });
    setTimeout(() => sel.classed(cls, false), ms);
  }
  function pulse(kind, data) {
    if (!el) return;
    const all = gn.selectAll(".gn");
    if (kind === "scan") {
      all.filter(d => d.type === "note").each(function () { this.style.setProperty("--d", (Math.random() * .5).toFixed(2) + "s"); });
      flash(all.filter(d => d.type === "note"), "scan", 1300);
    } else if (kind === "read") {
      const p = String(data || ""), m = p.match(/^source\/D(\d+)\.md/);
      if (m) flash(all.filter(d => d.id === "s:" + m[1] || d.parent === "s:" + m[1]), "pulse-read", 1200);
      else flash(all.filter(d => d.id === "f:" + p || (d.type === "note" && d.path === p)), "pulse-read", 1200);
    } else if (kind === "ok") {
      const t = new Set(data || []);
      flash(all.filter(d => d.type === "file" && (t.size ? t.has(d.path) : true)), "pulse-ok", 1200);
    } else if (kind === "bad") {
      flash(d3.select(el), "shake", 600);
    } else if (kind === "evidence") {
      const ids = new Set((data || []).flatMap(x => String(x).match(/D\d+:\d+/g) || []));
      flash(all.filter(d => d.type === "msg" && ids.has(d.rid)), "pulse-ev", 2200);
      gl.selectAll("path").classed("hot", l => l.kind === "cite" && ids.has(String(l.target.id).slice(2)));
      setTimeout(() => gl.selectAll("path").classed("hot", false), 2200);
    }
  }
  function reset() { nodes = new Map(); links = []; linkKeys = new Set(); userZoomed = false; unpin(); if (gl) { gl.selectAll("*").remove(); gn.selectAll("*").remove(); } }
  return { init, update, pulse, reset, fit: () => fit(true) };
})();
