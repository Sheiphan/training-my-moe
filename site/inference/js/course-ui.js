/* The course's calculators. Every one is built from CourseLogic (checked against the Python by tests/test_site_inference.py)
 * and COURSE_PRESETS (computed by the builder from the real qwenmoe code). A widget never stores a result: it recomputes on input. */
(function () {
  "use strict";
  const P = window.COURSE_PRESETS;
  const L = window.CourseLogic;

  /* ---------- tiny DOM helpers ---------- */
  function el(tag, attrs, ...kids) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (k === "class") e.className = v;
      else if (k === "text") e.textContent = v;
      else if (k === "html") e.innerHTML = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) if (kid !== null && kid !== undefined) e.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
    return e;
  }
  const label = (text, input) => el("label", {}, el("span", { text }), input);
  const number = (value, o = {}) => el("input", { type: "number", value, min: o.min, max: o.max, step: o.step || "any" });
  const select = (opts, value) => {
    const s = el("select", {}, opts.map(([v, t]) => el("option", { value: v, text: t })));
    s.value = value;
    return s;
  };
  const stat = (name, value, hot) => el("div", { class: "stat" + (hot ? " hot" : "") }, el("small", { text: name }), el("b", { text: value }));
  const fmt = (x, d = 2) => (x === Infinity ? "∞" : Number(x).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: 0 }));
  const bytes = (n) => (n >= 1e9 ? fmt(n / 1e9, 2) + " GB" : n >= 1e6 ? fmt(n / 1e6, 1) + " MB" : n >= 1e3 ? fmt(n / 1e3, 1) + " kB" : fmt(n, 0) + " B");
  const ms = (s) => fmt(s * 1000, s < 0.01 ? 3 : 2) + " ms";
  const nums = (text) => text.split(/[\s,;]+/).filter((x) => x !== "").map(Number).filter((x) => !Number.isNaN(x));
  function table(headers, rows) {
    return el("div", { class: "tablewrap" }, el("table", {}, el("thead", {}, el("tr", {}, headers.map((h) => el("th", { text: h })))),
      el("tbody", {}, rows.map((r) => el("tr", {}, r.map((c) => (c && c.nodeType ? el("td", {}, c) : el("td", { text: c }))))))));
  }
  function bar(name, frac, valueText, cls) {
    return el("div", { class: "bar" }, el("span", { text: name }), el("div", { class: "track" }, el("div", { class: "fill " + (cls || ""), style: `width:${Math.max(0, Math.min(1, frac)) * 100}%` })), el("span", { class: "val", text: valueText }));
  }
  const mounts = {};

  /* ---------- 046: the engine's settings ---------- */
  mounts.configs = (root) => {
    const q = el("input", { type: "text", placeholder: "filter by name, e.g. chunk, quant, prefix", "aria-label": "Filter settings" });
    const out = el("div");
    const draw = () => {
      out.textContent = "";
      for (const [cls, fields] of Object.entries(P.configFields)) {
        const rows = fields.filter((f) => f.name.includes(q.value.trim().toLowerCase())).map((f) => [el("code", { text: f.name }), f.type, el("code", { text: f.default })]);
        out.append(el("p", { class: "note", text: `${cls}: ${rows.length} of ${fields.length} fields` }), rows.length ? table(["field", "type", "default"], rows) : el("p", { class: "note", text: "no match" }));
      }
    };
    q.addEventListener("input", draw);
    root.append(label("Filter", q), out);
    draw();
  };

  /* ---------- 047: the decode roofline ---------- */
  mounts.budget = (root) => {
    const models = Object.keys(P.models);
    const model = select(models.map((k) => [k, P.models[k].label]), "ours");
    const batch = number(1, { min: 1 }), context = number(256, { min: 1 });
    const dtype = select([["4", "fp32 (4 B)"], ["2", "bf16 (2 B)"], ["1", "8-bit (1 B)"]], "4");
    const kvd = select([["", "same as weights"], ["2", "bf16 (2 B)"], ["1", "8-bit (1 B)"]], "");
    const touched = select([["all", "all experts (upper bound)"], ["topk", "top-k only (one token)"], ["uniform", "uniform routing at this batch"]], "topk");
    const bw = number((P.hardware.bw / 1e9).toFixed(1), { min: 1 }), peak = number((P.hardware.peak / 1e12).toFixed(2), { min: 0.01 });
    const mem = number(24, { min: 1 }), reserve = number(0.1, { min: 0, max: 0.95, step: 0.05 });
    const out = el("div", { class: "out" }), bars = el("div", { class: "bars" }), note = el("p", { class: "note" });
    const update = () => {
      const m = P.models[model.value];
      const dense = m.nRouted === 0;
      touched.disabled = dense;
      const B = Math.max(1, Math.floor(+batch.value));
      let t = null;
      if (!dense) t = touched.value === "all" ? null : touched.value === "topk" ? m.topK : L.expectedExperts(m.nRouted, m.topK, B);
      const r = L.decodeStep(m, { batch: B, context: +context.value, dtypeBytes: +dtype.value, kvDtypeBytes: kvd.value === "" ? null : +kvd.value, touched: t, bw: +bw.value * 1e9, peak: +peak.value * 1e12 });
      const fit = L.maxConcurrent(m, { context: +context.value, dtypeBytes: +dtype.value, kvDtypeBytes: kvd.value === "" ? null : +kvd.value, memBytes: +mem.value * 2 ** 30, reserve: +reserve.value });
      out.textContent = "";
      out.append(stat("weights read per step", bytes(r.weights)), stat("KV read (all sequences)", bytes(B * r.kvPerSeq)), stat("bytes moved", bytes(r.bytes)), stat("memory time (the floor)", ms(r.tMem), true),
        stat("compute time", ms(r.tCompute)), stat("this step is", r.bound + "-bound", true), stat("intensity vs ridge", `${fmt(r.intensity, 2)} vs ${fmt(r.ridge, 1)} FLOP/B`),
        stat("tokens/s ceiling", fmt(B / r.floor, 0)), stat("intensity ceiling", fmt(r.ceiling, 1) + " FLOP/B"), stat("batch that reaches the ridge", r.crossover === null ? "never" : fmt(r.crossover, 0)),
        stat(`sequences that fit in ${mem.value} GB`, fmt(fit, 0)));
      bars.textContent = "";
      const top = Math.max(r.tMem, r.tCompute);
      bars.append(bar("memory time", r.tMem / top, ms(r.tMem)), bar("compute time", r.tCompute / top, ms(r.tCompute), "b"));
      note.textContent = dense ? "A dense model reads all its weights every step, so \"experts touched\" does not apply." : touched.value === "uniform" ? `Uniform routing at batch ${B} touches an expected ${fmt(t, 2)} of ${m.nRouted} experts per layer (an assumption: step 17 measures real routing).` : "";
    };
    root.append(el("div", { class: "controls" }, label("Model", model), label("Batch", batch), label("Context (tokens)", context), label("Weights", dtype), label("KV cache", kvd), label("Experts read", touched),
      label("Bandwidth GB/s", bw), label("Peak TFLOP/s", peak), label("Memory GB", mem), label("Reserve fraction", reserve)), out, bars, note,
    el("p", { class: "note", text: `Defaults for the two device numbers: ${P.hardware.source}. A floor is not a prediction: the real step is at or above it.` }));
    root.querySelectorAll("input,select").forEach((c) => c.addEventListener("input", update));
    update();
  };

  /* ---------- 048: percentiles and the queue ---------- */
  mounts.percentiles = (root) => {
    const ta = el("textarea", { "aria-label": "Latencies" }, "58, 60, 61, 62, 63, 65, 66, 70, 95, 480");
    const out = el("div", { class: "out" }), note = el("p", { class: "note" });
    const update = () => {
      const v = nums(ta.value);
      out.textContent = "";
      if (!v.length) { note.textContent = "Enter some numbers."; return; }
      for (const q of [50, 95, 99]) {
        const ok = L.percentileResolved(v.length, q);
        out.append(stat(`p${q}`, fmt(L.percentile(v, q), 2) + (ok ? "" : "  (= the max)"), ok));
      }
      out.append(stat("samples", String(v.length)), stat("max", fmt(Math.max(...v), 2)));
      note.textContent = "A percentile is resolved once about 1/(1 − q/100) samples stand behind it: 20 for p95, 100 for p99. With fewer, the top sample alone decides it, so it is the maximum. The default list is an illustrative input, not a measurement.";
    };
    ta.addEventListener("input", update);
    root.append(label("Latencies (any unit), separated by commas or spaces", ta), out, note);
    update();
  };
  mounts.queue = (root) => {
    const arr = el("input", { type: "text", value: "0, 1, 2, 3, 10" }), svc = number(2, { min: 0.01 });
    const lam = number(0.5, { min: 0.001 }), es = number(1, { min: 0.01 });
    const out = el("div"), pk = el("div", { class: "out" }), curve = el("div");
    const update = () => {
      const a = nums(arr.value).sort((x, y) => x - y);
      const r = L.lindley(a, +svc.value);
      out.textContent = "";
      out.append(table(["request", "arrival", "start", "wait", "finish"], a.map((x, i) => [String(i + 1), fmt(x), fmt(r.start[i]), fmt(r.wait[i]), fmt(r.finish[i])])));
      const rho = +lam.value * +es.value, w = L.pkWait(+lam.value, +es.value, (+es.value) ** 2);
      pk.textContent = "";
      pk.append(stat("utilization ρ = λ·E[S]", fmt(rho, 3), rho >= 1), stat("mean wait (constant service)", rho >= 1 ? "unbounded" : fmt(w, 3) + " s", true));
      curve.textContent = "";
      curve.append(table(["ρ", "mean wait ÷ service time"], [0.5, 0.7, 0.8, 0.9, 0.95, 0.99].map((r2) => [String(r2), fmt(L.pkWait(r2, 1, 1), 2)])));
    };
    root.append(el("div", { class: "controls" }, label("Arrival times", arr), label("Service time (each)", svc)), out,
      el("div", { class: "controls" }, label("Arrival rate λ (per second)", lam), label("Mean service time E[S] (s)", es)), pk,
      el("p", { class: "note", text: "Pollaczek–Khinchine for a constant service time: W = λ·E[S²] / (2(1 − ρ)). It is the long-run mean for Poisson arrivals; a short run from an empty queue sits below it. Note how it blows up as ρ → 1:" }), curve);
    root.querySelectorAll("input").forEach((c) => c.addEventListener("input", update));
    update();
  };

  /* ---------- 049: the decode step's budget ---------- */
  mounts.stepbudget = (root) => {
    const step = number(29.71, { min: 1 }), syncs = number(60, { min: 0 }), syncUs = number(190.3, { min: 0 }), ops = number(2339, { min: 0 }), issue = number(2.5366, { min: 0 });
    const bars = el("div", { class: "bars" }), out = el("div", { class: "out" });
    const update = () => {
      const r = L.stepBudget({ stepMs: +step.value, syncs: +syncs.value, syncUs: +syncUs.value, ops: +ops.value, issueUs: +issue.value });
      bars.textContent = "";
      bars.append(bar(`${fmt(+syncs.value, 0)} syncs`, r.syncShare, `${fmt(r.syncMs, 2)} ms · ${fmt(r.syncShare * 100, 1)}%`, "c"), bar(`${fmt(+ops.value, 0)} operators`, r.opShare, `${fmt(r.opMs, 2)} ms · ${fmt(r.opShare * 100, 1)}%`, "b"),
        bar("everything else", Math.max(0, r.restShare), `${fmt(r.rest, 2)} ms · ${fmt(r.restShare * 100, 1)}%`, "d"));
      out.textContent = "";
      out.append(stat("step without the syncs", fmt(r.withoutSyncs, 2) + " ms", true), stat("speed-up (upper bound)", fmt(r.speedup, 2) + "×", true), stat("memory floor (journal 047)", "2.35 ms"));
    };
    root.append(el("div", { class: "controls" }, label("Measured step (ms)", step), label("Syncs per step", syncs), label("One sync (µs)", syncUs), label("Leaf operators per step", ops), label("Issue one operator (µs)", issue)), bars, out,
      el("p", { class: "note", text: "Defaults are journal 049's measurements (our checkpoint, MPS, fp32). Each line is an estimate, count × cost; the lines need not add up. \"Speed-up\" assumes the syncs alone could go and nothing else changed: an upper bound, not a prediction." }));
    root.querySelectorAll("input").forEach((c) => c.addEventListener("input", update));
    update();
  };

  /* ---------- 050: padding, positions, masks ---------- */
  mounts.padding = (root) => {
    const lens = el("input", { type: "text", value: "3, 5, 9", "aria-label": "Prompt lengths" }), rowSel = select([["0", "row 1"]], "0");
    const grid = el("div"), mask = el("div"), note = el("p", { class: "note" });
    const update = () => {
      const lengths = nums(lens.value).map((n) => Math.max(1, Math.min(16, Math.floor(n)))).slice(0, 8);
      if (!lengths.length) return;
      const keep = Math.min(+rowSel.value, lengths.length - 1);
      rowSel.textContent = "";
      lengths.forEach((n, i) => rowSel.append(el("option", { value: i, text: `row ${i + 1} (${n} tokens)` })));
      rowSel.value = String(keep);
      const lay = L.paddingLayout(lengths);
      grid.textContent = "";
      grid.append(el("p", { class: "note", text: `Left-padded to W = ${lay.W}. Each real token shows its position, column − pad; padding is red.` }));
      const g = el("div", { class: "grid" });
      lengths.forEach((n, b) => g.append(el("div", { class: "gcells" }, el("span", { class: "gc", style: "min-width:52px;border:0;background:none", text: `row ${b + 1}` }), lay.positions[b].map((p) => el("span", { class: "cell " + (p === null ? "pad" : ""), text: p === null ? "pad" : String(p) })))));
      grid.append(g);
      const allowed = L.attentionAllowed(lengths, keep);
      mask.textContent = "";
      mask.append(el("p", { class: "note", text: `Row ${keep + 1}: may the query in this row (down) attend to the key in this column (across)? Causal AND not padding, except that every query may see itself.` }));
      const mg = el("div", { class: "grid" });
      allowed.forEach((r, i) => mg.append(el("div", { class: "gcells" }, el("span", { class: "gc", style: "min-width:34px;border:0;background:none", text: "q" + i }), r.map((a, j) => el("span", { class: "cell " + (a ? "ok" : lay.valid[keep][j] ? "no" : "pad") + (i === j ? " q" : ""), text: a ? "✓" : "·" })))));
      mask.append(mg);
      note.textContent = "A left-padded batch needs only the mask: RoPE and ALiBi use position differences, so shifting a whole row by its pad count changes nothing. Per-row positions matter when rows of different true length decode in the same step.";
    };
    root.append(el("div", { class: "controls" }, label("Prompt lengths (up to 8 rows, 16 tokens)", lens), label("Show the mask of", rowSel)), grid, mask, note);
    lens.addEventListener("input", update);
    rowSel.addEventListener("input", update);
    update();
  };

  /* ---------- 051: experts read ---------- */
  mounts.experts = (root) => {
    const N = number(8, { min: 2 }), k = number(2, { min: 1 }), real = number(1, { min: 1 }), pads = number(7, { min: 0 });
    const out = el("div", { class: "out" }), tbl = el("div");
    const update = () => {
      const n = Math.floor(+N.value), kk = Math.min(Math.floor(+k.value), n), r = Math.floor(+real.value), p = Math.floor(+pads.value);
      const without = L.expectedExperts(n, kk, r + p), withMask = L.expectedExperts(n, kk, r);
      out.textContent = "";
      out.append(stat("experts read, padded, no mask", `${fmt(without, 2)} of ${n}`, true), stat("with the mask", `${fmt(withMask, 2)} of ${n}`), stat("expert bytes read", fmt(without / withMask, 2) + "× more"));
      tbl.textContent = "";
      tbl.append(table(["real tokens", "pads", "experts read (no mask)", "with mask"], [0, 1, 3, 7, 20, 63].map((q) => [String(r), String(q), fmt(L.expectedExperts(n, kk, r + q), 2), fmt(withMask, 2)])));
    };
    root.append(el("div", { class: "controls" }, label("Routed experts N", N), label("Top-k", k), label("Real tokens", real), label("Pad tokens", pads)), out, tbl,
      el("p", { class: "note", text: "Expected distinct experts = N(1 − (1 − k/N)^T) when T tokens each pick k of N uniformly. With the journal's N = 8, k = 2, one real token and 7 or 20 pads, T = 8 or 21 gives about 7.2 or 8 experts. This is an estimate of the scale under an assumption, not a measurement of any checkpoint." }));
    root.querySelectorAll("input").forEach((c) => c.addEventListener("input", update));
    update();
  };

  /* ---------- 052: floor against host time ---------- */
  mounts.regime = (root) => {
    const gb = number(0.5, { min: 0.01, step: 0.01 }), host = number(24.7, { min: 0.1 }), bw = number(218, { min: 1 });
    const bars = el("div", { class: "bars" }), out = el("div", { class: "out" });
    const preset = (n, g, h) => el("button", { class: "alt", type: "button", text: n, onclick: () => { gb.value = g; host.value = h; update(); } });
    const update = () => {
      const floor = (+gb.value * 1e9) / (+bw.value * 1e9) * 1000;
      const step = Math.max(floor, +host.value), top = Math.max(floor, +host.value);
      bars.textContent = "";
      bars.append(bar("memory floor", floor / top, fmt(floor, 2) + " ms"), bar("host time", +host.value / top, fmt(+host.value, 2) + " ms", "c"));
      out.textContent = "";
      out.append(stat("step ≈ max(floor, host)", fmt(step, 2) + " ms", true), stat("set by", floor >= +host.value ? "the memory floor" : "the host", true), stat("weights where they cross", fmt((+host.value / 1000) * +bw.value, 2) + " GB"), stat("step ÷ floor", fmt(step / floor, 2) + "×"));
    };
    root.append(el("div", { class: "row-btns" }, preset("Our 300M MoE (top-2 experts)", 0.5, 24.7), preset("Qwen3-1.7B", 6.88, 5.4)),
      el("div", { class: "controls" }, label("Weight bytes read per step (GB)", gb), label("Host time to issue the step (ms)", host), label("Bandwidth (GB/s)", bw)), bars, out,
      el("p", { class: "note", text: "A model, not a measurement: step ≈ max(floor, host). Presets use journal 052's figures (our MoE: floor 2.3 ms, host finished issuing after 98% of a 25.25 ms step; Qwen3: 6.88 GB of weights, the host needs about 5.4 ms). On Qwen3 the model predicts 31.6 ms against a measured 40.91: it shows which side to attack, not the exact step." }));
    root.querySelectorAll("input").forEach((c) => c.addEventListener("input", update));
    update();
  };

  /* ---------- 053: padding waste ---------- */
  mounts.waste = (root) => {
    const lens = el("input", { type: "text", value: "81, 85, 37, 65" }), n = number(32, { min: 1 });
    const out = el("div", { class: "out" }), bars = el("div", { class: "bars" });
    const update = () => {
      const lengths = nums(lens.value).map((x) => Math.max(1, Math.floor(x)));
      if (!lengths.length) return;
      const r = L.slotWaste(lengths, Math.max(1, Math.floor(+n.value)));
      out.textContent = "";
      out.append(stat("padded width W", String(r.W)), stat("mean prompt length", fmt(r.mean, 2)), stat("slots computed", fmt(r.computed, 0)), stat("slots that are padding", fmt(r.padded, 0), true), stat("waste fraction", fmt(r.fraction * 100, 2) + "%", true),
        stat("(W − mean) ÷ (W + N − 1)", fmt(r.formula * 100, 2) + "%"));
      bars.textContent = "";
      bars.append(bar("real slots", r.real / r.computed, fmt(r.real, 0)), bar("padding", r.padded / r.computed, fmt(r.padded, 0), "c"));
    };
    root.append(el("div", { class: "controls" }, label("Prompt lengths (tokens)", lens), label("New tokens per request N", n)), out, bars,
      el("p", { class: "note", text: "Static batching: B prompts left-padded to W, then N tokens each: B·(W + N − 1) slots computed, B·(W − mean) of them padding. The default is journal 053's ragged batch of four. The count equals what generate_batch reports (tested)." }));
    root.querySelectorAll("input").forEach((c) => c.addEventListener("input", update));
    update();
  };

  /* ---------- 054: the paged cache ---------- */
  mounts.paged = (root) => {
    const bs = select([1, 2, 4, 8, 16, 32, 64, 128].map((b) => [String(b), `${b} tokens`]), "16");
    const src = select([["seeded", "the 64 sequences of journal 054"], ["custom", "my own lengths"]], "seeded");
    const custom = el("input", { type: "text", value: "12, 40, 40, 7, 100, 3", style: "display:none" });
    const out = el("div", { class: "out" }), vis = el("div"), bars = el("div", { class: "bars" });
    const update = () => {
      custom.style.display = src.value === "custom" ? "" : "none";
      const lengths = src.value === "seeded" ? P.paged.lengths : nums(custom.value).map((x) => Math.max(1, Math.floor(x)));
      if (!lengths.length) return;
      const b = +bs.value, maxSeq = src.value === "seeded" ? P.paged.maxSeqLen : Math.max(256, ...lengths);
      const u = L.pagedUsage(lengths, b, maxSeq);
      const per = P.models.ours.nLayers * P.models.ours.kvElemsPerTokenLayer * 4;
      out.textContent = "";
      out.append(stat("live tokens", fmt(u.live, 0)), stat(`paged, b = ${b}`, `${fmt(u.paged, 0)} slots · ${fmt(u.paged / u.live, 3)}×`, true), stat("pad to the longest", `${fmt(u.padToLongest / u.live, 2)}×`), stat(`reserve ${maxSeq} each`, `${fmt(u.reserveMax / u.live, 2)}×`),
        stat("waste per sequence", `${fmt(u.wasteSlots / lengths.length, 2)} (avg b−1 ÷ 2 = ${fmt((b - 1) / 2, 1)})`), stat("most it can ever waste", `${b - 1} per sequence`));
      bars.textContent = "";
      const top = Math.max(u.reserveMax, u.padToLongest, u.paged);
      bars.append(bar("paged", u.paged / top, bytes(u.paged * per)), bar("pad to the longest", u.padToLongest / top, bytes(u.padToLongest * per), "c"), bar(`reserve ${maxSeq} each`, u.reserveMax / top, bytes(u.reserveMax * per), "d"), bar("live", u.live / top, bytes(u.live * per), "b"));
      vis.textContent = "";
      vis.append(el("p", { class: "note", text: `The first ${Math.min(10, lengths.length)} sequences as blocks of ${b}: blue = tokens, red = free slots in the last block (our model's KV: ${fmt(per, 0)} bytes per token, fp32).` }));
      const g = el("div", { class: "grid" });
      lengths.slice(0, 10).forEach((n, i) => {
        const full = Math.floor(n / b), rem = n % b;
        const cells = [];
        for (let k = 0; k < Math.min(full, 40); k++) cells.push(el("span", { class: "cell used", text: String(b) }));
        if (rem) cells.push(el("span", { class: "cell free", text: `${rem}/${b}` }));
        g.append(el("div", { class: "gcells" }, el("span", { class: "gc", style: "min-width:64px;border:0;background:none", text: `${n} tok` }), cells));
      });
      vis.append(g);
    };
    root.append(el("div", { class: "controls" }, label("Block size b", bs), label("Sequences", src), label("Lengths (custom)", custom)), out, bars, vis,
      el("p", { class: "note", text: "Exact arithmetic (tested against the real BlockPool and BlockTable): a sequence of n tokens holds ⌈n/b⌉ blocks. Time is a separate matter: the gather costs 2–8% per decode step (measured, below)." }));
    root.querySelectorAll("input,select").forEach((c) => c.addEventListener("input", update));
    update();
  };

  /* ---------- 055: static against continuous ---------- */
  mounts.scheduler = (root) => {
    const ta = el("textarea", { "aria-label": "Requests" }, "0, 6\n0, 2\n1, 2"), slots = number(2, { min: 1, max: 6, step: 1 });
    const out = el("div"), tbl = el("div");
    const gantt = (title, rows, T) => {
      const g = el("div", { class: "gantt" }, el("p", { class: "note", text: title }));
      rows.forEach((r) => g.append(el("div", { class: "grow" }, el("span", { text: r.name }), el("div", { class: "gcells" }, Array.from({ length: T }, (_, t) => el("span", { class: "gc " + (r.cells[t] || ""), text: r.cells[t] === "pre" ? "P" : r.cells[t] === "on" ? "·" : r.cells[t] === "idle" ? "×" : r.cells[t] === "wait" ? "…" : "" }))))));
      return g;
    };
    const update = () => {
      const reqs = ta.value.split("\n").map((l) => nums(l)).filter((a) => a.length >= 2).map(([arrive, tokens]) => ({ arrive: Math.max(0, Math.floor(arrive)), tokens: Math.max(1, Math.floor(tokens)) })).slice(0, 8);
      if (!reqs.length) return;
      const S = Math.max(1, Math.floor(+slots.value));
      const c = L.simulateContinuous(reqs, S), s = L.simulateStatic(reqs, S);
      const T = Math.max(...c.requests.map((r) => r.times[r.times.length - 1] + 1), ...s.requests.map((r) => r.finish));
      const names = reqs.map((_, i) => String.fromCharCode(65 + i));
      const crow = c.requests.map((r) => { const cells = []; for (let t = r.arrive; t < r.times[0]; t++) cells[t] = "wait"; r.times.forEach((t, k) => (cells[t] = k === 0 ? "pre" : "on")); return { name: `${names[r.id]} (${r.tokens} tok)`, cells }; });
      const srow = s.requests.map((r) => { const cells = []; for (let t = r.arrive; t < r.first; t++) cells[t] = "wait"; for (let t = r.first; t < r.finish; t++) cells[t] = t < r.first + r.tokens ? (t === r.first ? "pre" : "on") : "idle"; return { name: `${names[r.id]} (${r.tokens} tok)`, cells }; });
      out.textContent = "";
      out.append(gantt("Continuous batching: the batch is re-formed every iteration (… waiting · P prefill and first token · · decode)", crow, T), gantt("Static batching: a batch runs until its slowest row finishes (× = a finished row's idle slot)", srow, T),
        el("div", { class: "legend" }, el("span", {}, el("i", { style: "background:var(--held)" }), "waiting"), el("span", {}, el("i", { style: "background:var(--ok-bg)" }), "prefill + first token"), el("span", {}, el("i", { style: "background:var(--blue-bg)" }), "decode"), el("span", {}, el("i", { style: "background:var(--bad-bg)" }), "idle slot")));
      tbl.textContent = "";
      tbl.append(table(["request", "arrives", "tokens", "TTFT continuous", "TTFT static", "returned (continuous)", "returned (static)"], c.requests.map((r, i) => [names[i], String(r.arrive), String(r.tokens), fmt(r.ttft), fmt(s.requests[i].ttft), fmt(r.finish), fmt(s.requests[i].finish)])));
    };
    root.append(el("div", { class: "controls", style: "grid-template-columns:2fr 1fr" }, label("Requests: arrival time, new tokens (one per line, up to 8)", ta), label("Slots", slots)), out, tbl,
      el("p", { class: "note", text: "Time is in iterations: iteration k starts at t = k − 1; a request arriving at t joins from iteration t + 1 if a slot is free (a slot freed in iteration k is reusable from k + 1). Token times are the start of the iteration that made them, as in math doc 055. The continuous timeline is tested against the real engine; the static one is the definition (a batch runs to its slowest row and returns everything at its end)." }));
    ta.addEventListener("input", update);
    slots.addEventListener("input", update);
    update();
  };

  /* ---------- 056: chunked prefill ---------- */
  mounts.chunk = (root) => {
    const preset = select([["ours", "our 300M MoE (a = 51.9, b = 0.307, normal gap 45 ms)"], ["qwen3", "Qwen3-1.7B (a = 33.3, b = 0.818, normal gap 46.9 ms)"], ["custom", "my own"]], "ours");
    const a = number(51.9), b = number(0.307), gap = number(45), Pn = number(224, { min: 2 }), chunk = number(64, { min: 0 }), D = number(6, { min: 0 }), budget = number(256, { min: 1 });
    const out = el("div", { class: "out" }), tbl = el("div"), err = el("p", { class: "note" });
    const consts = { ours: [51.9, 0.307, 45], qwen3: [33.3, 0.818, 46.9] };
    const update = () => {
      if (preset.value !== "custom") [a.value, b.value, gap.value] = consts[preset.value];
      const c = Math.floor(+chunk.value) > 0 ? Math.floor(+chunk.value) : null, d = Math.floor(+D.value), B = Math.floor(+budget.value), PP = Math.floor(+Pn.value);
      err.textContent = "";
      tbl.textContent = "";
      out.textContent = "";
      if (c !== null && c > B) { err.textContent = "The chunk size cannot exceed the token budget (the engine rejects it)."; return; }
      if (B - d < 1) { err.textContent = "The decode rows alone fill the budget: no room for the prompt."; return; }
      const plan = L.chunkPlan(PP, c, d, B);
      const rows = plan.map((r, i) => {
        const cost = r.prefill > 0 ? L.iterationCost(+a.value, +b.value, r.prefill) : 0;
        return [String(i + 1), String(r.prefill), String(r.decode), fmt(+gap.value + cost, 1) + " ms"];
      });
      const gaps = plan.map((r) => +gap.value + (r.prefill > 0 ? L.iterationCost(+a.value, +b.value, r.prefill) : 0));
      const whole = +gap.value + L.iterationCost(+a.value, +b.value, PP);
      const first = gaps.reduce((x, y) => x + y, 0);
      out.append(stat("iterations to finish the prompt", String(plan.length)), stat("longest gap a decoder sees", fmt(Math.max(...gaps), 1) + " ms", true), stat("…with no chunking", fmt(whole, 1) + " ms"),
        stat("long prompt's first token (model)", fmt(first, 0) + " ms", true), stat("fixed-cost share of a chunk iteration", c ? fmt((+a.value / (+a.value + +b.value * c)) * 100, 0) + "%" : "n/a"));
      tbl.append(table(["iteration", "prompt tokens computed", "decode rows", "gap a decoder sees (model)"], rows));
    };
    root.append(el("div", { class: "controls" }, label("Cost constants", preset), label("Fixed cost a (ms)", a), label("Per token b (ms)", b), label("Normal decode gap (ms)", gap)),
      el("div", { class: "controls" }, label("Long prompt (tokens)", Pn), label("Chunk size (0 = off)", chunk), label("Requests decoding D", D), label("Token budget per iteration", budget)), err, out, tbl,
      el("p", { class: "note", text: "The plan (how many prompt tokens each iteration gets) is tested against the real scheduler; the times are journal 056's cost model, a + b·m per iteration, fitted on two points. It predicted the stall within 6% for the whole prompt and under-predicted it by up to 18% at small chunks on our model (cause not found). A request with one uncomputed token is a decode row, so a final single-token remainder counts as decode." }));
    root.querySelectorAll("input,select").forEach((x) => x.addEventListener("input", update));
    update();
  };

  /* ---------- 057: prefix caching ---------- */
  mounts.prefix = (root) => {
    const first = el("textarea", { "aria-label": "Cached prompt" }, "You are a helpful assistant . Answer briefly and cite the journal . User : what is a KV cache ?");
    const second = el("textarea", { "aria-label": "New prompt" }, "You are a helpful assistant . Answer briefly and cite the journal . User : why is decode memory bound ?");
    const bs = select([["2", "2 tokens"], ["4", "4 tokens"], ["8", "8 tokens"]], "4");
    const out = el("div", { class: "out" }), chips = el("div");
    const sh = number(29, { min: 1 }), shared = number(160, { min: 0 }), plen = number(192, { min: 2 }), pbs = select([["8", "8"], ["16", "16"], ["32", "32"]], "16");
    const sOut = el("div", { class: "out" });
    const upd1 = () => {
      const A = first.value.trim().split(/\s+/), B = second.value.trim().split(/\s+/), b = +bs.value;
      const h = L.prefixHitBlocks(A, B, b);
      out.textContent = "";
      out.append(stat("blocks reused", String(h), true), stat("tokens not recomputed", String(h * b)), stat("tokens still to compute", String(B.length - h * b)), stat("cap on hits", `${Math.floor((B.length - 1) / b)} blocks (one token is always computed)`));
      chips.textContent = "";
      chips.append(el("p", { class: "note", text: "The new prompt's full blocks (green = a verified hit, red = differs from the cached prompt's block, grey = not a full block):" }));
      const g = el("div", { class: "grid" }), cells = el("div", { class: "gcells" });
      const nb = Math.floor(B.length / b);
      let missed = false;
      for (let i = 0; i < nb; i++) {
        const hit = i < h;
        const same = !missed && A.slice(i * b, (i + 1) * b).join(" ") === B.slice(i * b, (i + 1) * b).join(" ");
        if (!hit) missed = true;
        cells.append(el("span", { class: "cell " + (hit ? "hit" : same ? "hold" : "free"), style: "min-width:auto;padding:0 8px;height:30px", title: B.slice(i * b, (i + 1) * b).join(" "), text: B.slice(i * b, (i + 1) * b).join(" ") }));
      }
      if (B.length % b) cells.append(el("span", { class: "cell", style: "min-width:auto;padding:0 8px;height:30px", text: B.slice(nb * b).join(" ") + " (partial)" }));
      g.append(cells);
      chips.append(g, el("p", { class: "note", text: "A block that is identical but follows a block that differed is not a hit (amber): a block's key includes its parent. The chain stops at the first difference." }));
    };
    const upd2 = () => {
      const r = L.prefixSavings(Math.floor(+sh.value), Math.floor(+shared.value), Math.floor(+plen.value), +pbs.value);
      sOut.textContent = "";
      sOut.append(stat("blocks each later sharer reuses", String(r.hitBlocks)), stat("tokens saved per later sharer", String(r.hitTokens)), stat("total prefill tokens saved", fmt(r.saved, 0), true), stat("of all prefill tokens", `${fmt(r.fraction * 100, 1)}%`, true));
    };
    const quick = (name, s) => el("button", { class: "alt", type: "button", text: name, onclick: () => { sh.value = s; upd2(); } });
    root.append(el("div", { class: "controls", style: "grid-template-columns:1fr 1fr" }, label("Cached prompt (tokens = words)", first), label("New prompt", second)), el("div", { class: "controls" }, label("Block size", bs)), out, chips,
      el("h3", { text: "What sharing saves", style: "margin-top:10px" }),
      el("div", { class: "controls" }, label("Requests sharing a prefix (s)", sh), label("Shared tokens S", shared), label("Prompt length L", plen), label("Block size", pbs)), el("div", { class: "row-btns" }, quick("journal 057, 0.5 shared (29 sharers)", 29), quick("0.9 shared (56 sharers)", 56)), sOut,
      el("p", { class: "note", text: "Saved = (s − 1) × whole shared blocks × block size, with the cap that leaves one token to compute. With the journal's 192-token prompts, 160-token prefix and 16-token blocks, 29 and 56 sharers save 4,480 and 8,800 of 11,520 tokens: the measured totals (7,040 and 2,720) equal this to the token. The first request computes the prefix; every later one hits it. Tested against the real cache." }));
    first.addEventListener("input", upd1);
    second.addEventListener("input", upd1);
    bs.addEventListener("input", upd1);
    root.querySelectorAll(".controls input,.controls select").forEach((x) => x.addEventListener("input", upd2));
    upd1();
    upd2();
  };

  /* ---------- 058: inverse-CDF sampling ---------- */
  mounts.draw = (root) => {
    const probs = el("input", { type: "text", value: "0.5, 0, 0.25, 0.25" }), u = el("input", { type: "range", min: 0, max: 0.999, step: 0.001, value: 0.6 });
    const out = el("div", { class: "out" }), strip = el("div");
    const update = () => {
      const p = nums(probs.value).filter((x) => x >= 0);
      if (!p.length || p.every((x) => x === 0)) return;
      const r = L.drawFromCdf(p, +u.value);
      out.textContent = "";
      out.append(stat("u", fmt(+u.value, 3)), stat("u × total", fmt(r.target, 3)), stat("id drawn", String(r.id), true), stat("its probability", fmt(p[r.id] / r.total, 3)));
      strip.textContent = "";
      const track = el("div", { class: "track", style: "height:34px;display:flex;position:relative;background:var(--well);border-radius:4px;overflow:hidden" });
      p.forEach((x, i) => { if (x > 0) track.append(el("div", { style: `width:${(x / r.total) * 100}%;background:${i === r.id ? "var(--accent)" : "var(--blue-bg)"};color:${i === r.id ? "#fff" : "var(--ink)"};display:grid;place-items:center;font:600 12px var(--mono);border-right:1px solid var(--white)`, text: `id ${i}` })); });
      track.append(el("div", { style: `position:absolute;left:${(+u.value) * 100}%;top:0;bottom:0;width:2px;background:var(--bad)` }));
      strip.append(track, el("p", { class: "note", text: "Each id owns an interval of the line as wide as its probability (an id with probability 0 owns none). The red line is u; the id whose interval it falls in is drawn. One uniform number, one token." }));
    };
    root.append(el("div", { class: "controls" }, label("Probabilities (they are normalised)", probs), label("The uniform number u", u)), out, strip);
    root.querySelectorAll("input").forEach((x) => x.addEventListener("input", update));
    update();
  };

  /* ---------- 059: speculative decoding ---------- */
  mounts.spec = (root) => {
    const model = select(Object.keys(P.models).map((k) => [k, P.models[k].label]), "ours");
    const alpha = el("input", { type: "range", min: 0, max: 1, step: 0.01, value: 0.6 });
    const k = number(4, { min: 1, max: 8, step: 1 }), batch = number(1, { min: 1, step: 1 }), context = number(96, { min: 8, step: 1 });
    const dtype = select([["4", "fp32 (4 B)"], ["2", "bf16 (2 B)"]], "4");
    const bw = number((P.hardware.bw / 1e9).toFixed(1), { min: 1 }), peak = number((P.hardware.peak / 1e12).toFixed(2), { min: 0.01 });
    const out = el("div", { class: "out" }), tbl = el("div"), note = el("p", { class: "note" });
    const update = () => {
      const m = P.models[model.value];
      const a = +alpha.value, kk = Math.max(1, Math.floor(+k.value)), B = Math.max(1, Math.floor(+batch.value));
      const o = { k: kk, context: +context.value, dtypeBytes: +dtype.value, bw: +bw.value * 1e9, peak: +peak.value * 1e12 };
      const r = L.speculationCost(m, { ...o, batch: B });
      const e = L.expectedTokensPerForward(a, kk), speedup = e / r.c;
      out.textContent = "";
      out.append(stat(`α = ${fmt(a, 2)}: tokens per forward`, fmt(e, 3)), stat("a verify costs", fmt(r.c, 3) + " × a decode step"), stat("speedup = tokens ÷ cost", fmt(speedup, 3) + "×", true),
        stat("break-even acceptance α*", fmt(L.breakEvenAlpha(r.c, kk), 3)), stat("the verify is", r.verify.bound + "-bound"),
        stat("experts touched per layer", m.nRouted ? `${fmt(r.decode.touched, 2)} → ${fmt(r.verify.touched, 2)} of ${m.nRouted}` : "dense: all, always"));
      const rows = [1, 2, 4, 8, 16, 32, 64, 128, 256].map((b) => {
        const c = L.speculationCost(m, { ...o, batch: b });
        return [String(b), String(b * (kk + 1)), fmt(c.c, 3), c.verify.bound, fmt(e / c.c, 3) + "×", fmt(L.breakEvenAlpha(c.c, kk), 3)];
      });
      tbl.textContent = "";
      tbl.append(table(["batch", "tokens in the verify", "cost vs decode", "verify is", `speedup at α = ${fmt(a, 2)}`, "break-even α*"], rows));
      note.textContent = "Roofline arithmetic, not a measurement: a floor, with experts touched assumed uniform. This laptop's own steps sit well above their floors (step 5), so the measured table below is flatter than this one.";
    };
    root.append(el("div", { class: "controls" }, label("Model", model), label("Acceptance α (each guess, independent)", alpha), label("Draft length k", k), label("Batch", batch), label("Context (tokens)", context), label("Weights", dtype),
      label("Bandwidth GB/s", bw), label("Peak TFLOP/s", peak)), out, tbl, note);
    root.querySelectorAll("input,select").forEach((c) => c.addEventListener("input", update));
    update();
  };

  /* ---------- 061: quantization ---------- */
  mounts.quant = (root) => {
    const vals = el("input", { type: "text", value: "0.9, -1.0, 0.3, 0.55", spellcheck: "false", autocomplete: "off" });
    const bits = select([["8", "int8 (q_max 127)"], ["4", "int4 (q_max 7)"]], "4");
    const group = select([["32", "group 32"], ["64", "group 64"], ["128", "group 128"], ["pc", "one scale per output channel"]], "64");
    const inF = number(768, { min: 2, step: 2 });
    const err = el("p", { class: "status", style: "color:var(--bad)" }), out = el("div", { class: "out" }), tbl = el("div"), cost = el("div"), note = el("p", { class: "note" });
    const update = () => {
      err.textContent = "";
      const v = vals.value.split(",").map((x) => x.trim()).filter(Boolean).map(Number);
      if (!v.length || v.some((x) => !Number.isFinite(x)) || v.length > 64) { err.textContent = "Give between 1 and 64 numbers separated by commas."; return; }
      const b = +bits.value, q = L.quantizeGroup(v, b);
      out.textContent = "";
      out.append(stat("scale = max|w| ÷ q_max", fmt(q.scale, 6)), stat("half a step (the error bound)", fmt(q.bound, 6)), stat("largest error", fmt(Math.max(...q.errors), 6), true),
        stat("error ≤ bound?", q.errors.every((e) => e <= q.bound * (1 + 1e-9) + 1e-12) ? "yes, for every weight" : "NO"));
      tbl.textContent = "";
      tbl.append(table(["w", "w ÷ scale", "code", "code × scale", "|error|"], v.map((x, i) => [fmt(x, 4), fmt(x / q.scale, 4), String(q.codes[i]), fmt(q.back[i], 6), fmt(q.errors[i], 6)])));
      const n = Math.max(2, Math.floor(+inF.value)), g = group.value === "pc" ? null : +group.value;
      const bi = L.bytesPerWeight(b, g, n, 2), mv = L.dequantizeThenMatmulBytes(bi);
      cost.textContent = "";
      cost.append(table(["format", "bytes per weight", "vs fp32", "vs bf16"], [
        ["fp32", "4", "1×", "0.5×"], ["bf16", "2", "2×", "1×"],
        [`int${b}, ${g === null ? "per channel" : "group " + g}`, fmt(bi, 4), fmt(4 / bi, 2) + "× smaller", fmt(2 / bi, 2) + "× smaller"]]));
      note.textContent = `If decode is bandwidth-bound, a kernel that reads only the stored bytes could run up to ${fmt(4 / bi, 2)}× faster than fp32. Dequantize-then-matmul moves ${fmt(mv, 3)} bytes per weight instead (read the codes, write a full fp32 weight, read it again), so it runs at about ${fmt(4 / mv, 2)}× the fp32 speed: smaller, not faster. Arithmetic, not a measurement; the measured table below shows what this laptop did.`;
    };
    root.append(el("div", { class: "controls" }, label("Weights of one group (comma separated)", vals), label("Format", bits), label("Group size", group), label("in_features of the layer (for per-channel)", inF)), err, out, tbl, cost, note);
    root.querySelectorAll("input,select").forEach((c) => c.addEventListener("input", update));
    update();
  };

  /* ---------- 062: MoE at inference ---------- */
  mounts.moebytes = (root) => {
    const moe = Object.keys(P.models).filter((k) => P.models[k].nRouted > 0);
    const model = select(moe.map((k) => [k, P.models[k].label]), moe[0]);
    const T = number(8, { min: 1, max: 4096, step: 1 });
    const dtype = select([["4", "fp32 (4 B)"], ["2", "bf16 (2 B)"]], "4");
    const G = select([["2", "2 devices"], ["4", "4 devices"], ["8", "8 devices"]], "4");
    const out = el("div", { class: "out" }), tbl = el("div"), note = el("p", { class: "note" });
    const update = () => {
      const m = P.models[model.value], t = Math.max(1, Math.floor(+T.value)), db = +dtype.value, g = +G.value;
      const r = L.moeStepBytes(m, t, db);
      out.textContent = "";
      out.append(stat(`experts touched per layer (of ${m.nRouted})`, fmt(r.touched, 2)), stat("weight bytes one step reads", fmt(r.moe / 1e6, 1) + " MB"),
        stat("a dense model with the same active parameters reads", fmt(r.denseEqual / 1e6, 1) + " MB"), stat("so the MoE reads", fmt(r.ratio, 2) + "×", true));
      const rows = [1, 2, 4, 8, 16, 32, 64, 128].map((b) => {
        const x = L.moeStepBytes(m, b, db);
        return [String(b), fmt(x.touched, 2), fmt(x.moe / 1e6, 1), fmt(x.ratio, 2) + "×"];
      });
      tbl.textContent = "";
      tbl.append(table(["tokens in the step", "experts touched per layer", "MB read", "× a dense model of equal active size"], rows));
      const s = m.nRouted % g === 0 ? L.tokenStraggler(m.nRouted, m.topK, g) : null;
      note.textContent = `Uniform routing, an estimate (math doc 062 Parts 1–2); the measured curve on our checkpoint is within 4% of it. ` +
        (s === null ? `${g} devices do not divide ${m.nRouted} experts.` : `Expert-parallel, ONE token per step over ${g} devices (experts placed contiguously, weight-bandwidth-bound): the busiest device reads ${fmt(s, 2)}× what an even spread would. ESTIMATED: arithmetic, not a multi-device run.`);
    };
    root.append(el("div", { class: "controls" }, label("Model", model), label("Tokens in the decode step (batch)", T), label("Weights", dtype), label("Expert-parallel group", G)), out, tbl, note);
    root.querySelectorAll("input,select").forEach((c) => c.addEventListener("input", update));
    update();
  };

  /* ---------- 063: the serving surface ---------- */
  mounts.servehist = (root) => {
    const grid = select([["ttft", "TTFT grid (12 edges, 5 ms to 30 s)"], ["tpot", "TPOT grid (10 edges, 1 ms to 1 s)"], ["e2e", "End-to-end grid (13 edges, 10 ms to 120 s)"]], "ttft");
    const ta = el("textarea", { "aria-label": "Observations" }, "0.03, 0.08, 0.12, 0.20, 0.40, 0.90, 1.50, 3.00");
    const out = el("div", { class: "out" }), tbl = el("div"), note = el("p", { class: "note" });
    const update = () => {
      const edges = L.histogramGrid(grid.value), v = nums(ta.value).filter((x) => x >= 0);
      out.textContent = ""; tbl.textContent = "";
      if (!v.length) { note.textContent = "Enter some durations in seconds."; return; }
      const counts = L.histogramCounts(v, edges);
      tbl.append(table(["le (seconds)", "cumulative count"], edges.map((e, i) => [String(e), String(counts[i])]).concat([["+Inf", String(counts[counts.length - 1])]])));
      for (const q of [0.5, 0.9, 0.99]) {
        const est = L.histogramQuantile(counts, edges, q);
        out.append(stat(`p${q * 100} read from the buckets`, fmt(est, 3) + " s", true), stat(`p${q * 100} exact`, fmt(L.percentile(v, q * 100), 3) + " s"));
      }
      out.append(stat("widest ratio between edges", fmt(L.widestRatio(edges), 2) + "×"));
      note.textContent = "Cumulative: a bucket counts every observation less than or equal to its edge. The quantile is found by interpolating inside the bucket its rank falls in, so it is wrong by at most that bucket's width " +
        "(a ratio of at most the grid's widest, above). The exact figure here uses the in-between convention of the percentiles lesson (048), which can differ from the bucket rule on a handful of values. The default list is the worked example of math doc 063, not a measurement.";
    };
    ta.addEventListener("input", update); grid.addEventListener("input", update);
    root.append(label("Grid", grid), label("Observations (seconds), separated by commas or spaces", ta), out, tbl, note);
    update();
  };

  /* ---------- 064: capacity and faults ---------- */
  mounts.capacity = (root) => {
    const curve = el("textarea", { "aria-label": "Latency curve", rows: 7 },
      "0.623, 0.423, 0.0867\n1.246, 0.538, 0.0893\n2.492, 2.723, 0.1273\n3.740, 4.965, 0.1200\n4.980, 9.820, 0.1043\n6.230, 15.895, 0.1190");
    const sloT = number(2.0, { min: 0, step: 0.1 }), sloP = number(0.12, { min: 0, step: 0.01 });
    const users = number(3000, { min: 1 }), think = number(20, { min: 0 }), resp = number(3.062, { min: 0.001, step: 0.1 });
    const cap = number(0.7, { min: 0.05, max: 1, step: 0.05 }), spare = number(1, { min: 0, step: 1 });
    const out = el("div", { class: "out" }), note = el("p", { class: "note" });
    const update = () => {
      out.textContent = "";
      const pts = curve.value.split("\n").map(nums).filter((r) => r.length >= 3).map(([rps, ttft, tpot]) => ({ rps, ttft, tpot, rejected: 0 }));
      if (pts.length < 2 || pts.some((q, i) => i && q.rps <= pts[i - 1].rps)) { note.textContent = "Give at least two lines of: offered rate, p99 TTFT, p99 TPOT, with the rate increasing."; return; }
      const s = L.capacitySustainable(pts, { ttft: Number(sloT.value), tpot: Number(sloP.value) });
      if (s.status === "no_point_inside") {
        out.append(stat("sustainable rate", "none: refused", true));
        note.textContent = "Even the lowest measured rate breaks the SLO, so any rate would be extrapolation downward. Measure lower rates or relax the SLO.";
        return;
      }
      const lam = L.usersToRps(Number(users.value), Number(think.value), Number(resp.value));
      const r = L.capacityReplicas(lam, s.rate, Number(cap.value), Number(spare.value));
      out.append(stat("sustainable rate", fmt(s.rate, 4) + " req/s", true), stat("SLO broken at", s.upper === null ? "never (knee not reached)" : fmt(s.upper, 4) + " req/s"),
        stat("target", fmt(lam, 2) + " req/s"), stat("per replica", fmt(r.perReplica, 4) + " req/s"), stat("replicas (estimated)", String(r.total), true));
      note.textContent = "The sustainable rate is the last point of the unbroken run inside the SLO; the knee between it and the first point outside is not interpolated. " +
        "target = users / (think + response); replicas = ceil(target / (cap x sustainable)) + spare. Response time is the mean end-to-end time at the operating point: type the one measured at that row. " +
        "The default curve is the measured one of journal 064 (one loaded laptop, MPS, 300M); it says nothing about a GPU.";
    };
    for (const e of [curve, sloT, sloP, users, think, resp, cap, spare]) e.addEventListener("input", update);
    root.append(label("Curve: offered req/s, p99 TTFT (s), p99 TPOT (s), one point per line", curve), label("SLO: p99 TTFT (s)", sloT), label("SLO: p99 TPOT (s)", sloP),
      label("Users", users), label("Think time (s)", think), label("Response time at the operating point (s)", resp), label("Utilisation cap", cap), label("Spare replicas", spare), out, note);
    update();
  };

  /* ---------- mount ---------- */
  document.querySelectorAll("[data-widget]").forEach((root) => {
    const build = mounts[root.dataset.widget];
    if (!build) return;
    root.append(el("h3", { text: root.dataset.title || root.dataset.widget }));
    build(root);
  });
})();
