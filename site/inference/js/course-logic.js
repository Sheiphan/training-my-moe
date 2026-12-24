/* The arithmetic of the inference course, with no DOM, so Node can run it.
 *
 * Every function here is a port of something the Python code (or a math doc's hand derivation) does, and
 * tests/test_site_inference.py replays the real Python on many cases through Node and compares. The pages never type a
 * result in: a number on a lesson page is either computed by this file or a labelled MEASURED figure from a journal.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.CourseLogic = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  /* ---------- 047: the KV budget and the decode roofline (qwenmoe/infer/budget.py) ---------- */

  /** Summary numbers of one model, from the builder. `m` is a preset from COURSE_PRESETS.models. */
  function kvBytesPerToken(m, dtypeBytes) {
    return m.nLayers * m.kvElemsPerTokenLayer * dtypeBytes;
  }
  function flopsPerToken(m, context) {
    return m.flopsBase + m.flopsSlope * context; // exactly linear in the context length
  }
  /** touched = experts read per layer (null: all of them, the upper bound). */
  function weightBytesRead(m, dtypeBytes, touched) {
    const t = touched === null || touched === undefined ? m.nRouted : touched;
    return (m.denseReadParams + m.nLayers * t * m.perExpertParams) * dtypeBytes;
  }
  function decodeStep(m, o) {
    const kvDtype = o.kvDtypeBytes === undefined || o.kvDtypeBytes === null ? o.dtypeBytes : o.kvDtypeBytes;
    const weights = weightBytesRead(m, o.dtypeBytes, o.touched);
    const kvPerSeq = o.context * kvBytesPerToken(m, kvDtype);
    const bytes = weights + o.batch * kvPerSeq;
    const flops = o.batch * flopsPerToken(m, o.context);
    const tMem = bytes / o.bw;
    const tCompute = flops / o.peak;
    const ridge = o.peak / o.bw;
    const f = flopsPerToken(m, o.context);
    const ceiling = f / kvPerSeq;
    let crossover = null; // smallest batch reaching the ridge, or null if it never does
    if (f > ridge * kvPerSeq) crossover = (ridge * weights) / (f - ridge * kvPerSeq);
    const intensity = flops / bytes;
    return {
      weights, kvPerSeq, bytes, flops, tMem, tCompute, floor: Math.max(tMem, tCompute), intensity, ridge, ceiling,
      crossover, bound: intensity < ridge ? "memory" : "compute",
    };
  }
  function maxConcurrent(m, o) {
    const kvDtype = o.kvDtypeBytes === undefined || o.kvDtypeBytes === null ? o.dtypeBytes : o.kvDtypeBytes;
    const perSeq = o.context * kvBytesPerToken(m, kvDtype);
    const available = o.memBytes * (1 - o.reserve) - m.totalParams * o.dtypeBytes;
    return available <= 0 ? 0 : Math.floor(available / perSeq);
  }

  /* ---------- 048: percentiles and the queue (qwenmoe/infer/bench.py; math doc 048) ---------- */

  function percentile(values, q) {
    const s = values.slice().sort((a, b) => a - b);
    const h = ((s.length - 1) * q) / 100;
    const lo = Math.floor(h);
    const hi = Math.min(lo + 1, s.length - 1);
    return s[lo] + (h - lo) * (s[hi] - s[lo]);
  }
  /** A percentile is resolved once at least 1/(1 - q/100) samples stand behind it. */
  function percentileResolved(n, q) {
    return q >= 100 ? false : n >= 1 / (1 - q / 100) - 1e-9;
  }
  /** Lindley's recursion: start_i = max(arrival_i, finish_{i-1}); wait_i = start_i - arrival_i. */
  function lindley(arrivals, service) {
    const start = [], wait = [], finish = [];
    let prev = 0;
    arrivals.forEach((a, i) => {
      const s = Array.isArray(service) ? service[i] : service;
      const st = Math.max(a, prev);
      start.push(st);
      wait.push(st - a);
      prev = st + s;
      finish.push(prev);
    });
    return { start, wait, finish };
  }
  /** Pollaczek-Khinchine mean wait of an M/G/1 queue: lambda E[S^2] / (2 (1 - rho)). */
  function pkWait(lambda, meanS, meanS2) {
    const rho = lambda * meanS;
    return rho >= 1 ? Infinity : (lambda * meanS2) / (2 * (1 - rho));
  }

  /* ---------- 049: where the decode step goes (journal 049's arithmetic) ---------- */

  /** step: measured ms. Returns the estimate of each piece and the step if the syncs alone were removed. */
  function stepBudget(o) {
    const syncMs = (o.syncs * o.syncUs) / 1000;
    const opMs = (o.ops * o.issueUs) / 1000;
    const rest = o.stepMs - syncMs - opMs;
    return { syncMs, opMs, rest, syncShare: syncMs / o.stepMs, opShare: opMs / o.stepMs, restShare: rest / o.stepMs,
      withoutSyncs: o.stepMs - syncMs, speedup: o.stepMs / (o.stepMs - syncMs) };
  }

  /* ---------- 050: left padding, positions and masks (qwenmoe/infer/batch.py, build_padding_mask) ---------- */

  function paddingLayout(lengths) {
    const W = Math.max(...lengths);
    const pads = lengths.map((n) => W - n);
    const valid = lengths.map((n, b) => Array.from({ length: W }, (_, c) => c >= pads[b]));
    const positions = lengths.map((n, b) => Array.from({ length: W }, (_, c) => (c >= pads[b] ? c - pads[b] : null)));
    return { W, pads, valid, positions };
  }
  /** allowed[i][j]: may the query in column i attend to the key in column j? (the causal rule AND build_padding_mask) */
  function attentionAllowed(lengths, row) {
    const { W, valid } = paddingLayout(lengths);
    const v = valid[row];
    return Array.from({ length: W }, (_, i) => Array.from({ length: W }, (_, j) => j <= i && (v[j] || j === i)));
  }

  /* ---------- 051 and 053: experts touched, and padding waste ---------- */

  /** E[distinct experts read] when T tokens are each routed to k of N experts uniformly: N (1 - (1 - k/N)^T). */
  function expectedExperts(N, k, T) {
    return N * (1 - Math.pow(1 - k / N, T));
  }
  /** Static batching: B prompts left-padded to W, then N new tokens each (journal 053). */
  function slotWaste(lengths, newTokens) {
    const B = lengths.length;
    const W = Math.max(...lengths);
    const mean = lengths.reduce((a, b) => a + b, 0) / B;
    const computed = B * (W + newTokens - 1);
    const padded = lengths.reduce((a, n) => a + (W - n), 0);
    return { B, W, mean, computed, padded, real: computed - padded, fraction: padded / computed, formula: (W - mean) / (W + newTokens - 1) };
  }

  /* ---------- 054: the paged cache (qwenmoe/infer/paged_cache.py) ---------- */

  function ceilDiv(a, b) {
    return Math.floor((a + b - 1) / b);
  }
  function pagedUsage(lengths, blockSize, maxSeqLen) {
    const live = lengths.reduce((a, n) => a + n, 0);
    const blocks = lengths.reduce((a, n) => a + ceilDiv(n, blockSize), 0);
    const paged = blocks * blockSize;
    return {
      live, blocks, paged,
      wasteSlots: paged - live,
      maxWasteSlots: lengths.length * (blockSize - 1),
      reserveMax: lengths.length * maxSeqLen,
      padToLongest: lengths.length * Math.max(...lengths),
    };
  }

  /* ---------- 055: static against continuous batching (math doc 055 Part 1) ---------- */

  /**
   * Iteration k starts at t = k - 1. A request arriving at time t is eligible from iteration t + 1 on. At the start of an
   * iteration the requests that finished in the one before leave; waiting ones join (first come, first served) while a
   * slot is free; newcomers prefill and make their first token, everyone else makes one more. Token times are the start
   * of the iteration that made them.
   */
  function simulateContinuous(reqs, slots) {
    const R = reqs.map((r, i) => ({ id: i, arrive: r.arrive, need: r.tokens, times: [], done: false }));
    const order = R.slice().sort((a, b) => a.arrive - b.arrive || a.id - b.id);
    let running = [];
    const iterations = [];
    for (let it = 1; it < 100000; it++) {
      const t = it - 1;
      running = running.filter((r) => !r.done);
      const joined = [];
      for (const r of order) {
        if (running.length >= slots) break;
        if (!r.admitted && r.arrive <= t) { r.admitted = true; running.push(r); joined.push(r); }
      }
      if (running.length === 0 && order.every((r) => r.admitted)) break;
      if (running.length === 0) { iterations.push({ it, t, prefill: [], decode: [] }); continue; }
      const decode = running.filter((r) => !joined.includes(r));
      for (const r of running) {
        r.times.push(t);
        if (r.times.length === r.need) r.done = true;
      }
      iterations.push({ it, t, prefill: joined.map((r) => r.id), decode: decode.map((r) => r.id) });
    }
    return {
      iterations,
      requests: R.map((r) => ({ id: r.id, arrive: r.arrive, tokens: r.need, times: r.times, ttft: r.times[0] - r.arrive, finish: r.times[r.times.length - 1] + 1 })),
    };
  }
  /** Static batching: take what has arrived (up to `slots`), run to the slowest row's end, return all at once. */
  function simulateStatic(reqs, slots) {
    const R = reqs.map((r, i) => ({ id: i, arrive: r.arrive, need: r.tokens }));
    const pending = R.slice().sort((a, b) => a.arrive - b.arrive || a.id - b.id);
    let t = 0;
    const out = [];
    const batches = [];
    while (pending.length) {
      if (pending[0].arrive > t) t = pending[0].arrive;
      const batch = pending.filter((r) => r.arrive <= t).slice(0, slots);
      for (const r of batch) pending.splice(pending.indexOf(r), 1);
      const dur = Math.max(...batch.map((r) => r.need));
      batches.push({ start: t, duration: dur, ids: batch.map((r) => r.id) });
      for (const r of batch) out.push({ id: r.id, arrive: r.arrive, tokens: r.need, first: t, ttft: t - r.arrive, finish: t + dur });
      t += dur;
    }
    out.sort((a, b) => a.id - b.id);
    return { batches, requests: out };
  }

  /* ---------- 056: chunked prefill (qwenmoe/infer/scheduler.py::_plan_chunked) ---------- */

  /**
   * One long prompt of P tokens arrives while D requests are decoding. Each iteration gives it
   * min(uncomputed, chunk, budget - D) tokens (the decode rows take one each first). Returns one row per iteration.
   * chunk = null means no chunking (the whole prompt in one iteration, whatever the budget).
   */
  function chunkPlan(P, chunk, D, budget) {
    const rows = [];
    let left = P;
    while (left > 0) {
      const n = chunk === null ? left : Math.min(left, chunk, budget - D);
      if (n <= 0) throw new Error("no budget left for the prompt");
      // a request with ONE uncomputed token is a decode row (journal 056); with more it is a prefill chunk
      rows.push(left === 1 ? { prefill: 0, decode: D + 1 } : { prefill: n, decode: D });
      left -= n;
    }
    return rows;
  }
  /** Journal 056's iteration cost model: a fixed cost a plus b per token computed. */
  function iterationCost(a, b, tokens) {
    return a + b * tokens;
  }

  /* ---------- 057: prefix caching (qwenmoe/infer/prefix_cache.py, scheduler._match_prefix) ---------- */

  /** Leading full blocks a new prompt shares with an earlier one, capped so at least one token is computed. */
  function prefixHitBlocks(cached, prompt, blockSize) {
    const cap = Math.floor((prompt.length - 1) / blockSize);
    let h = 0;
    while (h < cap && (h + 1) * blockSize <= cached.length) {
      let same = true;
      for (let i = h * blockSize; i < (h + 1) * blockSize; i++) if (cached[i] !== prompt[i]) { same = false; break; }
      if (!same) break;
      h++;
    }
    return h;
  }
  /** s requests share their first S tokens, each prompt has L tokens. The first computes the prefix, the rest hit it. */
  function prefixSavings(sharers, sharedLen, promptLen, blockSize) {
    const h = Math.min(Math.floor(sharedLen / blockSize), Math.floor((promptLen - 1) / blockSize));
    const saved = Math.max(sharers - 1, 0) * h * blockSize;
    return { hitBlocks: h, hitTokens: h * blockSize, saved, total: sharers * promptLen, fraction: saved / (sharers * promptLen) };
  }

  /* ---------- 058: inverse-CDF sampling (qwenmoe/model/generate.py::draw_from_cdf) ---------- */

  /** The first id whose cumulative probability exceeds u times the total; a zero-probability id is never returned. */
  function drawFromCdf(probs, u) {
    const cdf = [];
    probs.reduce((acc, p, i) => (cdf[i] = acc + p), 0);
    const total = cdf[cdf.length - 1];
    const target = u * total;
    let idx = cdf.findIndex((c) => c > target);
    if (idx < 0) idx = cdf.length - 1;
    if (!(probs[idx] > 0)) idx = probs.indexOf(Math.max(...probs));
    return { id: idx, cdf, total, target };
  }

  /* ---------- 059: speculative decoding (qwenmoe/infer/speculative.py, math doc 059 Parts 3 and 7) ---------- */

  /** Expected tokens committed by one verify of k guesses when each is accepted independently with probability alpha. */
  function expectedTokensPerForward(alpha, k) {
    return alpha === 1 ? k + 1 : (1 - Math.pow(alpha, k + 1)) / (1 - alpha);
  }
  /** The acceptance at which a verify costing `c` decode steps stops paying (bisection, as break_even_alpha). */
  function breakEvenAlpha(c, k) {
    if (c <= 1) return 0;
    if (expectedTokensPerForward(1, k) < c) return 1;
    let lo = 0, hi = 1;
    for (let i = 0; i < 60; i++) {
      const mid = (lo + hi) / 2;
      if (expectedTokensPerForward(mid, k) < c) lo = mid; else hi = mid;
    }
    return hi;
  }
  /** Roofline time of a decode step for `batch` requests, and of a verify of k guesses each (batch*(k+1) tokens). Under uniform routing
   *  the verify touches more experts. o: batch, k, context, dtypeBytes, bw, peak. Returns both steps and c = verify / decode. */
  function speculationCost(m, o) {
    const touchedFor = (T) => (m.nRouted ? Math.min(m.nRouted, Math.max(m.topK, expectedExperts(m.nRouted, m.topK, T))) : null);
    const step = (T) => {
      const weights = weightBytesRead(m, o.dtypeBytes, touchedFor(T));
      const kv = o.batch * o.context * kvBytesPerToken(m, o.dtypeBytes);
      const tMem = (weights + kv) / o.bw;
      const tCompute = (T * flopsPerToken(m, o.context)) / o.peak;
      return { tokens: T, touched: touchedFor(T), tMem, tCompute, t: Math.max(tMem, tCompute), bound: tCompute > tMem ? "compute" : "memory" };
    };
    const decode = step(o.batch), verify = step(o.batch * (o.k + 1));
    return { decode, verify, c: verify.t / decode.t };
  }

  /* ---------- 061: quantization (qwenmoe/infer/quant.py, math doc 061 Parts 1 and 4) ---------- */

  const QMAX = { 8: 127, 4: 7 };
  /** Round to nearest, halves to even (torch.round). */
  function roundHalfEven(x) {
    const f = Math.floor(x), d = x - f;
    return d < 0.5 ? f : d > 0.5 ? f + 1 : (f % 2 === 0 ? f : f + 1);
  }
  /** One group: scale = max|w| / q_max (1 for an all-zero group), code = round(w / scale) clamped to +-q_max, read-back = code * scale. */
  function quantizeGroup(values, bits) {
    const qmax = QMAX[bits];
    const amax = Math.max(0, ...values.map(Math.abs));
    const scale = amax > 0 ? amax / qmax : 1;
    const codes = values.map((v) => Math.max(-qmax, Math.min(qmax, roundHalfEven(v / scale))));
    const back = codes.map((c) => c * scale);
    return { scale, codes, back, errors: values.map((v, i) => Math.abs(v - back[i])), bound: scale / 2 };
  }
  /** Stored bytes per weight: bits/8 for the code plus the group's scale shared by its weights. bits = null: an unquantized weight of
   *  `scaleBytes` bytes (4 = fp32, 2 = bf16). group = null: one scale per output channel (a group of inFeatures). */
  function bytesPerWeight(bits, group, inFeatures, scaleBytes) {
    if (bits === null) return scaleBytes;
    return bits / 8 + scaleBytes / (group === null ? inFeatures : group);
  }
  /** Bytes moved per weight by dequantize-then-matmul: read the stored weight, write a full fp32 weight, read that again in the matmul. */
  function dequantizeThenMatmulBytes(stored) {
    return stored + 4 + 4;
  }

  /* ---------- 062: MoE at inference (qwenmoe/infer/moe_stats.py, ep_model.py; math doc 062 Parts 1, 2 and 4) ---------- */

  /** Weight bytes one decode step of T tokens reads under uniform routing, against a dense model of equal active parameters
   *  (every token's top-k experts, always). A dense model m (nRouted = 0) reads the same at every T. */
  function moeStepBytes(m, T, dtypeBytes) {
    const touched = m.nRouted ? expectedExperts(m.nRouted, m.topK, T) : null;
    const moe = weightBytesRead(m, dtypeBytes, touched);
    const denseEqual = weightBytesRead(m, dtypeBytes, m.nRouted ? m.topK : null);
    return { touched, moe, denseEqual, ratio: moe / denseEqual };
  }
  /** Expected slowdown of the expert part of ONE token's decode step when N experts sit contiguously on G devices and the step is weight-bandwidth-bound:
   *  the busiest device reads max_d(count_d) experts while an even spread would read k/G each. Averaged over every k-subset of experts (uniform routing). */
  function tokenStraggler(N, k, G) {
    const per = N / G;
    let total = 0, n = 0;
    const walk = (start, chosen) => {
      if (chosen.length === k) {
        const counts = new Array(G).fill(0);
        chosen.forEach((e) => counts[Math.floor(e / per)]++);
        total += Math.max(...counts) / (k / G);
        n++;
        return;
      }
      for (let e = start; e < N; e++) walk(e + 1, chosen.concat([e]));
    };
    walk(0, []);
    return total / n;
  }

  /* ---------- 063: the serving surface (qwenmoe/infer/metrics.py, server.py; math doc 063 Parts 1, 2 and 5) ---------- */

  /** The fixed bucket grids of metrics.py, in seconds. A test compares them with the Python constants. */
  const HISTOGRAM_GRIDS = {
    ttft: [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30],
    tpot: [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1],
    e2e: [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120],
  };
  function histogramGrid(name) {
    return HISTOGRAM_GRIDS[name];
  }
  /** Cumulative bucket counts: for each edge the number of values <= it ("le" is less-than-or-equal), then the +Inf total. */
  function histogramCounts(values, edges) {
    return edges.map((e) => values.filter((v) => v <= e).length).concat([values.length]);
  }
  /** A quantile as a scraper estimates it (PromQL histogram_quantile): find the first bucket whose cumulative count reaches the rank q x total,
   *  then interpolate linearly inside it. Above the last finite edge the estimate saturates at that edge. counts has one more entry than edges (+Inf). */
  function histogramQuantile(counts, edges, q) {
    const total = counts[counts.length - 1];
    if (total === 0) return NaN;
    const rank = q * total;
    let prevEdge = 0, prevCount = 0;
    for (let i = 0; i < counts.length; i++) {
      const edge = i < edges.length ? edges[i] : Infinity;
      if (counts[i] >= rank) {
        if (edge === Infinity) return prevEdge;
        if (counts[i] === prevCount) return edge;
        return prevEdge + ((edge - prevEdge) * (rank - prevCount)) / (counts[i] - prevCount);
      }
      prevEdge = edge;
      prevCount = counts[i];
    }
    return prevEdge;
  }
  /** The widest ratio between neighbouring edges of a grid: the worst relative error of any quantile read from it (the first bucket has no lower edge). */
  function widestRatio(edges) {
    return Math.max(...edges.slice(1).map((e, i) => e / edges[i]));
  }
  /** Time to first token of a request that waits for a slot: the running request needs nA iterations in all and has done j of them when this one
   *  arrives; this one's prefill is the next iteration, so its first token comes (nA + 1 - j) iterations of d seconds after it arrived. */
  function queuedTtft(nA, j, d) {
    return (nA + 1 - j) * d;
  }

  /* ---------- 064: capacity planning (qwenmoe/infer/capacity.py; math doc 064) ---------- */

  /** The last point of the unbroken run, from the lowest rate, that is inside the SLO (both p99 bounds, inclusive; a point that rejected any
   *  arrivals is outside). points: [{rps, ttft, tpot, rejected}] in increasing rps. Returns {status, rate, upper}: never interpolated. */
  function capacitySustainable(points, slo) {
    let inside = null;
    for (const p of points) {
      const out = p.ttft > slo.ttft || p.tpot > slo.tpot || (p.rejected || 0) > 0;
      if (out) return inside === null ? { status: "no_point_inside", rate: 0, upper: p.rps } : { status: "knee_found", rate: inside.rps, upper: p.rps };
      inside = p;
    }
    return { status: "never_left_slo", rate: inside.rps, upper: null };
  }
  /** Replicas to carry a request rate: each replica is planned at cap x its sustainable rate; round up; add spares. */
  function capacityReplicas(target, rate, cap, spare) {
    const perReplica = cap * rate;
    const base = Math.ceil(target / perReplica - 1e-12);
    return { perReplica, base, total: base + spare };
  }
  /** The interactive response-time law: N users, each thinking Z seconds then waiting R, issue N / (Z + R) requests per second. */
  function usersToRps(users, think, response) {
    return users / (think + response);
  }

  return {
    capacitySustainable, capacityReplicas, usersToRps,
    HISTOGRAM_GRIDS, histogramGrid, histogramCounts, histogramQuantile, widestRatio, queuedTtft,
    moeStepBytes, tokenStraggler,
    quantizeGroup, bytesPerWeight, dequantizeThenMatmulBytes, roundHalfEven,
    drawFromCdf, expectedTokensPerForward, breakEvenAlpha, speculationCost,
    kvBytesPerToken, flopsPerToken, weightBytesRead, decodeStep, maxConcurrent,
    percentile, percentileResolved, lindley, pkWait, stepBudget,
    paddingLayout, attentionAllowed, expectedExperts, slotWaste, pagedUsage,
    simulateContinuous, simulateStatic, chunkPlan, iterationCost, prefixHitBlocks, prefixSavings,
  };
});
