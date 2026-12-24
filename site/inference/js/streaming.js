/* The two ideas of inference task 13, as plain functions: no DOM, so Node can run them too.
 *
 *   StopFilter    a port of qwenmoe/infer/streaming.py::StopStringFilter (hold back what might still become a stop string)
 *   referenceTruncate   the rule it must follow, one character at a time (the same function in Python)
 *   Utf8Stream    bytes in, text out, never half a character (TextDecoder in streaming mode is an incremental UTF-8 decoder)
 *
 * tests/test_site_streaming.py replays the real Python filter's step-by-step output against this file, so the page cannot drift
 * from the code it explains.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.Streaming = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const REPLACEMENT = "�";

  function StopFilter(stops) {
    if (!stops.length || stops.some((s) => s === "")) throw new Error("need at least one non-empty stop string");
    this.stops = stops.slice();
    this.held = "";
    this.matched = null;
  }

  /** {shown, stopped}: text safe to show now, and whether a stop string was completed. */
  StopFilter.prototype.feed = function (text) {
    const buf = this.held + text;
    let best = null; // [end, start, stop]: the match that ENDS first, ties to the one that starts first
    for (const s of this.stops) {
      const i = buf.indexOf(s);
      if (i >= 0 && (best === null || i + s.length < best[0] || (i + s.length === best[0] && i < best[1]))) best = [i + s.length, i, s];
    }
    if (best !== null) {
      this.matched = best[2];
      this.held = "";
      return { shown: buf.slice(0, best[1]), stopped: true, buffer: buf };
    }
    let hold = 0; // the longest suffix of the buffer that begins some stop string (a proper prefix of it)
    for (const s of this.stops) {
      for (let k = Math.min(s.length - 1, buf.length); k > hold; k--) {
        if (buf.endsWith(s.slice(0, k))) { hold = k; break; }
      }
    }
    this.held = hold ? buf.slice(buf.length - hold) : "";
    return { shown: buf.slice(0, buf.length - hold), stopped: false, buffer: buf };
  };

  /** The stream ended without a match: whatever was held was ordinary text. */
  StopFilter.prototype.flush = function () {
    const out = this.held;
    this.held = "";
    return out;
  };

  /** Stop at the first position where the text so far ends with a stop string (the longest if several end there). */
  function referenceTruncate(text, stops) {
    for (let end = 1; end <= text.length; end++) {
      const head = text.slice(0, end);
      const ending = stops.filter((s) => head.endsWith(s));
      if (ending.length) return text.slice(0, end - Math.max(...ending.map((s) => s.length)));
    }
    return text;
  }

  /** Run the filter over pieces. Returns the steps and the total shown. */
  function run(stops, pieces) {
    const f = new StopFilter(stops);
    const steps = [];
    let total = "";
    let stopped = false;
    for (const piece of pieces) {
      const r = f.feed(piece);
      total += r.shown;
      steps.push({ fed: piece, buffer: r.buffer, shown: r.shown, held: f.held, stopped: r.stopped });
      if (r.stopped) { stopped = true; break; }
    }
    let tail = "";
    if (!stopped) { tail = f.flush(); total += tail; }
    return { steps, total, stopped, tail, matched: f.matched };
  }

  /** Every way of cutting `text` into non-empty pieces (2^(n-1) of them). */
  function* cuttings(text) {
    const n = text.length;
    for (let mask = 0; mask < (1 << Math.max(n - 1, 0)); mask++) {
      const pieces = [];
      let cur = "";
      for (let k = 0; k < n; k++) {
        cur += text[k];
        if (k === n - 1 || (mask >> k) & 1) { pieces.push(cur); cur = ""; }
      }
      yield pieces;
    }
  }

  /** Cut tokens' bytes into groups: `size` bytes per token (the last may be shorter). */
  function splitBytes(bytes, size) {
    const out = [];
    for (let i = 0; i < bytes.length; i += size) out.push(Array.from(bytes.slice(i, i + size)));
    return out;
  }

  /** Per-token pieces: what decoding each token alone gives, and what an incremental decoder shows. */
  function detokenize(tokens) {
    const dec = new TextDecoder("utf-8");
    const rows = tokens.map((bytes) => ({
      bytes,
      alone: new TextDecoder("utf-8").decode(Uint8Array.from(bytes)),
      stream: dec.decode(Uint8Array.from(bytes), { stream: true }),
    }));
    const tail = dec.decode();
    return { rows, tail };
  }

  return { REPLACEMENT, StopFilter, referenceTruncate, run, cuttings, splitBytes, detokenize };
});
