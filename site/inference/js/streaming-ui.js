/* The page: two explorers over streaming.js. Nothing here is a stored result: every cell is computed when you type. */
(function () {
  "use strict";
  const S = window.Streaming;
  const $ = (id) => document.getElementById(id);

  /** Make whitespace and the replacement character visible. */
  function vis(text) {
    const frag = document.createDocumentFragment();
    if (text === "") {
      const e = document.createElement("span");
      e.className = "nil";
      e.textContent = "(nothing)";
      frag.appendChild(e);
      return frag;
    }
    for (const ch of text) {
      const span = document.createElement("span");
      if (ch === S.REPLACEMENT) { span.className = "bad"; span.textContent = ch; }
      else if (ch === " ") { span.className = "ws"; span.textContent = "·"; }
      else if (ch === "\n") { span.className = "ws"; span.textContent = "↵"; }
      else span.textContent = ch;
      frag.appendChild(span);
    }
    return frag;
  }
  function cell(content, cls) {
    const td = document.createElement("td");
    if (cls) td.className = cls;
    if (typeof content === "string") td.appendChild(vis(content));
    else td.appendChild(content);
    return td;
  }
  function plain(text, cls) {
    const td = document.createElement("td");
    if (cls) td.className = cls;
    td.textContent = text;
    return td;
  }
  const hex = (bytes) => bytes.map((b) => b.toString(16).toUpperCase().padStart(2, "0")).join(" ");

  /* ---------- 1. a token can end inside a character ---------- */
  function renderBytes() {
    const text = $("utf-text").value;
    const size = parseInt($("utf-size").value, 10);
    const bytes = new TextEncoder().encode(text);
    const tokens = S.splitBytes(bytes, size);
    const { rows, tail } = S.detokenize(tokens);
    const tb = $("utf-rows");
    tb.textContent = "";
    rows.forEach((r, i) => {
      const tr = document.createElement("tr");
      tr.appendChild(plain(String(i + 1)));
      tr.appendChild(plain(hex(r.bytes), "mono"));
      tr.appendChild(cell(r.alone, r.alone.includes(S.REPLACEMENT) ? "flag" : ""));
      tr.appendChild(cell(r.stream, r.stream === "" ? "held" : ""));
      tb.appendChild(tr);
    });
    const naive = rows.map((r) => r.alone).join("");
    const streamed = rows.map((r) => r.stream).join("") + tail;
    const broken = rows.filter((r) => r.alone.includes(S.REPLACEMENT)).length;
    const silent = rows.filter((r) => r.stream === "").length;
    const count = (s) => Array.from(s).filter((c) => c === S.REPLACEMENT).length;
    $("utf-naive").textContent = "";
    $("utf-naive").appendChild(vis(naive));
    $("utf-stream").textContent = "";
    $("utf-stream").appendChild(vis(streamed));
    $("utf-summary").textContent =
      `${text.length === 0 ? 0 : Array.from(text).length} characters, ${bytes.length} bytes, ${tokens.length} tokens. ` +
      `Decoding each token alone: ${broken} token${broken === 1 ? "" : "s"} broken, ${count(naive)} replacement character${count(naive) === 1 ? "" : "s"} in the stream. ` +
      `Incremental: ${silent} token${silent === 1 ? "" : "s"} show${silent === 1 ? "s" : ""} nothing yet, ${count(streamed)} replacement characters, ` +
      `stream ${streamed === text ? "equals" : "DIFFERS FROM"} the original text.`;
  }

  /* ---------- 2. a stop string can span tokens ---------- */
  /** A text field cannot hold a newline (an <input> strips it) and "one stop string per line" cannot either, so write \n, \t or \\ . */
  function unesc(s) {
    return s.replace(/\\(n|t|\\)/g, (_, c) => (c === "n" ? "\n" : c === "t" ? "\t" : "\\"));
  }
  function parseStops() {
    return $("stops").value.split("\n").filter((s) => s !== "").map(unesc);
  }
  function parsePieces() {
    return $("pieces").value.split("|").map(unesc);
  }
  function renderStops() {
    const stops = parseStops();
    const pieces = parsePieces();
    const err = $("stop-error");
    err.textContent = "";
    $("stop-rows").textContent = "";
    $("stop-total").textContent = "";
    $("stop-ref").textContent = "";
    $("stop-check").textContent = "";
    if (!stops.length) { err.textContent = "Give at least one stop string (one per line)."; return; }
    const r = S.run(stops, pieces);
    const tb = $("stop-rows");
    r.steps.forEach((s, i) => {
      const tr = document.createElement("tr");
      tr.appendChild(plain(String(i + 1)));
      tr.appendChild(cell(s.fed));
      tr.appendChild(cell(s.buffer));
      tr.appendChild(cell(s.shown));
      tr.appendChild(cell(s.held, s.held ? "held" : ""));
      tr.appendChild(plain(s.stopped ? "yes: stop" : "no", s.stopped ? "flag" : ""));
      tb.appendChild(tr);
    });
    if (!r.stopped && r.tail !== "") {
      const tr = document.createElement("tr");
      tr.appendChild(plain("end"));
      tr.appendChild(plain("", ""));
      tr.appendChild(plain("", ""));
      tr.appendChild(cell(r.tail));
      tr.appendChild(plain(""));
      tr.appendChild(plain("stream ended: the held text was ordinary text"));
      tb.appendChild(tr);
    }
    const full = pieces.join("");
    const ref = S.referenceTruncate(full, stops);
    $("stop-total").appendChild(vis(r.total));
    $("stop-ref").appendChild(vis(ref));
    $("stop-check").textContent = r.total === ref ? "Equal." : "DIFFERENT: this is a bug.";
    $("stop-matched").textContent = r.stopped ? `Stopped at ${JSON.stringify(r.matched)}.` : "No stop string completed.";
    const maxHold = Math.max(0, ...r.steps.map((s) => s.held.length));
    $("stop-bound").textContent =
      `Longest hold: ${maxHold} character${maxHold === 1 ? "" : "s"}; the most it can ever be is ${Math.max(...stops.map((s) => s.length)) - 1} (the longest stop string minus one).`;
  }
  function tryEveryCutting() {
    const stops = parseStops();
    const full = parsePieces().join("");
    const out = $("every");
    if (!stops.length) { out.textContent = "Give at least one stop string."; return; }
    if (full.length > 16) { out.textContent = `The text has ${full.length} characters; this check tries all 2^(n-1) cuttings, so keep it to 16 or fewer.`; return; }
    const want = S.referenceTruncate(full, stops);
    let n = 0, bad = 0, example = null;
    for (const pieces of S.cuttings(full)) {
      n++;
      if (S.run(stops, pieces).total !== want) { bad++; example = example || pieces; }
    }
    out.textContent = bad === 0
      ? `All ${n} ways of cutting ${JSON.stringify(full)} into pieces show exactly ${JSON.stringify(want)}.`
      : `${bad} of ${n} cuttings differ from ${JSON.stringify(want)}, for example ${JSON.stringify(example)}.`;
  }

  const PRESETS = {
    stop: { stops: "STOP", pieces: "ab ST|O|P and more" },
    overlap: { stops: "aab", pieces: "aaa|b" },
    endfirst: { stops: "abcd\nbc", pieces: "abcd" },
    notstop: { stops: "STOP", pieces: "xST|ART|ST" },
    chat: { stops: "\\n\\nUser:", pieces: "Sure.\\n|\\nUse|r: hi" },
  };
  function wire() {
    ["utf-text", "utf-size"].forEach((id) => $(id).addEventListener("input", renderBytes));
    $("utf-size").addEventListener("change", renderBytes);          // a select reports "change"; some drivers fire only that
    ["stops", "pieces"].forEach((id) => $(id).addEventListener("input", () => { renderStops(); $("every").textContent = ""; }));
    $("every-btn").addEventListener("click", tryEveryCutting);
    document.querySelectorAll("[data-preset]").forEach((b) =>
      b.addEventListener("click", () => {
        const p = PRESETS[b.dataset.preset];
        $("stops").value = p.stops;
        $("pieces").value = p.pieces;
        $("every").textContent = "";
        renderStops();
      }));
    renderBytes();
    renderStops();
  }
  wire();
})();
