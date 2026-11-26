"""`site/inference/js/streaming.js` is a port of `qwenmoe/infer/streaming.py`, and the page teaches from the port.
This replays the real Python filter and detokenizer on many cases through Node and compares every step, so the page
cannot drift from the code it explains (inference spec task 13). Skipped when Node is not installed."""
import itertools
import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from qwenmoe.infer.streaming import IncrementalDetokenizer, StopStringFilter, reference_truncate
from qwenmoe.tokenizer.bpe import ByteBPETokenizer

JS = Path(__file__).resolve().parents[1] / "site" / "inference" / "js" / "streaming.js"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")

DRIVER = r"""
const S = require(process.argv[1]);
const cases = JSON.parse(require("fs").readFileSync(0, "utf8"));
const out = cases.map((c) => {
  if (c.kind === "stop") {
    const r = S.run(c.stops, c.pieces);
    return { steps: r.steps.map((s) => [s.shown, s.held, s.stopped]), tail: r.tail, total: r.total, ref: S.referenceTruncate(c.pieces.join(""), c.stops) };
  }
  const tokens = c.tokens;
  const d = S.detokenize(tokens);
  return { pieces: d.rows.map((r) => r.stream), tail: d.tail };
});
process.stdout.write(JSON.stringify(out));
"""


def python_stop(stops, pieces):
    f, steps, total, stopped = StopStringFilter(stops), [], "", False
    for p in pieces:
        shown, stopped = f.feed(p)
        total += shown
        steps.append([shown, f.held, stopped])
        if stopped:
            break
    tail = ""
    if not stopped:
        tail = f.flush()
        total += tail
    return {"steps": steps, "tail": tail, "total": total, "ref": reference_truncate("".join(pieces), stops)}


def stop_cases():
    rng = random.Random(0)
    cases = [("STOP", ["ab ST", "O", "P and more"]), ("aab", ["aaa", "b"]), ("abcd,bc", ["abcd"]), ("STOP", ["xST", "ART", "ST"]),
             ("\n\nUser:", ["Sure.\n", "\nUse", "r: hi"]), ("\U0001F60Ax", ["a\U0001F60A", "xb"]), ("€!", ["5€", "!"])]
    cases = [(s.split(","), p) for s, p in cases]
    for _ in range(400):
        stops = ["".join(rng.choice("abc") for _ in range(rng.randrange(1, 5))) for _ in range(rng.randrange(1, 4))]
        text = "".join(rng.choice("abc") for _ in range(rng.randrange(0, 14)))
        pieces, i = [], 0
        while i < len(text):
            j = min(len(text), i + rng.randrange(1, 5))
            pieces.append(text[i:j])
            i = j
        cases.append((stops, pieces))
    for text in map("".join, itertools.product("ab", repeat=5)):                  # every text of 5 letters, every cutting
        for mask in range(1 << 4):
            pieces, cur = [], ""
            for k, ch in enumerate(text):
                cur += ch
                if k == 4 or (mask >> k) & 1:
                    pieces.append(cur)
                    cur = ""
            cases.append((["ab", "bab"], pieces))
    return cases


def run_node(cases):
    p = subprocess.run(["node", "-e", DRIVER, str(JS)], input=json.dumps(cases), capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def test_the_javascript_filter_matches_the_python_filter_step_by_step():
    cases = stop_cases()
    got = run_node([{"kind": "stop", "stops": s, "pieces": p} for s, p in cases])
    assert len(got) == len(cases) and len(cases) > 900
    for (stops, pieces), g in zip(cases, got):
        want = python_stop(stops, pieces)
        assert g == want, (stops, pieces, g, want)
        assert g["total"] == g["ref"]


def test_the_javascript_detokenizer_shows_what_the_python_one_shows_for_text():
    tok = ByteBPETokenizer(target_vocab_size=256)
    texts = ["5€!", "café crème", "日本語", "Привет", "great \U0001F44D\U0001F389", "plain ascii", ""]
    cases, texts_of = [], []
    for text in texts:
        data = text.encode("utf-8")
        for size in (1, 2, 3, 4):
            cases.append({"kind": "bytes", "tokens": [list(data[i:i + size]) for i in range(0, len(data), size)]})
            texts_of.append(text)
    got = run_node(cases)
    for c, g, text in zip(cases, got, texts_of):
        assert "".join(g["pieces"]) + g["tail"] == text                          # the page's stream equals the text, always
        # and piece for piece the same as Python's, which feeds the bytes of each token together
        d, py = IncrementalDetokenizer(tok), []
        for token in c["tokens"]:
            py.append("".join(d.push(b) for b in token))
        assert g["pieces"] == py and g["tail"] == d.flush()
