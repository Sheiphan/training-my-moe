"""Render the inference course's pages (index with the timeline, one page per lesson) from inference_course_lessons.py."""
from __future__ import annotations

from html import escape
from pathlib import Path

from inference_course_lessons import LESSONS, PHASES, UPCOMING

# Lessons are numbered by the task of the spec they teach (task 15, a checkpoint, has none), so "step n of N" counts tasks, not lessons.
TASKS_TOTAL = max([l["n"] for l in LESSONS] + [u[0] for u in UPCOMING])

REPO = "../../"
JOURNAL = REPO + "journey_of_a_model/inference-engineering/"
MATH = REPO + "docs/math/inference-engineering/"

HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>{title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans+Condensed:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<link rel="stylesheet" href="css/course.css">
</head><body>
"""


def page_name(lesson: dict) -> str:
    return f"{lesson['n']:02d}-{lesson['slug']}.html"


def topbar(current: int | None) -> str:
    dots = []
    for l in LESSONS:
        cur = ' aria-current="page"' if l["n"] == current else ""
        dots.append(f'<a class="done" href="{page_name(l)}" title="{escape(l["title"], quote=True)}"{cur}>{l["n"]}</a>')
    home = ' aria-current="page"' if current is None else ""
    return ('<nav class="topbar" aria-label="Course"><div class="wrap">'
            '<a href="../index.html">All pages</a><a href="index.html"' + home + '>Course home</a>'
            '<span class="dots" role="list">' + "".join(dots) + "</span></div></nav>\n")


def sparkline() -> str:
    pts = [(l["n"], l["tests"]) for l in LESSONS]
    w, h, pad = 560, 120, 22
    lo, hi = 0, max(t for _, t in pts)
    xs = lambda n: pad + (n - 1) * (w - 2 * pad) / (len(pts) - 1)
    ys = lambda t: h - pad - (t - lo) * (h - 2 * pad) / (hi - lo)
    poly = " ".join(f"{xs(n):.1f},{ys(t):.1f}" for n, t in pts)
    dots = "".join(f'<circle cx="{xs(n):.1f}" cy="{ys(t):.1f}" r="3.5" fill="#1E2430"/>' for n, t in pts)
    labels = (f'<text x="{xs(1):.1f}" y="{ys(pts[0][1]) - 8:.1f}" font-size="11" font-family="IBM Plex Mono,monospace" fill="#555B66">{pts[0][1]}</text>'
              f'<text x="{xs(len(pts)):.1f}" y="{ys(pts[-1][1]) - 8:.1f}" font-size="11" text-anchor="end" font-family="IBM Plex Mono,monospace" fill="#555B66">{pts[-1][1]}</text>')
    return (f'<svg class="spark" viewBox="0 0 {w} {h}" role="img" aria-label="Number of passing tests after each step, from {pts[0][1]} to {pts[-1][1]}">'
            f'<polyline points="{poly}" fill="none" stroke="#1F4E8C" stroke-width="2"/>{dots}{labels}</svg>')


def index_page() -> str:
    parts = [HEAD.format(title="QwenMoE — Inference engineering, one step at a time"), topbar(None), '<main class="wrap">\n']
    parts.append(f"""<header class="hero">
<p class="eyebrow"><a href="../index.html">All pages</a> &middot; Inference course</p>
<h1>Inference engineering, one step at a time</h1>
<p class="lede">A course built from what was actually done: {len(LESSONS)} steps that take a from-scratch Mixture-of-Experts model from "decode one prompt" to an engine that batches, pages its memory,
schedules requests, shares prefixes and streams text. Each step is one page with the idea, a calculator you can play with, the real measurements (on one laptop, with their limits), what went wrong, and a few questions to check yourself.</p>
<div class="chips"><span class="chip"><b>{len(LESSONS)}</b> steps done</span><span class="chip"><b>{len(UPCOMING)}</b> to come</span><span class="chip">every number computed or traced to a script</span></div>
<p class="eyebrow" style="margin-top:6px">Passing tests after each step</p>{sparkline()}
</header>
<section class="sec"><h2>How to use it</h2><ul>
<li><b>In order.</b> Each step builds on the one before. The timeline below is the order the work was done in.</li>
<li><b>Play with the calculator</b> on each page. The arithmetic behind every one is the same code the repo runs, and a test replays the real Python against it.</li>
<li><b>Read the "what went wrong" list.</b> It is where most of the learning is: a wrong prediction, a test that could not fail, a design that was replaced.</li>
<li><b>Go deeper</b> from any page to the journal entry (the story), the math doc (every number by hand) and the verify script (which asserts them).</li></ul></section>
<section class="sec" aria-labelledby="tl-h"><h2 id="tl-h">The timeline</h2>
<ol class="timeline">
""")
    last_phase = None
    for l in LESSONS:
        if l["phase"] != last_phase:
            last_phase = l["phase"]
            parts.append(f'<li class="tl-phase" style="color:var(--p{l["phase"]})">{escape(PHASES[l["phase"]][0])} <span style="font-weight:400;text-transform:none;letter-spacing:0"> &middot; {escape(PHASES[l["phase"]][1])}</span></li>\n')
        parts.append(f"""<li class="tl-item" data-n="{l['n']}"><a class="tl-card" style="--c:var(--p{l['phase']})" href="{page_name(l)}">
<div class="meta"><span>task {escape(l['task'])}</span><span>journal {l['entry']}</span><span>{l['date']}</span><span>{l['tests']} tests</span></div>
<div class="head"><h3>{escape(l['title'])}</h3></div><p>{l['headline']}</p><span class="try">Try: {escape(l['try'])} &rarr;</span></a></li>
""")
        if l["n"] == 3:
            parts.append('<li class="tl-item" data-n="&#10003;"><div class="tl-card" style="--c:var(--rule)"><p><b>Task 4</b> was a checkpoint (tests green, docs indexed, every verify script passing): no new idea, so no page.</p></div></li>\n')
    parts.append('<li class="tl-phase">Coming next <span style="font-weight:400;text-transform:none;letter-spacing:0"> &middot; from the spec, not started</span></li>\n')
    for n, title, note in UPCOMING:
        parts.append(f'<li class="tl-item todo" data-n="{n}"><div class="tl-card"><div class="head"><h3>{escape(title)}</h3></div><p>{note}</p></div></li>\n')
    parts.append("""</ol></section>
<p class="foot">Everything here opens straight from disk with no server. Fonts come from the internet; without a connection the pages fall back to system fonts. The figures labelled MEASURED were taken on one MPS laptop that was often loaded:
they show the shape of a result, not what a GPU server would do. Source: <a href="../../journey_of_a_model/README.md">the journal</a> and <a href="../../docs/math/README.md">the math docs</a>.</p>
</main>
<script src="js/presets.js"></script><script src="js/course-logic.js"></script><script src="js/course-ui.js"></script>
</body></html>
""")
    return "".join(parts)


def lesson_page(i: int) -> str:
    l = LESSONS[i]
    prev_l = LESSONS[i - 1] if i else None
    next_l = LESSONS[i + 1] if i + 1 < len(LESSONS) else None
    deeper = [f'<a href="{JOURNAL}{l["journal"]}"><b>Journal {l["entry"]}</b>The story: decisions, results, what went wrong<span>journey_of_a_model/inference-engineering/{l["journal"]}</span></a>']
    if l.get("math"):
        deeper.append(f'<a href="{MATH}{l["math"]}"><b>Math doc {l["entry"]}</b>Every number derived by hand<span>docs/math/inference-engineering/{l["math"]}</span></a>')
        deeper.append(f'<a href="{MATH}{l["verify"]}"><b>Verify script</b>Asserts every number in the math doc<span>docs/math/inference-engineering/{l["verify"]}</span></a>')
    for path, label in l["code"]:
        deeper.append(f'<a href="{REPO}{path}"><b>Code</b>{escape(label)}<span>{path}</span></a>')
    qa = "".join(f'<details class="qa"><summary>{q}</summary><p>{a}</p></details>' for q, a in l["qa"])
    pager = ['<nav class="pager" aria-label="Previous and next step">']
    pager.append(f'<a href="{page_name(prev_l)}"><small>&larr; Step {prev_l["n"]}</small><b>{escape(prev_l["title"])}</b></a>' if prev_l else '<a href="index.html"><small>&larr; Course</small><b>The timeline</b></a>')
    pager.append(f'<a class="next" href="{page_name(next_l)}"><small>Step {next_l["n"]} &rarr;</small><b>{escape(next_l["title"])}</b></a>' if next_l else '<a class="next" href="index.html"><small>Course &rarr;</small><b>Back to the timeline</b></a>')
    pager.append("</nav>")
    scripts = '<script src="js/presets.js"></script><script src="js/course-logic.js"></script>'
    if l.get("streaming"):
        scripts += '<script src="js/streaming.js"></script>'
    scripts += '<script src="js/course-ui.js"></script>'
    if l.get("streaming"):
        scripts += '<script src="js/streaming-ui.js"></script>'
    return (HEAD.format(title=f"QwenMoE — Step {l['n']}: {l['title']}") + topbar(l["n"]) + f"""<main class="wrap">
<header class="lesson-head">
<p class="eyebrow"><a href="index.html">Inference course</a> &middot; Step {l['n']} of {TASKS_TOTAL} &middot; {escape(PHASES[l['phase']][0])}</p>
<h1>{escape(l['title'])}</h1>
<p class="lede">{l['question']}</p>
<div class="chips"><span class="chip">task <b>{escape(l['task'])}</b></span><span class="chip">journal <b>{l['entry']}</b></span><span class="chip">{l['date']}</span><span class="chip"><b>{l['tests']}</b> tests pass after this step</span></div>
</header>
{l['body']}
<section class="sec"><h2>Check yourself</h2>{qa}</section>
<section class="sec"><h2>Go deeper</h2><div class="deeper">{''.join(deeper)}</div></section>
{''.join(pager)}
</main>
{scripts}
</body></html>
""")


def write_all(site: Path, presets: dict, check: bool) -> list[str]:
    stale = []
    pages = {"index.html": index_page()}
    for i, l in enumerate(LESSONS):
        pages[page_name(l)] = lesson_page(i)
    for name, html in pages.items():
        path = site / name
        if not path.exists() or path.read_text() != html:
            stale.append(str(path.relative_to(site.parent.parent)))
            if not check:
                path.write_text(html)
    return stale
