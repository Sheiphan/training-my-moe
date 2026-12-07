"""The inference course's content: one lesson per implemented task of .kiro/specs/inference-engineering/.

Every claim here is taken from the journal entry or math doc it links to; every figure labelled MEASURED is copied from there with its
caveat. Calculators are built by site/inference/js/course-ui.js from the arithmetic in course-logic.js (checked against the Python by
tests/test_site_inference.py). Rendering is in inference_course_render.py.
"""
from __future__ import annotations

from inference_course_html import callout, flow, measured_note, p, sec, table, tag, terms, ul, widget, wrong

PHASES = {
    0: ("Phase 0 · Measure first", "what decode costs, before building anything"),
    1: ("Phase 1 · Make the model batch-safe", "padding, positions and a real model to test on"),
    2: ("Phase 2 · Build the engine", "batching, a paged cache, a scheduler, chunking and sharing"),
    3: ("Phase 3 · Serve requests", "each request with its own sampling, streamed as text"),
    4: ("Phase 4 · Change how decoding works", "spend fewer weight reads per token: draft and verify, then smaller weights"),
    5: ("Phase 5 · A mixture of experts at inference", "what routing changes about the bytes a step reads, the balance of the load and the cost of spreading experts over devices"),
    6: ("Phase 6 · Production serving", "how many replicas, what happens past the knee, and what happens when something breaks"),
}

UPCOMING = [
    (19, "[GPU] The engine on CUDA, and an open engine as the baseline", "Needs a rented GPU. Since the 2026-12-06 plan revision the comparison is dense Qwen3-1.7B in all three engines (ours, vLLM, SGLang), from one downloaded folder. The scripts for the session are written and rehearsed on a laptop with that model (journal 065); no number from a real accelerator exists yet."),
    (20, "Checkpoint", "Suite green; the comparison entry reviewed for any number I cannot trace."),
    (21, "[GPU] Tensor-parallel scaling", "Splitting one model across GPUs."),
    (22, "[GPU] Expert parallelism and disaggregation", "Putting experts on different GPUs; separating prefill from decode."),
    (24, "Capstone report", "The whole study, written up."),
    (25, "Choose the MoE and check the machine", "Decided 2026-12-06 (journal 066, no code): Granite-3.0-1B-A400M, on the laptop (its real weights fit in float32; four scalar model knobs and a fused-expert split). The first pick, Qwen3-30B-A3B, needed an 80 GB card and was withdrawn. Read from each config.json: the plan's table was wrong about Granite's file size (fp32, 5.16 GiB), and the loader must stream. Quantizing Granite is the planned demonstration."),
    (29, "[GPU] MoE on the GPU and against the open engines", "The same MoE weights in our engine, vLLM and SGLang; dense against MoE on equal hardware."),
]

L = []

# ---------------------------------------------------------------------------------------------------------- 1 (046)
L.append(dict(
    n=1, slug="what-inference-engineering-is", task="1", entry="046", journal="046-inference-engineering-begins.md", math=None, verify=None,
    title="What inference engineering is", date="2026-11-25", phase=0, tests=565,
    question="Entries 001–045 built, trained and profiled a model. Nothing yet asked how fast and how cheaply it can serve that model to many people at once. What is that job, and how do you start it without breaking what already works?",
    headline="Open a new spec and a new branch, add two config dataclasses whose every field is inert, and change nothing that exists.",
    **{"try": "read every engine setting and its default"},
    code=[("qwenmoe/config.py", "EngineConfig and ServeConfig"), ("tests/test_infer_config.py", "the wiring ledger")],
    body="\n".join([
        sec("The idea",
            p("<b>Inference</b> is running a trained model to produce output, with no weight changing. <b>Serving</b> is running it as a service many clients call at once, which adds queues, memory limits and deadlines. "
              "The numbers that matter become <b>latency</b> (how long one request waits) and <b>throughput</b> (how much work per second the machine finishes), and they trade against each other."),
            p("An <b>engine</b> is the program between the model and the clients: it decides which requests run together, where their caches live and when to stop. "
              "<code>generate()</code> is not one: it serves one prompt at a time."),
            terms([("prefill", "the model reads the whole prompt at once and makes the first token"),
                   ("decode", "it makes one new token at a time, each depending on the last; this is where the time goes"),
                   ("KV cache", "each past token's attention keys and values, stored so decode does not recompute them"),
                   ("latency / throughput", "how long one request waits / how much work per second the machine finishes")])),
        sec("The plan: six phases", flow([("Phase 0", "measure what decode costs"), ("Phase 1", "one stream, fast"), ("Phase 2", "an engine: batching, paged cache, speculation"),
                                         ("Phase 3", "real engines, honest benchmarks"), ("Phase 4", "many GPUs, expert parallelism"), ("Phase 5", "production: routers, overload, capacity")]),
            p("This course follows the work in the order it was done. The first tasks are measurement and model hooks, not an engine, because of what the code looked like before:")),
        sec("What the code looked like before (read, not assumed)",
            ul(["<code>generate()</code> takes <b>one prompt string</b> and decodes <code>sequence[0]</code>: no batching.",
                "The KV cache is a per-request buffer grown with <code>torch.cat</code>.",
                "<code>QwenMoEModel.forward</code> builds <b>one shared 1-D <code>positions</code></b> for the whole batch, so prompts of different lengths cannot be batched correctly yet (step 5).",
                "Padding tokens would be routed to experts like real tokens: something a dense model never has to worry about (step 6)."])),
        sec("Try it: the engine's settings", p("Two dataclasses were added, <b>every field inert</b>: each later step wires one or more of them. Defaults are the off or most conservative value, so <code>EngineConfig()</code> changes nothing about training or <code>generate()</code>."),
            widget("configs", "EngineConfig and ServeConfig, read from the real dataclasses")),
        sec("What was measured", table(["", "Before", "After this step"], [["tests passing", "531 (main at branch time)", "+34 from this entry's <code>tests/test_infer_config.py</code>"]], num=()),
            measured_note(tag("measured") + " journal 046. The journal's headline count (626) also includes step 2's tests; the 565 on the timeline is 531 + 34, derived.")),
        sec("The decisions, and what went wrong",
            wrong(["<b>The branch was cut from <code>main</code>, not from <code>cuda-h100</code></b>, which the repo's own branch rule says to do. <code>cuda-h100</code> predates the math docs, the project skills and the Manim removal that this work uses. The entry records the one command that restacks it if that was the wrong call.",
                   "<b>A <i>wiring ledger</i> instead of a CLI test.</b> Journal 041 found 12 of 24 training fields had no command-line flag and <code>--precision bf16</code> was silently ignored. The engine's scripts do not exist yet, so each field is listed with the task that will wire it, and a test fails if the dataclass and the list disagree.",
                   "<b>Own engine, not a wrapper.</b> vLLM and SGLang are the <i>comparison</i> (steps 19–22, on a rented GPU), and the spec says up front that it will not be apples-to-apples."])),
    ]),
    qa=[("Why is the first step measurement and config, not an engine?", "An engine built before you know what decode costs optimizes by guesswork. The first four steps establish the floor, a benchmark, the real step time and the model's missing hooks, so every later claim has something to be measured against."),
        ("Why must every new field default to \"off\"?", "A model or config written before the field existed must behave bit-identically. The test suite pins this; it is the repo's central invariant."),
        ("What is the difference between prefill and decode, in one sentence each?", "Prefill reads the whole prompt in one pass and is compute-heavy; decode makes one token per pass and is limited by how fast the weights and cache can be read.")],
))

# ---------------------------------------------------------------------------------------------------------- 2 (047)
L.append(dict(
    n=2, slug="kv-budget-and-roofline", task="2", entry="047", journal="047-the-kv-budget-and-the-decode-roofline.md",
    math="047-kv-budget-and-the-roofline.md", verify="verify_047_kv_budget_and_the_roofline.py",
    title="The KV budget and the decode roofline", date="2026-11-25", phase=0, tests=626,
    question="Before building any engine: how fast can one decode step possibly be on this machine, and what does running several sequences together change?",
    headline="Decode is bandwidth-bound by a wide margin: our step has a 6.35 ms floor against 0.038 ms of arithmetic (167× slack), and batching amortizes the weights but never the KV cache.",
    **{"try": "change the batch, context and model; see where the step becomes compute-bound"},
    code=[("qwenmoe/infer/budget.py", "pure arithmetic: KV bytes, weight bytes, FLOPs, the floor"), ("qwenmoe/infer/hardware.py", "measures bandwidth and matmul throughput")],
    body="\n".join([
        sec("The idea",
            p("A decode step for <i>B</i> sequences moves <b>bytes = W + B·K</b> (the weights <i>W</i>, read once whatever <i>B</i> is, plus the KV cache <i>K</i> of each sequence) and does <b>FLOPs = B·f</b>. "
              "Divide FLOPs by bytes and you get the step's <b>arithmetic intensity</b>. A device has a <b>ridge point</b>, its peak FLOP/s divided by its bandwidth: below it a step is <b>memory-bound</b>, above it <b>compute-bound</b>."),
            p("So the fastest a step can possibly be is its bytes divided by the bandwidth. That is a <b>floor</b>: an optimization claiming to beat it is wrong. And the asymmetry is the whole story of decode: the weights amortize across a batch, the KV cache does not."),
            terms([("FLOP", "one floating-point operation; a multiply-add counts 2"), ("bandwidth", "bytes per second the device moves between memory and compute"),
                   ("arithmetic intensity", "FLOPs performed per byte moved"), ("ridge point", "peak FLOP/s ÷ bandwidth, where memory-bound turns compute-bound"),
                   ("roofline", "this comparison drawn as a graph (Williams, Waterman and Patterson, 2009)")])),
        sec("Try it: a decode step on this laptop, or any device",
            p("The two device numbers are the ones journal 047 <i>measured</i> on this machine. Change them to see another device. The model summaries are computed by the repo's own <code>budget.py</code> on <code>SCALE_300M</code> and on Qwen3-1.7B's real config."),
            widget("budget", "Bytes, FLOPs, floor and intensity of one decode step")),
        sec("What was measured", table(["", "Value"], [
            ["copy bandwidth, this laptop (MPS)", "213.4 GB/s"], ["fp32 matmul, this laptop", "6.81 TFLOP/s"],
            ["<code>SCALE_300M</code>, fp32, context 256, one sequence: bytes the step must move", "1,355,078,656"],
            ["…its floor", "6.35 ms (≤ 157 tokens/s)"], ["…the arithmetic alone", "0.038 ms (167× slack)"], ["intensity against the ridge", "0.19 FLOP/byte against 31.9"],
            ["floor at batch 64 against batch 1", "7.90 ms: only 1.24× for 64× the tokens"],
            ["intensity ceiling at context 1024", "13.4: below the ridge, so no batch size makes decode compute-bound"],
            ["a MoE's bytes with 2 experts touched against all 8", "500 MB against 1,350 MB (2.70×)"]]),
            measured_note(tag("measured") + " one run, one laptop, 2026-11-25 (journal 047). Every time here is a <i>floor</i>, not a measured step. The two corrections below changed how to read them.")),
        sec("What went wrong, and what was corrected later",
            wrong(["<b>A bug in existing code, found and fixed.</b> <code>check_capacity.estimate_params</code> omitted MLA's <code>w_q</code>, so it under-counted MLA models. It had only ever been checked against GQA.",
                   "<b>The batch-1 floor was too loose</b> (corrected in step 3): it read all eight experts, but one token touches only its top 2. The batch-1 floor is about <b>2.35 ms</b>, not 6.35.",
                   "<b>The copy probe is not a strict ceiling</b> (corrected in step 7): a read-only matrix-vector product streamed at least 238 GB/s against the probe's 218. Every \"floor\" is a reference level, not a proven bound."])),
    ]),
    qa=[("Why does batching help decode so much, up to a point?", "The weights are read once per step whatever the batch, so B sequences share that cost. The KV cache is read per sequence, so it does not amortize. Once KV traffic dominates, adding batch stops helping."),
        ("Can a model have an intensity ceiling below the ridge?", "Yes: the ceiling is FLOPs per token divided by KV bytes per sequence. If that is below the device's ridge point (as at context 1024 on our model), no batch size makes decode compute-bound."),
        ("Why is a MoE's byte count not its active parameters' byte count?", "A step reads the dense weights plus every expert <i>some token in the batch</i> chose. At batch 1 that is 2 experts per layer; at larger batches it approaches all of them.")],
))

# ---------------------------------------------------------------------------------------------------------- 3 (048)
L.append(dict(
    n=3, slug="benchmark-harness-and-baseline", task="3", entry="048", journal="048-the-benchmark-harness-and-the-baseline.md",
    math="048-percentiles-queues-and-the-baseline.md", verify="verify_048_percentiles_queues_and_the_baseline.py",
    title="The benchmark harness and the baseline", date="2026-11-25", phase=0, tests=687,
    question="Every later task claims to make inference faster or cheaper. A claim is only as good as the number it is measured against. What does \"the latency of a request\" mean, how do you measure it without lying, and what is today's generate() actually doing?",
    headline="Open loop changes the answer: the same request has a 60.6 ms TTFT closed-loop and a 3.73 s p99 under Poisson arrivals at 55% load, 61× larger, with the work per request unchanged.",
    **{"try": "paste latencies for percentiles; feed a queue arrivals and watch the wait grow"},
    code=[("qwenmoe/infer/bench.py", "percentiles, TTFT/TPOT/ITL, goodput"), ("qwenmoe/infer/workload.py", "a workload is a file"), ("qwenmoe/infer/backends.py", "the baseline: today's generate()")],
    body="\n".join([
        sec("The idea",
            p("A <b>workload</b> is a file: an arrival process, prompt and output length distributions, a seed. The same file gives the same requests at the same offsets, so two systems can be compared on identical work. "
              "The harness replays it and records, per request, its arrival, start, every token time and finish."),
            terms([("TTFT", "time to first token, from <i>arrival</i> (so it includes waiting in line)"), ("TPOT", "average gap between tokens after the first"), ("ITL", "each individual gap; a stall shows up here, not in TPOT"),
                   ("p50 / p95 / p99", "the value this fraction of requests stayed under; p99 is what 1 in 100 exceeds"), ("open loop", "requests arrive on a schedule that ignores whether earlier ones finished"),
                   ("closed loop", "a client sends its next request only after the previous reply"), ("goodput", "throughput of requests that met a stated TTFT and TPOT target")])),
        sec("Try it: percentiles, and when a tail is real", widget("percentiles", "Percentiles by linear interpolation (the NumPy default)")),
        sec("Try it: a queue", p("One server, requests arriving on a schedule, each taking the same service time. Lindley's recursion is one line: <code>start = max(arrival, previous finish)</code>. Arrivals every second into a server that needs two seconds each make the wait grow by a second per request."),
            widget("queue", "Lindley's recursion, and the Pollaczek-Khinchine mean wait")),
        sec("What was measured", p("Our 300M checkpoint, MPS, fp32, greedy, 48 output tokens, closed loop, 22 requests per cell."),
            table(["Prompt", "KV cache", "TPOT p50", "tokens/s", "e2e p50"], [["16", "off", "55.3 ms", "17.0", "2.655 s"], ["16", "on", "24.9 ms", "39.2", "1.223 s"], ["64", "off", "64.0 ms", "14.4", "3.106 s"],
                                                                         ["64", "on", "25.2 ms", "38.3", "1.251 s"], ["192", "off", "96.1 ms", "10.4", "4.601 s"], ["192", "on", "25.5 ms", "37.3", "1.285 s"]], num=(2, 3, 4)),
            p("The cache removes decode's dependence on prompt length (cached TPOT moves under 3% across a 12× change). Cached decode sits <b>4× to 11× above the memory floor</b>: at batch 1 the limit is overhead, not bandwidth."),
            p("<b>Open loop against the same server</b> (prompt 64, 105 requests, Poisson arrivals):"),
            table(["Run", "load ρ", "mean wait", "TTFT p50", "TTFT p99", "good of 100"], [["rho50", "0.55", "0.49 s", "0.23 s", "3.73 s", "79"], ["lam060", "0.87", "1.91 s", "1.72 s", "4.87 s", "29"], ["rho90", "0.97", "3.40 s", "2.17 s", "9.29 s", "24"]], num=(1, 2, 3, 4, 5)),
            callout("Offering more made <b>goodput fall</b> (0.288 → 0.149 requests/s): the server answered everything, late. The closed-loop TTFT p50 for the same request was 60.6 ms.", "warn"),
            measured_note(tag("measured") + " journal 048; the machine drifted 18% between two runs of the same cell in one session, so numbers from different sessions are not comparable. SLO for goodput (TTFT ≤ 1.0 s, TPOT ≤ 0.05 s) was chosen, not derived.")),
        sec("What went wrong",
            wrong(["<b>I picked the \"90% load\" rate from the wrong service time.</b> A request took 1.49 s in the open-loop session, not the closed-loop 1.25 s, so the realised load was 0.97. The directory keeps its name; the table shows what happened.",
                   "<b>My first explanation was wrong.</b> I read the longer service time as \"the server runs slower after idling\". Re-running a <i>closed-loop</i> cell gave +18.4% with the same code: the machine had drifted. Lesson: re-measure the baseline in the same session as the thing compared with.",
                   "<b>A number typed from memory</b> (2.357 ms for a floor the arithmetic gives as 2.354). The verify script's assertion caught it.",
                   "<b>The theory was not \"confirmed\".</b> The Pollaczek-Khinchine long-run waits (0.94, 5.2, 26 s) were all above the measured ones, which is what a short run from an empty queue predicts: the data is consistent with the theory but cannot test it."])),
    ]),
    qa=[("Why can p99 be misleading with 30 requests?", "A percentile is only <i>resolved</i> once about 1/(1 − q/100) samples stand behind it: 20 for p95 and 100 for p99. With fewer, the top sample alone decides it, so it is just the maximum."),
        ("Why does open loop give a different TTFT from closed loop for the same request?", "Closed loop never lets a queue form: the next request waits for the previous reply. Open loop lets arrivals pile up, so TTFT includes time in line. The work per request is identical; the queue is not."),
        ("Why did goodput fall when more was offered?", "Past saturation every extra request lengthens the queue, so more requests miss the TTFT target. Throughput can rise while the share that is <i>good</i> falls.")],
))

# ---------------------------------------------------------------------------------------------------------- 4 (049)
L.append(dict(
    n=4, slug="where-a-decode-step-goes", task="5", entry="049", journal="049-where-the-decode-step-goes.md",
    math="049-where-the-decode-step-goes.md", verify="verify_049_where_the_decode_step_goes.py",
    title="Where a decode step goes", date="2026-11-25", phase=0, tests=687,
    question="The memory floor says a step could take 2.35 ms and it takes about 30. A fix aimed at the wrong thing (a faster kernel, a smaller cache) does nothing if the time is not in kernels. So where does one decode step go?",
    headline="The model makes 60 host-device syncs per step, about 38% of it. The host, not the memory, sets the pace: bandwidth was never the limit at batch 1.",
    **{"try": "remove the syncs, or make an operator cheaper, and see what the step becomes"},
    code=[("scripts/profile_decode.py", "the profiler (laptop half of task 5)")],
    body="\n".join([
        sec("The idea",
            p("The Python process on the CPU (the <b>host</b>) tells the GPU (the <b>device</b>) to run each operator. Issuing one takes a few microseconds and returns at once; the device runs it later. "
              "A <b>sync</b> is any point where the host needs a value <i>back</i> (<code>.item()</code>, a data-dependent shape): it must wait for everything queued, which stalls the pipeline. A step is <b>host-bound</b> when the host's issuing and waiting, not the device's arithmetic or memory, set its pace."),
            p("<b>Scope:</b> only the laptop half of task 5 was done. The GPU half (CUDA, <code>torch.compile</code>, CUDA graphs) needs a rented GPU and is not attempted; the profiler on MPS shows the host side only.")),
        sec("Try it: the step's budget", widget("stepbudget", "Estimate = count × cost (the journal's own method)")),
        sec("What was measured", p("Our checkpoint, MPS, fp32, one sequence, 32 steps × 5 repeats."),
            table(["Timing", "p50"], [["step, ending with a wait for the device", "29.71 ms"], ["until <code>forward</code> + argmax returned (no wait)", "29.13 ms (98.0%)"],
                                      ["memory floor, top-2 experts", "2.35 ms"], ["…with the re-stacking traffic", "5.01 ms"]], num=(1,)),
            p("The measured step is 12.6× the plain floor. Per MoE layer, <code>dispatch_batched</code> makes 6 syncs (two <code>bincount</code> calls of 2 each, one <code>.item()</code>, one <code>nonzero</code>): <b>6 × 10 layers = 60</b>, equal to the whole-step profile."),
            measured_note(tag("measured") + " counts and per-op costs, journal 049. The 38% and 20% are <b>estimates</b> (count × latency), the rest is not separated. Lines need not be additive.")),
        sec("What went wrong",
            wrong(["<b>My first sync count was wrong by a factor of two.</b> The profiler reported 120; I had counted both <code>aten::item</code> and the <code>_local_scalar_dense</code> it calls. The real number is 60.",
                   "<b>My first read of the hooked table would have been wrong.</b> Embedding, LM head and final norm each showed ~0.2 ms. That is the cost of one <i>wait</i>, not of the module: unresolved, not cheap.",
                   "<b>A fourth number typed from memory</b> (5.00 ms; the arithmetic gives 5.006). A memory note now records the rule: derive expected values, never recall them."])),
        sec("What this changed", p("A sync-free MoE path at small batch is the first thing worth trying (step 17 measures it). Removing the syncs alone, with nothing else changing, would make the step 1.62× faster: an upper bound, not a prediction.")),
    ]),
    qa=[("What is a sync and why is it expensive?", "A point where the host must wait for the device to finish everything queued, to read a value back. It costs about 0.19 ms here even when nothing is queued behind it, because the pipeline stalls."),
        ("If the step is 12.6× the floor, why not just make the kernels faster?", "The device is done 0.6 ms after the host finishes issuing. The time is in issuing and waiting, not in the kernels' arithmetic or memory traffic."),
        ("Does this mean MoE inference is always host-bound?", "No. Step 7 shows the same measurement on a dense 1.7B model, where the bytes dominate and the host needs only 13% of the step.")],
))

# ---------------------------------------------------------------------------------------------------------- 5 (050)
L.append(dict(
    n=5, slug="positions-and-padding-masks", task="6", entry="050", journal="050-per-row-positions-and-padding-masks.md",
    math="050-ragged-batches-positions-and-masks.md", verify="verify_050_ragged_batches_positions_and_masks.py",
    title="Positions and padding masks", date="2026-11-25", phase=1, tests=728,
    question="Decoding several prompts at once needs a rectangle, so short prompts are padded. How does the model avoid treating padding as text, and does each row still get the answer it would get alone?",
    headline="For a left-padded batch you need only the mask: RoPE and ALiBi depend on position differences, so a shift changes nothing. Dropping the mask gives errors of ~0.09.",
    **{"try": "type prompt lengths and see each row's positions and what each token may attend to"},
    code=[("qwenmoe/model/attention.py", "build_padding_mask"), ("qwenmoe/model/transformer.py", "forward(positions=, attn_mask=)"), ("tests/fixtures/pre_task6_forward_golden.pt", "the recorded pre-change outputs")],
    body="\n".join([
        sec("The idea",
            p("<b>Left-padding</b> puts the filler tokens first, so every row's last real token sits in the same column and decoding can continue in lock-step. Each row then needs two things: <b>positions</b> "
              "(the index RoPE or ALiBi uses: <code>column − pad</code>, so each row's first real token is position 0) and a <b>mask</b> that hides its padding."),
            terms([("additive mask", "added to the attention scores before softmax: 0 to allow, −∞ to forbid"), ("relative position encoding", "one where a score depends only on the <i>difference</i> of two positions: RoPE and ALiBi are, NoPE has none"),
                   ("column order", "the order tokens sit in the cache; causality is a fact about it")]),
            callout("<b>A finding that corrected the design.</b> The spec said a batch of different-length prompts needs per-row positions <i>and</i> a mask. For a <b>left-padded</b> batch it needs <b>only the mask</b>: shifting a whole row by a constant changes no difference between positions. "
                    "Per-row positions matter in the <i>other</i> layout, rows of different true length decoding in one step, which is what the engine does.", "ok")),
        sec("Try it: a ragged batch", widget("padding", "Positions per token and the attention rule of one row")),
        sec("What was measured",
            table(["Check", "Result"], [["absent ⇒ unchanged: recorded outputs, 5 variants × 5 runs", "<code>torch.equal</code> on <b>25 of 25</b> tensors"],
                                        ["per-row positions against a shared <code>arange</code>, left-padded", "agree to ~1e-7"], ["dropping the mask", "errors ~0.09 (GQA), ~0.004 (MLA)"],
                                        ["rows of different true length decoding together, shared position", "row 1's logits off by <b>11</b> (GQA+RoPE), 0.99 (MLA)"], ["…with its own position", "agree to ~4e-6"]]),
            measured_note(tag("measured") + " journal 050, torch 2.13.0. \"Absent ⇒ unchanged\" is pinned against the real past: the model's outputs were recorded <i>before</i> touching it.")),
        sec("What went wrong",
            wrong(["<b>A claim I had to take back.</b> I believed a fully-masked attention row yields NaN that poisons later layers. On torch 2.13.0 the fused kernel returns finite zeros; only an explicit softmax gives NaN. The helper's \"a padded query sees itself\" rule stays as a defensive choice, and its docstring now says so.",
                   "<b>243 documentation line-anchors moved</b> because the edited files shifted; they were remapped mechanically and every before/after pair I could compare lands on the same source line."])),
    ]),
    qa=[("Why does a left-padded batch need no per-row positions?", "RoPE and ALiBi use only differences between positions. Shifting a whole row by its pad count changes none of them, so a shared arange gives the same attention scores."),
        ("Then when do per-row positions matter?", "When rows of different true length are decoded in the same step (the engine's case): each row's new token is at a different position, so a shared position gives the wrong rotation."),
        ("Why test against outputs recorded before the change?", "\"Default off ⇒ unchanged\" is only a claim until it is compared with what the code actually produced before. Recording first makes the test unable to pass by accident.")],
))

# ---------------------------------------------------------------------------------------------------------- 6 (051)
L.append(dict(
    n=6, slug="moe-routing-ignores-padding", task="7", entry="051", journal="051-moe-routing-ignores-padding.md",
    math="051-moe-ignores-padding.md", verify="verify_051_moe_ignores_padding.py",
    title="MoE routing ignores padding", date="2026-11-25", phase=1, tests=744,
    question="Step 5 let a batch carry padding without changing a real row's output. But a Mixture-of-Experts layer is not just a function of its tokens: it keeps statistics and a balancer, and its cost depends on which experts are chosen. Does padding stay harmless there?",
    headline="The assumed failure does not exist here (no expert-capacity limit, so a pad cannot evict a real token), but padding silently corrupts load counts, the balancer, the aux loss and the experts read.",
    **{"try": "pad one token and see how many experts a step must read"},
    code=[("qwenmoe/model/moe.py", "MoELayer.forward(token_mask=)")],
    body="\n".join([
        sec("The idea",
            p("A <b>router</b> scores every expert for a token and the top <i>k</i> are chosen. In a dense model a pad token wastes arithmetic and nothing else. In a MoE it also takes part in the routing statistics, and each expert's weights are read only when some token picks it. "
              "<code>MoELayer.forward</code> gained <code>token_mask</code> (<code>None</code> = every token real = the original code): masked positions are dropped <b>before the router</b>, take no part in the load counts, the balancer update, the aux loss or the expert reads, and get exact zeros back."),
            callout("<b>The task text assumed a failure that does not exist here, and the real one is different.</b> It asked for a MoE config with capacity pressure so a leak shows. This repo has <b>no expert-capacity limit</b> (checked), so a pad cannot evict a real token, and real tokens' outputs are the same with or without the mask (1.2e-07). "
                    "What padding <i>does</i> leak into was reproduced on the unmodified code.", "warn")),
        sec("What padding leaked into (a tiny layer, unmodified code)", table(["Quantity", "With 6 pads", "Unpadded / masked"], [
            ["load counts", "42", "30 (28.6% of the routed load was padding)"], ["imbalance factor (the six identical pads pile onto two experts)", "2.29", "1.60"],
            ["loss-free bias after one training step", "4 of 8 entries differ", "identical"], ["aux loss", "0.021571", "0.020259 (padding added 6.5%)"],
            ["experts read: one real token among 7 pads", "3", "2"]], num=()),
            measured_note(tag("measured") + " journal 051 (computed on a tiny layer with real code). With the mask the four quantities equal the unpadded run exactly (counts, bias) or to 1e-7 (aux loss).")),
        sec("Try it: how many experts does padding make a step read?",
            p("Under <i>uniform</i> routing, T tokens each picking k of N experts read an expected <b>N(1 − (1 − k/N)<sup>T</sup>)</b> distinct experts. That is an estimate of the scale, not of any checkpoint (step 17 measures real routing)."),
            widget("experts", "Experts read, with and without the mask")),
        sec("What went wrong", wrong(["<b>The task text's premise was false.</b> I checked the repo for a capacity limit before building a test around one; there is none. The test targets what <i>does</i> leak.",
                                      "<b>\"Absent ⇒ unchanged\" had to be re-proved</b> after the MoE body moved into a helper: the outputs recorded before step 5 are still <code>torch.equal</code> on 25 of 25 tensors."])),
    ]),
    qa=[("Why is padding invisible in a dense model?", "A dense model has no load statistics, no balancer and no per-expert weights that are read only when chosen. A pad wastes arithmetic and nothing else."),
        ("Why does padding make a MoE step read more experts?", "Each pad token is routed to experts like a real one, so more distinct experts are touched and their weights must be read: for the same real work, 3.6–4× the expert bytes at the extreme."),
        ("Why drop padding before the router instead of masking the output?", "Dropping before the router keeps the pads out of every statistic and every read. Masking the output would still count them.")],
))

# ---------------------------------------------------------------------------------------------------------- 7 (052)
L.append(dict(
    n=7, slug="a-real-model-through-the-same-engine", task="8a", entry="052", journal="052-a-real-model-through-the-same-engine.md",
    math="052-a-real-model-through-the-same-engine.md", verify="verify_052_a_real_model_through_the_same_engine.py",
    title="A real model through the same engine", date="2026-11-25", phase=1, tests=828,
    question="Our own checkpoints are small and weakly trained. A pretrained model of about a billion parameters is a better subject for studying inference. Can it run through the same code, and what does it change about the conclusions?",
    headline="Qwen3-1.7B matches our logits bit for bit, then shows the roofline holding at 1.29× its floor where our MoE runs 11× above: what looked like \"MoE overhead\" is partly small-model overhead.",
    **{"try": "slide the weight bytes and see when a step stops being host-bound"},
    code=[("qwenmoe/infer/hf_import.py", "a pretrained dense Qwen3 into ModelConfig(ffn_type=\"dense\")")],
    body="\n".join([
        sec("The idea",
            p("From here on every topic gets <b>two parts</b>: Part A on our 300M MoE and Part B on one pretrained model at small scale (the spec's Requirement 15). The differing configurations are the point: Part B says what carries over, what does not, and what does not apply to a dense model."),
            p("<b>Qwen3-1.7B</b> (open weights, dense, 1,720,574,976 parameters) was chosen because its attention is already ours: GQA, per-head QK-norm, RMSNorm, rotate-half RoPE, tied embeddings. The only structural difference is a dense FFN, so the only model change is <code>ModelConfig.ffn_type=\"dense\"</code> (default <code>\"moe\"</code>, bit-identical).")),
        sec("Correct on the real weights",
            ul(["In fp32 our logits equal <code>transformers</code>' <b>bit for bit</b> (max error 0.0, logit scale ~29–33) and 24 greedy tokens are identical, on 3 prompts. Parameter count: hand = analytic = built = 1,720,574,976.",
                "<b>A comparison that reads 0.0 could be blind, so it was probed:</b> one weight +1e-3 gives 4.5e-05, one norm gain ×1.0001 gives 4.7e-04, ours-fp32 against <code>transformers</code>-bf16 gives 1.7."])),
        sec("What was measured: tasks 3 and 5 on both models, one session",
            table(["", "Our 300M MoE", "Qwen3-1.7B (dense)"], [["TPOT p50, cached, prompt 64", "25.25 ms", "40.91 ms"], ["memory floor, batch 1", "2.30 ms (top-2) / 6.19 ms (all 8)", "31.60 ms"],
                                                              ["measured ÷ floor", "<b>10.98× / 4.08×</b>", "<b>1.29×</b>"], ["host-device syncs per step", "60", "<b>0</b>"],
                                                              ["host finished issuing after", "98% of the step", "<b>13%</b> of the step"], ["KV bytes per token (fp32)", "20,480", "229,376 (11.2×)"]]),
            measured_note(tag("measured") + " journal 052, one session on one laptop.")),
        sec("Try it: which one sets the pace?",
            p("A step cannot be faster than its memory floor or than the host's time to issue and wait. A first model is <b>step ≈ max(floor, host time)</b>. It is a simplification (on Qwen3 it predicts 31.6 ms against a measured 40.91), but it shows <i>which</i> of the two to attack."),
            widget("regime", "Floor against host time, as the weight bytes grow")),
        sec("What went wrong, and what it corrected",
            wrong(["<b>What I called \"MoE overhead\" in step 4 is partly <i>small-model</i> overhead.</b> The 1.7B model has 31 ms of real weight traffic for the host to hide behind; our small MoE has 2–6 ms to hide 60 syncs behind. The syncs themselves are MoE-specific; how visible they are is not.",
                   "<b>The copy-bandwidth probe is not a ceiling.</b> The real model's LM head streamed at least 238 GB/s against the probe's 218; steps 2–4 now say so.",
                   "<b>The idea came from the project's owner, not the spec</b> (\"a pretrained ~1B model would be more aligned\"). It became Requirement 15 and changed every later step."])),
    ]),
    qa=[("Why was Qwen3-1.7B a good second subject?", "Its attention matches ours exactly (GQA, QK-norm, RMSNorm, RoPE, tied embeddings), so only the FFN differs. That makes a bit-for-bit logit comparison possible."),
        ("Why does Qwen3 run at 1.29× its floor and our MoE at 11×?", "Qwen3's step has 31 ms of weight traffic and needs 5.4 ms of host time to queue it: the bytes dominate. Our step has 2–6 ms of traffic and 60 sync round-trips: the overhead dominates."),
        ("A comparison reads 0.0 error. Is that proof?", "Not by itself: a blind comparison also reads 0.0. It was probed by perturbing one weight and one norm gain and checking the comparison saw them.")],
))

# ---------------------------------------------------------------------------------------------------------- 8 (053)
L.append(dict(
    n=8, slug="batched-generation", task="8", entry="053", journal="053-batched-generation.md",
    math="053-batched-generation.md", verify="verify_053_batched_generation.py",
    title="Batched generation", date="2026-11-25", phase=2, tests=831,
    question="Put B prompts through the model together. Each row must get what it would get alone, and B rows should cost much less than B times one row. How much less, and what does the padding cost?",
    headline="32 sequences give 11.7× the throughput for 2.5× the step time on our MoE, but the roofline predicted a flat step on Qwen3 and was wrong: it rose 1.66×.",
    **{"try": "type prompt lengths; see how many slots are padding"},
    code=[("qwenmoe/infer/batch.py", "generate_batch"), ("scripts/bench_batch.py", "tokens/s against batch size"), ("scripts/probe_skinny_matmul.py", "one weight-streaming matmul against row count")],
    body="\n".join([
        sec("The idea",
            p("<b>Static batching</b>: B prompts generated together from start to finish; nobody joins or leaves midway. Shorter prompts are left-padded (step 5). A <b>slot</b> is one token position pushed through the model, and a padded slot costs the same as a real one. "
              "The fraction of slots wasted is <b>(W − mean) / (W + N − 1)</b>, with W the padded width and N the new tokens."),
            p("It must be <b>correct first</b>: on both models a ragged batch of four prompts returns, row for row, exactly what <code>generate()</code> returns for each prompt alone (greedy).")),
        sec("Try it: how much of a batch is padding?", widget("waste", "Slots, padding and the waste formula"),
            p("Padding waste <i>rises</i> with the batch size: the longest of B random prompts is longer the larger B is. Measured on uniform 32–128 prompts: 21.7% of slots at B=2 and 33.6% at B=32 (the formula's limit is ~30%; the 33.6% is one seed).")),
        sec("What was measured: tokens per second against batch size",
            p(tag("measured") + " <b>Part A, our 300M MoE</b> (equal 64-token prompts, 32 new tokens, fp32, MPS)"),
            table(["B", "step", "tokens/s", "speedup", "efficiency", "step ÷ floor"], [["1", "32.35 ms", "29.4", "1.00", "100%", "14.2"], ["2", "36.83 ms", "50.8", "1.73", "86%", "11.3"], ["4", "52.54 ms", "72.5", "2.47", "62%", "11.6"],
                                                                             ["8", "70.06 ms", "108.3", "3.69", "46%", "12.4"], ["16", "74.08 ms", "203.3", "6.92", "43%", "12.0"], ["32", "80.75 ms", "343.7", "11.70", "37%", "12.7"]], num=(0, 1, 2, 3, 4, 5)),
            p("Batching works but not linearly, and the step stays <b>11–14× above its memory floor at every B</b>: the step is host-bound, so more rows add bytes on top of a large fixed cost."),
            p(tag("measured") + " <b>Part B, Qwen3-1.7B</b> (dense)"),
            table(["B", "step", "tokens/s", "speedup", "step ÷ floor"], [["1", "55.13 ms", "17.1", "1.00", "1.76"], ["2", "55.37 ms", "31.9", "1.86", "1.76"], ["4", "65.64 ms", "51.2", "2.99", "2.08"], ["8", "105.00 ms", "64.7", "3.78", "3.29"], ["16", "91.26 ms", "119.0", "6.95", "2.80"]], num=(0, 1, 2, 3, 4)),
            callout("<b>The roofline predicted a flat step (31.3 → 32.5 ms) and was wrong.</b> The step rose 1.66× and B=8 was <i>slower</i> than B=16. A microbenchmark of one weight-streaming matmul shows the same irregular shape: consistent with the cause, not a proof of it.", "bad"),
            measured_note("Cells that could not be measured are listed, not hidden: Qwen3 at B=32 (2.3 GiB of logits next to 6.9 GB of weights on a 24 GB machine already swapping) and one Qwen3 ragged cell whose 2.1 s step reproduced twice and then did not follow any parameter.")),
        sec("What went wrong",
            wrong(["<b>My roofline prediction for Qwen3 was wrong, and I had written \"flat\" with confidence.</b> The floor is flat; the step is not. The microbenchmark was added because the disagreement needed a candidate, and it supplies one, not a proof.",
                   "<b>Contaminated cells, caught by their shape.</b> The first Qwen3 sweep gave a <i>negative</i> step time and 6–30 s steps with 13.5 of 14.3 GB of swap in use. I reran on a quieter machine and kept the first run for comparison: the same cells differ by up to 35%.",
                   "<b>A cell I cannot explain</b> (a 2.1 s step that follows the machine's state, not B or width). Cause not found; excluded from every conclusion.",
                   "<b>Comparing sessions.</b> The same <code>generate()</code> measured 1.29× its floor one session and 1.53× the next (+17%, same code). Only within-session ratios are trusted.",
                   "<b>A recalled number, the sixth time</b> (47.84 ms asserted for a median that computes to 47.80)."])),
    ]),
    qa=[("Why does padding waste grow with batch size?", "The padded width W is the longest prompt in the batch; the more prompts, the longer the longest one tends to be, so each shorter row carries more padding."),
        ("Why can a host-bound model still gain 11.7× from batching?", "The 60 syncs and the launch costs do not multiply by B, so 32 rows share one fixed cost. The step grows only 2.5× for 32× the tokens."),
        ("The roofline said flat and the step rose. What does that teach?", "A roofline gives a floor, not a prediction. Real kernels are not equally efficient at every row count; measure before believing it.")],
))

# ---------------------------------------------------------------------------------------------------------- 9 (054)
L.append(dict(
    n=9, slug="paged-kv-cache", task="9", entry="054", journal="054-paged-kv-cache.md",
    math="054-paged-kv-cache.md", verify="verify_054_paged_kv_cache.py",
    title="The paged KV cache", date="2026-11-25", phase=2, tests=897,
    question="A contiguous cache copies its whole prefix every step and pads a batch to the longest sequence; reserving the maximum length per sequence is worse. Can memory be handed out in blocks, return exactly the same K and V, and what does it cost?",
    headline="Paging at 16-token blocks reserves 1.065× the live KV (against 1.82× padding to the longest, 2.17× reserving the maximum), at a cost of 2–8% per decode step for the gather.",
    **{"try": "change the block size and see the memory trade"},
    code=[("qwenmoe/infer/paged_cache.py", "BlockPool, BlockTable, PagedLayerKVCache"), ("scripts/bench_paged.py", "memory table and per-layer append cost")],
    body="\n".join([
        sec("The idea",
            p("Cut KV memory into fixed <b>blocks</b> of <i>b</i> tokens and give each sequence a <b>block table</b>: a list of block ids. Token position <i>p</i> lives in <code>blocks[p // b]</code> at offset <code>p % b</code>. A sequence holds ⌈length / b⌉ blocks and wastes at most <b>b − 1</b> slots (on average (b − 1)/2)."),
            flow([("new k, v", "(B, Hkv, new, d)"), ("write real tokens only", "pads are not stored"), ("per-layer storage", "blocks of b tokens"), ("gather the prefix", "left-aligned, zeros before"), ("Attention, unchanged", "same contiguous (k, v)")]),
            p("<code>Attention</code> and <code>MLAAttention</code> needed <b>no change</b>: the cache returns an ordinary contiguous (k, v). It is the <i>gather-then-attend</i> design, not paging itself, that costs time; a fused kernel would read the blocks in place (not built; step 19 compares with an engine that has one).")),
        sec("Try it: reserved against live memory", widget("paged", "64 mixed-length sequences from journal 054 (or your own)")),
        sec("What was measured",
            p(tag("computed") + " memory, exact (64 mixed-length sequences, mean 117.8 tokens): reserved ÷ live"),
            table(["scheme", "reserved ÷ live", "ours (max_seq_len 256)", "Qwen3 (cap 4096)"], [["reserve <code>max_seq_len</code> per sequence", "<code>max_seq_len / mean</code>", "2.17× (335.5 MB)", "34.8× (60,130 MB)"],
                                                                                         ["one tensor padded to the longest", "<code>max / mean</code>", "1.82× (280.5 MB)", "1.82× (3,141.5 MB)"], ["<b>paged, block size 16</b>", "≈ 1 + 15/(2·mean)", "<b>1.065×</b> (164.5 MB)", "<b>1.065×</b> (1,842.3 MB)"]]),
            p("The ratios do not depend on the model (bytes per token cancel); the absolute bytes do (20,480 B per token ours, 229,376 Qwen3). Qwen3's 34.8× is an artifact of the 4096 cap I gave the importer."),
            p(tag("measured") + " what the simple gather costs: a decode step is <b>+5.8% / +2.0%</b> slower (ours, B=1 / B=8; the second is inside the noise) and <b>+8.4% / +6.1%</b> (Qwen3). Per layer the paged append is 1.2–1.3× <code>torch.cat</code> at T=1024 and 2.5–3.9× at T=64: a roughly fixed 60–150 µs per layer, not bytes."),
            measured_note("journal 054, one loaded laptop (9–13 GB of swap), the two caches alternated in one process so load hits both alike.")),
        sec("What went wrong",
            wrong(["<b>My first <code>begin_step</code> cost about 0.8 ms per step</b> (index tensors built on the device, a <code>.max()</code> read back): 0.3 ms after building them on the CPU, 0.17 ms in the final code.",
                   "<b>The gather did an extra pass.</b> Zeroing pad columns with <code>masked_fill_</code> rewrote the whole result. Pointing pad columns at one never-written slot gives zeros for free: append at T=1024 fell from 669 to 288 µs.",
                   "<b>A test guard fired on itself</b> (a random-loop test asserted that <code>OutOfBlocks</code> was exercised and for seed 0 it never was).",
                   "<b>The tests were mutation-checked.</b> The first version went green at once, which proves nothing. Five planted bugs (right-aligned gather, an off-by-one in the slot offset, padding reading real data, ...) each make the tests fail.",
                   "<b>Two recalled numbers, again</b> (a token total of 7538 where the sum is 7542; +5.7% against +5.8%)."])),
    ]),
    qa=[("Why does paging save memory if the gather copies everything anyway?", "Two different things. <i>Storage</i> holds only live tokens plus at most b − 1 per sequence; the <i>gather</i> makes a temporary contiguous copy for one layer at a time. The contiguous cache holds its padded tensor permanently."),
        ("Why is block size a trade-off?", "Small blocks waste little memory but make tables and index tensors long. Large blocks waste up to b − 1 slots per sequence: 6.5% at b=16 here."),
        ("Is 1.065× what to expect in a real server?", "No: it is for this seeded snapshot. What transfers is the average waste of (b − 1)/2 slots per sequence.")],
))

# --------------------------------------------------------------------------------------------------------- 10 (055)
L.append(dict(
    n=10, slug="continuous-batching-engine", task="10", entry="055", journal="055-continuous-batching-engine.md",
    math="055-continuous-batching.md", verify="verify_055_continuous_batching.py",
    title="The continuous-batching engine", date="2026-11-25", phase=2, tests=952,
    question="Static batching forms a batch once: a row that finishes early keeps its slot, and a request that arrives mid-batch waits for the whole thing. What if the scheduler decided again at every iteration, and what does that actually buy?",
    headline="The engine has 13× lower TTFT and 2.9× the capacity of the baseline but only 0–11% more throughput than static batching, with worse per-token latency: it moves delay from the first token to the later ones.",
    **{"try": "run the same requests through a static server and a continuous one"},
    code=[("qwenmoe/infer/scheduler.py", "admission, preemption, cancellation"), ("qwenmoe/infer/engine.py", "Engine, PagedRunner"), ("qwenmoe/infer/request.py", "Request, SamplingParams")],
    body="\n".join([
        sec("The idea",
            p("<b>Continuous (iteration-level) batching</b>: the batch is re-formed at <i>every iteration</i>. A finished request leaves and a waiting one joins, with no draining. An <b>iteration</b> is one scheduling round: plan, prefill the newcomers, decode everyone else one token, sample."),
            flow([("arrivals", ""), ("waiting", "sorted by priority, arrival"), ("admit", "slot, token budget, blocks + headroom"), ("running", "decode one token per iteration"), ("finished", "blocks freed next iteration")]),
            p("When the block pool runs out the scheduler <b>preempts by recompute</b>: it evicts the worst unserved running request, frees its blocks and requeues it with its <i>original</i> arrival time; on return it re-prefills its prompt <i>and</i> its generated tokens. The engine never crashes and never touches another request's cache."),
            terms([("TTFT / TPOT", "time to first token / time per output token after the first"), ("admission", "moving a request from waiting to running: needs a sequence slot, token budget and pool blocks"), ("block headroom", "spare blocks kept free after each admission so running requests can grow")])),
        sec("Try it: static against continuous",
            p("Two slots. Each line is a request: when it arrives and how many tokens it makes. The default is the worked example of math doc 055: A makes 6 tokens, B 2, and C (2 tokens) arrives at t = 1. Token times are the start of the iteration that made them, as in the doc."),
            widget("scheduler", "The same requests, two servers")),
        sec("What was measured", p(tag("measured") + " <b>Part A, our 300M MoE</b> (60 requests per point, loaded machine, 64-token prompts and 48 new tokens)"),
            table(["req/s", "system", "tokens/s", "TTFT p50", "TPOT p50", "e2e p50", "e2e p95"], [["2.4", "baseline (one at a time)", "35.9", "26.5 s", "25.3 ms", "27.7 s", "48.2 s"], ["2.4", "static batching", "101.6", "1.26 s", "45.3 ms", "3.29 s", "4.27 s"],
                                                                                          ["2.4", "<b>engine</b>", "<b>106.2</b>", "<b>0.097 s</b>", "59.3 ms", "<b>2.86 s</b>", "<b>3.52 s</b>"], ["0.3", "static batching", "14.5", "0.266 s", "30.5 ms", "1.79 s", "2.93 s"], ["0.3", "engine", "14.5", "0.196 s", "46.0 ms", "2.39 s", "2.95 s"]], num=(0, 2, 3, 4, 5, 6)),
            p("The baseline saturates at 0.75 requests/s; the engine at 2.4/s delivers 2.9× that. <b>Its large, clear win is the first token</b> (TTFT p50 down 1.4× at 0.3/s to 13× at 2.4/s). Throughput is only 0% to +11% over static batching on this host-bound machine, per-token latency is <b>worse</b>, and <b>at light load the engine's end-to-end p50 is worse than static's</b> (2.39 s against 1.79 s)."),
            p("<b>Part B, Qwen3-1.7B</b> shows the same shape: at 0.8 req/s TTFT p50 is 0.107 s against static's 0.872 s (8×), TPOT 61.7 against 44.5 ms."),
            p("<b>Preemption by recompute</b> is cheap at this scale and I cannot resolve how cheap: tight pools lost 1.5% and 2.1% of throughput while re-prefilling 22% and 29% extra tokens, but the same configurations differed by 6% and 10% between two sessions. What is clear: a 24-block pool cost 35% of throughput through lost concurrency."),
            measured_note("journal 055. The \"engine is slower per token\" comes from concurrency (16 clients get 8.3× one client's tokens/s while each token takes 1.9× as long), not from scheduler overhead: alone, the engine costs what task 8's path costs.")),
        sec("What went wrong",
            wrong(["<b>The tests could not fail, three ways.</b> Mutation-checking (19 planted bugs) found three survivors: with two running requests, \"evict the best\" is indistinguishable from \"evict the worst\"; strict first-come-first-served masked the preemption rule; and at default init a tiny model's greedy tokens barely depend on context. I changed the shared helper to <code>init_std=0.6</code>, and step 8's own oracle turned out to have been weaker than it looked.",
                   "<b>Equivalent mutants, not gaps:</b> shifting decode positions by a constant cannot be caught, because RoPE and ALiBi use only position differences.",
                   "<b>A mutation script crashed and left a planted bug in place;</b> I caught it from an unexpected \"44 passed\". It now restores in a <code>finally</code>.",
                   "<b>My explanation of \"slower per token\" was a guess, then wrong.</b> I first read it as overhead; measured alone, the engine costs the same as <code>generate_batch</code> at B=1."])),
    ]),
    qa=[("Why does continuous batching improve TTFT so much?", "A newcomer is admitted at the next iteration instead of waiting for the whole batch to finish. The wait shows up as TTFT in static batching."),
        ("Why is throughput only a little better?", "On this host-bound machine a decode step barely grows with the batch, so there is little left to recover once static batching already has a full batch. Continuous batching mainly wins on latency and on not wasting slots when lengths vary."),
        ("Why recompute and not swap a preempted request's cache to the CPU?", "Recompute needs no CPU copy and no extra bookkeeping; swapping is out of scope for the first version.")],
))

# --------------------------------------------------------------------------------------------------------- 11 (056)
L.append(dict(
    n=11, slug="chunked-prefill", task="11", entry="056", journal="056-chunked-prefill.md",
    math="056-chunked-prefill.md", verify="verify_056_chunked_prefill.py",
    title="Chunked prefill", date="2026-11-26", phase=2, tests=997,
    question="A long prompt is still computed in one iteration, and every request decoding waits for it. Can the prompt be computed in chunks beside the decode rows, without changing a single output token, and what does the chunk size trade?",
    headline="Chunking cures head-of-line blocking on compute-bound Qwen3 (a 417 ms stall becomes 130 ms) but barely helps our host-bound MoE and costs it 11–37% of its throughput.",
    **{"try": "choose a chunk size and see the iterations, the stall and the long prompt's wait"},
    code=[("qwenmoe/infer/scheduler.py", "_plan_chunked"), ("qwenmoe/infer/engine.py", "PagedRunner.prefill")],
    body="\n".join([
        sec("The idea",
            p("<b>Head-of-line blocking</b>: requests that could make progress wait behind one long operation. <b>Chunked prefill</b> computes at most <i>c</i> tokens of a prompt per iteration and mixes those chunks with everyone else's decode rows. "
              "A request always has <i>uncomputed tokens</i>: a decode step is the case where one is left, a prefill chunk the case where many are. Decode rows are never starved: a prefilling request may use only the budget the decode rows do not need."),
            p("For each running request, in order of priority: <code>n = min(uncomputed, chunk, budget left − decode rows still queued)</code>. The engine samples a token only when a chunk reaches the end of the request's tokens."),
            terms([("stall", "an inter-token gap that overlaps a long prompt's prefill"), ("iteration cost model", "<b>a + b·m</b>: a fixed cost <i>a</i> per iteration plus <i>b</i> per token computed <i>m</i>")])),
        sec("Try it: one long prompt among decoders",
            p("D requests are decoding when a long prompt arrives. The cost model uses the constants the journal <i>fitted</i> on each model; edit them to see how the fixed cost decides whether chunking pays."),
            widget("chunk", "Chunk plan, stall and the long prompt's first token")),
        sec("What was measured",
            p(tag("measured") + " <b>Part B, Qwen3-1.7B: chunking cures head-of-line blocking.</b> A 480-token prompt prefills while four short requests decode (normal gap 46.9 ms)."),
            table(["chunk", "stall p50", "worst gap", "gaps in the stall", "long TTFT under load", "throughput"], [["off", "417.1 ms", "418.9 ms", "20", "0.37 s", "79.7 tok/s"], ["128", "171.5 ms", "175.7 ms", "64", "0.92 s", "−2.8%"], ["64", "129.5 ms", "135.9 ms", "140", "1.11 s", "−3.4%"]], num=(1, 2, 3, 4, 5)),
            p(tag("measured") + " <b>Part A, our 300M MoE: chunking barely helps and costs a lot.</b> The stall is 3.5× (158 ms against 45) but the best chunking shortens it only 17%, the worst gap does <b>not</b> fall, the long prompt's first token takes 4.5× longer at chunk 64 and 21× at chunk 16, and throughput falls 11% and 37%."),
            p("The cost model explains why: a prefill iteration costs a fixed <b>52 ms plus 0.31 ms per token</b> on ours (host-bound) against <b>33 ms plus 0.82 ms per token</b> on Qwen3 (compute-bound). At a 64-token chunk, 73% of ours's iteration is the fixed cost and 39% of Qwen3's."),
            callout("<b>A p99 would have hidden the stall.</b> Qwen3 with chunking off stalls only 0.54% of its gaps, so its p99 (55 ms) never sees the 417 ms stall. Turning chunking on makes the stall shorter and the p99 <i>worse</i> (55 → 132–171 ms) because the stalled gaps now exceed 1% of all gaps. A p99 over all gaps measures how <i>often</i> a stream stalls as much as how badly.", "warn"),
            measured_note("journal 056, one loaded laptop, one run per setting; 5 to 9 long prompts per setting, so these ratios are rough.")),
        sec("What went wrong",
            wrong(["<b>A scenario that could not happen.</b> My first mid-prompt-eviction test admitted a prompt that needed the whole pool; the scheduler correctly refused it (admission needs the whole prompt's blocks).",
                   "<b>Mutation checking found one real gap:</b> \"blocks needed ignores the chunk length\" survived because no test made a multi-block chunk meet a pool with too few blocks.",
                   "<b>Two wrong expectations of mine, caught by the verify script,</b> including \"11–21%\" for a model under-prediction that the script computes as 8%, 17% and 18%.",
                   "<b>I predicted chunking would help ours a little.</b> The full run showed none for the worst gap and a large throughput cost; the cost model made the reason measurable.",
                   "<b>The stall model under-predicts at small chunks on ours</b> (the measured gap stops falling at 130 ms while the model says ~107). Cause not found."])),
    ]),
    qa=[("Why not always chunk?", "It costs the long prompt its first-token time (3× on Qwen3, 4.5–21× on ours) and some throughput, and on a host-bound model it buys almost nothing. It is a trade, not a free fix."),
        ("How do I pick the chunk size?", "From the cost model: a short request's gap during a stall is about normal + a + b·c. Pick c so that meets your latency target, then check the fixed-cost fraction a/(a + b·c): above about a half, chunking mostly adds overhead."),
        ("Does chunking change outputs?", "No: every request is compared token for token with <code>generate()</code> alone, for chunk sizes 1 to 8, with ample and tight pools, including requests evicted mid-prompt.")],
))

# --------------------------------------------------------------------------------------------------------- 12 (057)
L.append(dict(
    n=12, slug="prefix-caching", task="12", entry="057", journal="057-prefix-caching.md",
    math="057-prefix-caching.md", verify="verify_057_prefix_caching.py",
    title="Prefix caching", date="2026-11-26", phase=2, tests=1046,
    question="Many prompts begin the same way: a system prompt, a few-shot preamble, the earlier turns of a chat. Their keys and values are already in memory. Can a new request take those blocks instead of computing them, without changing an output token, and how much does that save?",
    headline="The saving is exact and it is work, not time: prefill tokens fall by 160×(sharers−1), matching the workload's maximum to the token. Qwen3 shows it in TTFT (381 → 86 ms); our host-bound model does not.",
    **{"try": "compare two prompts block by block; compute the saving for a shared system prompt"},
    code=[("qwenmoe/infer/prefix_cache.py", "PrefixCache"), ("qwenmoe/infer/paged_cache.py", "BlockPool, copy-on-write")],
    body="\n".join([
        sec("The idea",
            p("Requests with the same leading tokens share the KV blocks those tokens fill. A block's keys and values depend on <b>every token before it</b>, so a block is identified by its tokens <b>and its parent</b>: key<sub>i</sub> = hash(key<sub>i−1</sub>, tokens<sub>i</sub>). Only <b>full</b> blocks are cached."),
            flow([("new request", ""), ("lookup", "walk full blocks, verify tokens + parent"), ("adopt", "refcount + 1, revive if idle"), ("compute the rest", "a prefill starting at token k"), ("register", "when a block fills")]),
            ul(["<b>A hit is verified, never trusted on the hash.</b> A candidate is accepted only if its stored tokens equal the asked-for ones <i>and</i> its parent is the entry the previous block matched. A collision costs a miss, never a wrong answer (the tests force every key to collide).",
                "<b>At least one token is always computed</b>: the next token is sampled from the last position's logits, and a cached block supplies keys and values, not logits. So the lookup is capped at (length − 1) // block-size blocks.",
                "<b>Idle cached blocks stay resident</b> and are reclaimed least-recently-released first, only when the pool needs a block. <b>Copy-on-write</b> protects a block that is shared or registered."])),
        sec("Try it: a hit, block by block", widget("prefix", "Which leading blocks does the new prompt share? And what does sharing save?")),
        sec("What was measured",
            p(tag("computed") + " <b>exact accounting</b> (our model: 192-token prompts, 60 requests per run, a 160-token shared prefix of 10 blocks of 16):"),
            table(["shared", "sharers", "prefill tokens, cache off", "cache on", "saved"], [["0", "0", "11,520", "11,520", "0%"], ["0.5", "29", "11,520", "7,040", "38.9%"], ["0.9", "56", "11,520", "2,720", "76.4%"]], num=(0, 1, 2, 3, 4)),
            p("11,520 − 160·(29 − 1) = 7,040 and 11,520 − 160·(56 − 1) = 2,720: the measured totals equal the maximum the workload allows, exactly."),
            p(tag("measured") + " <b>Qwen3 alone, TTFT against tokens cached:</b> 380.7 / 296.3 / 268.5 / 143.1 / 104.9 / 85.5 ms for 0 / 32 / 64 / 128 / 160 / 176 cached tokens, along the straight line journal 056's cost model predicts (within 16%). <b>Our model: no latency claim</b>: on this loaded machine the same cold prefill ranged 93–366 ms, and a control where the cache can never hit came out 20% \"faster\" with the cache on, from noise alone."),
            measured_note("journal 057, one loaded laptop. The savings in tokens are exact; every time is rough.")),
        sec("What went wrong",
            wrong(["<b>The eviction order was backwards.</b> Releasing a chain's blocks root first made the root the oldest idle block, so the first eviction stranded every descendant. In a deterministic churn experiment a shared prefix <b>never hit</b> (0 of 32 tokens); released leaf first it hits 24 of 32 every time. I noticed it while writing the failure-modes section, not from a test.",
                   "<b>My claim that two conditions \"interleave\" was wrong for our model.</b> The control showed 20% phantom gain from noise alone.",
                   "<b>My tests did not protect the fix I had just made:</b> the planted \"root first again\" bug survived all 47 tests, because the release-order test set the attribute explicitly and never checked the default. A churn test now does.",
                   "<b>A machine too loaded for our model's timings</b> (load average 5–7): 15 repetitions and the minimum as an estimator were still not monotone."])),
    ]),
    qa=[("Why include the parent in a block's key?", "A block's keys and values depend on all earlier tokens, so the same tokens after a different prefix hold different keys and values."),
        ("Is a hash collision dangerous?", "Not here: a hit is verified against stored tokens and the parent entry, so a collision is a miss."),
        ("Why does Qwen3 show the saving in time and our model not?", "Qwen3's prefill is compute-bound, so 160 saved tokens are worth real milliseconds. Ours is host-bound: 160 saved tokens are worth only ~50 ms, below this machine's noise. The work saved is real either way.")],
))

# --------------------------------------------------------------------------------------------------------- 13 (058)
STREAM_MARKUP = """
<div class="widget" data-title="Try it: a token that ends inside a character" style="gap:12px">
  <h3>Try it: a token can end inside a character</h3>
  <div class="controls" style="grid-template-columns:2fr 1fr">
    <label><span>Text</span><input id="utf-text" type="text" value="5&euro;! caf&eacute; &#x65E5;&#x672C; &#x1F60A;" autocomplete="off" spellcheck="false"></label>
    <label><span>Bytes per token</span><select id="utf-size"><option value="1" selected>1 (one token per byte)</option><option value="2">2</option><option value="3">3</option><option value="4">4</option></select></label>
  </div>
  <div class="tablewrap"><table><thead><tr><th>#</th><th>token's bytes</th><th>decoded alone</th><th>incremental stream shows</th></tr></thead><tbody id="utf-rows"></tbody></table></div>
  <div class="legend"><span><i style="background:var(--bad-bg)"></i>token broken on its own</span><span><i style="background:var(--held)"></i>nothing shown yet (waiting for the rest of the character)</span></div>
  <div class="outs"><div class="box2"><h4>Server that decodes each token alone</h4><div class="o" id="utf-naive"></div></div><div class="box2"><h4>Incremental detokenizer</h4><div class="o" id="utf-stream"></div></div></div>
  <p class="status" id="utf-summary" aria-live="polite"></p>
</div>
<div class="widget" data-title="Try it: a stop string that spans tokens" style="gap:12px">
  <h3>Try it: a stop string can span tokens</h3>
  <div class="row-btns" role="group" aria-label="Examples">
    <button class="alt" data-preset="stop">STOP across three pieces</button><button class="alt" data-preset="notstop">a prefix that is not a stop</button><button class="alt" data-preset="overlap">overlap: aab in aaab</button>
    <button class="alt" data-preset="endfirst">two strings: the match that ends first</button><button class="alt" data-preset="chat">a chat turn marker</button>
  </div>
  <div class="controls" style="grid-template-columns:1fr 2fr">
    <label><span>Stop strings (one per line)</span><textarea id="stops" spellcheck="false">STOP</textarea></label>
    <label><span>Pieces, separated by <code>|</code></span><input id="pieces" type="text" value="ab ST|O|P and more" autocomplete="off" spellcheck="false"></label>
  </div>
  <p class="note">Write <code>\\n</code> for a newline, <code>\\t</code> for a tab and <code>\\\\</code> for a backslash.</p>
  <p class="status" id="stop-error" style="color:var(--bad)"></p>
  <div class="tablewrap"><table><thead><tr><th>#</th><th>fed</th><th>held + fed</th><th>shown now</th><th>held back</th><th>stopped?</th></tr></thead><tbody id="stop-rows"></tbody></table></div>
  <div class="legend"><span><i style="background:var(--held)"></i>held back: might still become a stop string</span></div>
  <div class="outs"><div class="box2"><h4>Shown in total</h4><div class="o" id="stop-total"></div></div><div class="box2"><h4>The text cut at the first stop (the rule, one character at a time)</h4><div class="o" id="stop-ref"></div></div></div>
  <p class="status"><strong id="stop-check" aria-live="polite"></strong> <span id="stop-matched"></span> <span class="note" id="stop-bound"></span></p>
  <div class="row-btns"><button id="every-btn" type="button">Try every way of cutting this text</button><span class="status" id="every" aria-live="polite"></span></div>
</div>
"""

L.append(dict(
    n=13, slug="sampling-and-streaming", task="13", entry="058", journal="058-sampling-and-streaming.md",
    math="058-sampling-and-streaming.md", verify="verify_058_sampling_and_streaming.py", streaming=True,
    title="Per-request sampling and streaming", date="2026-11-26", phase=3, tests=1169,
    question="A real API promises that a request with a seed gives the same tokens whatever else is in the batch, and that text arrives incrementally and stops at a string the client chose. What does each promise take?",
    headline="One random number per sampled token makes a seeded request independent of its batch-mates (768 tokens, no divergence), and a stream must hold back exactly what could still become a stop string.",
    **{"try": "split a euro sign across tokens; feed a stop string in pieces"},
    code=[("qwenmoe/infer/streaming.py", "IncrementalDetokenizer, StopStringFilter, TokenStream, AsyncEngine"), ("qwenmoe/model/generate.py", "draw_from_cdf, _sample_next(generator=)"), ("scripts/bench_streaming.py", "the four measurements")],
    body="\n".join([
        sec("The idea: a request's own random stream",
            p("With one global generator, request X's <i>k</i>-th sampled token uses whichever number is next, which depends on how many tokens its batch-mates sampled before it. A <b>seeded request owns a generator and draws exactly one uniform number per sampled token</b>. "
              "The token is then the first id whose cumulative probability exceeds that number (<b>inverse-CDF sampling</b>): a function of X's own numbers and logits, and of nothing else."),
            widget("draw", "Inverse-CDF sampling: one uniform number picks one id")),
        sec("The idea: text from tokens",
            p("A byte-level BPE token is a run of UTF-8 <i>bytes</i>, and a character can be up to four of them. A token can end in the middle of one: decoded alone it gives U+FFFD, the replacement character, which a client can never repair. "
              "The <b>incremental detokenizer</b> keeps unfinished bytes and shows a character only when its last byte arrives."),
            p("And a <b>stop string</b> can span tokens: when <code>ST</code> arrives it <i>might</i> become <code>STOP</code>, and a stream cannot take back what it has shown. The filter <b>holds back the longest suffix that could still begin a stop string</b>, at most <code>len(stop) − 1</code> characters. "
              "With several stop strings the rule is <i>the match that ends first</i>: the only rule whose result does not depend on where the model's tokens happened to fall.")),
        STREAM_MARKUP,
        sec("What was measured",
            p(tag("measured") + " <b>The boundary problem is a property of the tokenizer.</b> On 300,000 characters of English no token on either model is broken alone. On five short non-English strings:"),
            table(["", "tokens", "broken alone"], [["our model (4,097-token vocabulary, trained on ASCII-folded text)", "148", "<b>102 (68.9%)</b>"], ["Qwen3-1.7B (151,669 tokens, multilingual)", "58", "4 (6.9%)"]], num=(1, 2)),
            p("Our vocabulary never merged a multi-byte character, so each CJK character is three tokens, all broken alone. The incremental stream gives the original text in all twelve cases."),
            p(tag("measured") + " <b>A seeded request is the same alone, in a batch of four with other settings, and from <code>generate()</code></b>: ours 20 requests, Qwen3 12, all identical: <b>768 sampled tokens per condition, no divergence</b> (by the rule of three, a flip rate of at most about 0.4%, not zero)."),
            p(tag("measured") + " <b>Hold-back is cheap.</b> A one-character stop string holds back nothing. For a 5-character one the stream withheld text after at most 10.6% of tokens, never more than 3 characters; in every run the streamed text equals the full text cut at the first stop."),
            p(tag("measured") + " <b>Sampled rows are not free</b>: eight sampled rows cost 3.6 ms more than a greedy batch on ours (5.1% of its B=8 step) and 12.2 ms more on Qwen3 (11.6% of its step), mostly top-p sorting 152k logits per row."),
            measured_note("journal 058 and math doc 058, one loaded laptop; counts do not depend on timing, the cost figures carry ±20% drift.")),
        sec("What went wrong",
            wrong(["<b>My first seeded sampler cost more where it matters.</b> A CPU generator plus <code>torch.multinomial</code> copied the probabilities to the CPU: dearer at Qwen3's 152k vocabulary (1.87 against 1.27 ms per row) and <i>cheaper on our 4k vocabulary</i> (0.22 against 0.38). The replacement is a choice for large vocabularies, not a free win.",
                   "<b>Two assertions in my first test draft could not fail</b> (<code>... or True</code>), found re-reading the file.",
                   "<b>\"The first stop\" has two meanings.</b> Defined as the earliest <i>start</i>, the result depends on how the text was cut. The rule became \"ends first\", checked on 1,679,620 cases.",
                   "<b>Browser testing found a real bug in the stop-string explorer:</b> a single-line input silently strips newlines, so the chat-marker example ran on the wrong text; the fields now take <code>\\n</code>."])),
    ]),
    qa=[("Why a generator per request instead of reseeding the global one?", "The global generator is shared by every row of every iteration; reseeding it per request would reset it in the middle of someone else's draws."),
        ("Why does a request keep the token that completed a stop string?", "The model had to compute it to learn that the text matched, and the ids are what the model produced. The stream hides the text, not the fact."),
        ("Why does the boundary problem barely show on Qwen3?", "Its tokenizer was trained on multilingual text and merged most multi-byte characters. A server tested only on English, or only on Qwen3, would never see the bug.")],
))

# --------------------------------------------------------------------------------------------------------- 14 (059)
L.append(dict(
    n=14, slug="speculative-decoding", task="14", entry="059", journal="059-speculative-decoding.md",
    math="059-speculative-decoding.md", verify="verify_059_speculative_decoding.py",
    title="Speculative decoding", date="2026-11-26", phase=4, tests=1293,
    question="Decode reads every weight to make one token per request. If a cheap guess of the next few tokens could be checked in a single forward, one weight read would serve several tokens. How many does a guess buy, what must the engine get exactly right so the output does not change, and when does the guess cost more than it returns?",
    headline="The output does not change (a seeded request even gets the same tokens). The speed does: on our 300M MoE greedy gains between nothing and a quarter, sampled decoding always loses, and on Qwen3-1.7B a repeating request gains ×3.2 alone while the gain is gone, or a loss, once the batch is four.",
    **{"try": "set an acceptance rate and a batch size; see what a verify costs and where it stops paying"},
    code=[("qwenmoe/infer/speculative.py", "drafters, acceptance rules, break_even_alpha"), ("qwenmoe/infer/engine.py", "_decode_speculative, PagedRunner.verify"), ("qwenmoe/infer/paged_cache.py", "BlockTable.truncate, chunk_inputs"), ("scripts/bench_speculative.py", "the four measurements")],
    body="\n".join([
        sec("The idea: guess, verify once, keep what agrees",
            p("A <b>drafter</b> proposes the next <i>k</i> tokens cheaply. The model then runs <b>one</b> forward over <code>[last token, d<sub>1</sub>…d<sub>k</sub>]</code>: its own token at each of the <i>k</i>+1 positions, for one weight read. "
              "The engine commits the model's tokens up to and including the first one that differs from the guess: between 1 and <i>k</i>+1 tokens, <b>never 0</b>."),
            flow([("committed", "…c"), ("drafter", "d1 d2 d3"), ("one forward", "[c d1 d2 d3]"), ("the model's token", "t0 t1 t2 t3"), ("compare", "d1=t0? d2=t1? d3=t2?"), ("commit", "t0…tm, then roll the cache back")]),
            p("Worked example: guesses [4, 2, 5], the model's own tokens [4, 2, 3, 1]. Two guesses match, the third does not: commit [4, 2, 3]. Every committed token is the model's own argmax given a prefix that was real, so the output equals plain greedy decoding (up to floating point: a longer forward sums in a different order; in every measured run no token differed)."),
            terms([("drafter", "something cheap that guesses: a lookup of the last few tokens earlier in the same text (n-gram), or the model's own multi-token-prediction head"),
                   ("acceptance rate", "guesses accepted ÷ guesses made. A guess after the first rejection is never tested, so this is below the per-guess probability α: for α = 0.8 and k = 4 it is 0.59"),
                   ("tokens per forward", "tokens committed per row-step; 1 for a plain step")])),
        sec("Why sampling keeps the distribution",
            p("When decoding is sampled, \"the model's own token\" is a draw. The standard rule accepts a guess <i>d</i> drawn from <i>q</i> with probability min(1, <i>p</i>(<i>d</i>)/<i>q</i>(<i>d</i>)) and otherwise draws from the positive part of <i>p</i> − <i>q</i>, renormalised. "
              "Then P(out = <i>x</i>) = min(<i>p</i>, <i>q</i>) + max(0, <i>p</i> − <i>q</i>) = <i>p</i>, whatever <i>q</i> is. Both drafters here propose one definite token, where the rule collapses to <b>draw the model's token with the uniform number plain decoding would use, commit it, and call the guess accepted when they are equal</b>. "
              "That is what the engine does, and it is why a seeded request gets <i>exactly</i> its tokens back: one draw per committed token, with the generator rewound for the positions that were not used."),
            callout("<b>A bound is only a test if a wrong sampler can exceed it.</b> On a 4-token vocabulary with 40,000 draws, χ² against the 99.9th percentile (16.27): the real rule scores 1.09–2.94; a sampler that skips verification and uses the draft as is scores 218,728.", "ok")),
        sec("Rolling back the cache",
            p("The verify wrote keys and values for all <i>k</i>+1 positions; only the committed ones are valid. After committing <i>c</i> tokens the block table is cut to <i>L</i> + <i>c</i> − 1 slots (the cache always holds every token but the last). With blocks of 4, <i>L</i> = 7 and <i>k</i> = 3: the step reserves 10 slots (3 blocks); a draft rejected at once keeps 7 (2 blocks) and one block returns to the pool in the same iteration."),
            p("A draft is <b>opportunistic</b>: it takes only the token budget the iteration did not use and only free blocks, and never more than the request can still use. Nobody is evicted for a draft.")),
        sec("Try it: what a verify costs, and where it stops paying", widget("spec", "Tokens per forward, the cost of a longer forward, and the break-even acceptance")),
        sec("What was measured",
            p(tag("measured") + " <b>Our 300M MoE, n-gram drafter, greedy:</b> output identical in every repetition of every point; speedup <b>×0.95–×1.25</b>, and the three repetitions of one point differ by up to 0.37, so no trend with batch size is resolved. Acceptance 0.24–0.38, 1.5–1.8 tokens per row-forward. "
              "Speculation removes 24–40% of the decode iterations but each iteration costs 3–59% more, and the two nearly cancel."),
            p(tag("measured") + " <b>Sampled decoding loses:</b> all ten points are slower (×0.66–×0.94) at 0.03–0.11 acceptance, and the sampling work for k+1 positions per row costs 0.6–0.9 ms per row. An engine that keeps drafting at 3% acceptance slows itself down."),
            p(tag("measured") + " <b>The cost of a longer forward on our laptop:</b> 0.83–1.45× a decode step (the roofline predicts up to 2.16×). Our step is host-bound (10.98× its floor), so the extra tokens hide under time spent waiting for the host."),
            p(tag("measured") + " <b>The MTP head</b> (the only checkpoint that has one: 2 layers, 600 steps, character level): it agrees with the trunk's own next token in 73.9% of positions teacher-forced, and greedy decoding accepts 96–100% of its guesses (×1.1–×1.8). That proves little: greedy text from a model that size is a loop, and the n-gram drafter with no weights accepts 63–76% on it. Running the head costs 22–23% of the iteration."),
            p(tag("measured") + " <b>Qwen3-1.7B</b> (dense, near its memory floor, 152k vocabulary): <b>one request on repeating text: ×3.2 greedy, ×3.5 sampled</b>, every guess accepted (one prompt, not a rate). The same workload at batch 4, 8, 16: ×1.02, ×1.15, ×0.98. <b>Fresh text at batch ≥ 4 loses, greedy or sampled (×0.65–×0.84):</b> for greedy the iterations saved are exactly ×1.00, because every batch has a row whose guesses all fail, and the iterations only cost more (a verify of 4 guesses at batch 16 costs 1.67× a decode step)."),
            p(tag("estimated") + " <b>Why the gain fades with batch size</b> (roofline, uniform-routing assumption): a MoE at batch 1 pays <i>more</i> for a longer verify (five tokens touch about 6 of 8 experts: 2.16× at k = 4, break-even acceptance 0.56), it is almost free from batch 8, and from batch 64 with k = 4 the verify is compute-bound and costs 1.72×."),
            measured_note("journal 059 and math doc 059, one loaded laptop (load average about 5); every time is ±20%; 3 repetitions per point, medians, spread shown.")),
        sec("What went wrong",
            wrong(["<b>A draft length of 1 drafted nothing</b>: my cap was <code>min(k, remaining, room) − 1</code>. The smoke run's 'drafted rows 0.00' showed it.",
                   "<b>Three of 23 planted bugs survived my first tests, none equivalent:</b> my stop token was the first token produced (made by the prefill, so no verify ever saw it); my token budget never bound; and a cap whose violation the finish rule hides. All 23 are caught now.",
                   "<b>Wrong numbers of mine, caught by running the script</b>: a recalled fraction for the expected tokens (the sum is 2101/625 = 3.3616), and a block count I wrote as 2 that is 3.",
                   "<b>My first benchmark used different prompts at different batch sizes</b>, which would have made a trend with batch size a trend with the text.",
                   "<b>Two <code>pgrep -f</code> waits matched themselves</b>, so the chained benchmark runs never started until I read the process list.",
                   "<b>The first repetition is systematically the worst</b> (30 of 44 points on two models, 3 of 16 on Qwen3; chance gives about 15, 5): a hypothesis is that a new tensor shape costs the device a one-off setup. Not isolated; the tables use medians."])),
    ]),
    qa=[("Does speculative decoding change what the model says?", "Under greedy decoding no (up to floating point, which never mattered in these runs). Under sampling the rule keeps the target distribution exactly, and for a seeded request the tokens are the same ones."),
        ("Why does a verify commit at least one token even if every guess is wrong?", "The forward computes the model's own token at the first position anyway; committing it is free, so speculation never makes less progress than a plain step."),
        ("Why does a batch not get the full speedup?", "A closed batch lasts as long as its slowest row: at batch 16 our rows needed 422 row-steps between them but the run took 35 iterations, so iterations saved (×1.34) was below tokens per row-forward (1.78)."),
        ("Why is MTP drafting not shown to work well here?", "The only checkpoint with a head is tiny and under-trained, and its greedy text loops, which any drafter predicts. The task shows the machinery is exact (the cached, batched head output equals the training-time computation at every step) and nothing about how good MTP drafting is on a real model.")],
))

# --------------------------------------------------------------------------------------------------------- 16 (061)
L.append(dict(
    n=16, slug="quantization", task="16", entry="061", journal="061-quantization.md",
    math="061-quantization.md", verify="verify_061_quantization.py",
    title="Quantization", date="2026-11-26", phase=4, tests=1400,
    question="Decode reads every weight once per token, so storing weights in 8 or 4 bits instead of 32 should shrink the floor 4 or 8 times. What does that cost in quality, which layers must you leave alone, and did it make decoding faster here?",
    headline="The bytes shrink exactly as the formula says and the error is bounded by half a step. Quality costs almost nothing at int8 and a lot at int4 on a trained model (+19% perplexity). And nothing quantized decoded faster: smaller, not faster.",
    **{"try": "quantize a few weights yourself; see bytes per weight and what dequantize-then-matmul moves"},
    code=[("qwenmoe/infer/quant.py", "quantize_weight, QuantLinear, quantize_model, quantize_rows_int8"), ("qwenmoe/infer/paged_cache.py", "the int8 KV cache"), ("scripts/quantize.py", "perplexity, bytes, speed, one matrix, the router")],
    body="\n".join([
        sec("The idea: round each weight to a small grid, with one scale per group",
            p("A <b>group</b> of <i>g</i> weights shares one <b>scale</b> <i>s</i> = (largest magnitude) ÷ <i>q</i><sub>max</sub> (127 for int8, 7 for int4). Each weight is stored as the whole number <b>code</b> round(<i>w</i> ÷ <i>s</i>); reading it back is code × <i>s</i>. "
              "The largest weight lands exactly on ±<i>q</i><sub>max</sub>, so nothing is clipped, and rounding to the nearest code is off by at most half a step: <b>|<i>w</i> − code·<i>s</i>| ≤ <i>s</i>/2</b> for every weight (on 100,000 random weights the largest error reached 0.99996 of it). "
              "int4 packs two codes into one byte."),
            terms([("weight-only", "only the stored weights are rounded; the numbers flowing through the model stay full precision"),
                   ("group", "a run of weights that share a scale: an outlier only coarsens its own group"),
                   ("dequantize-then-matmul", "rebuild a full-precision weight from the codes, then do the ordinary matrix multiply: smaller in memory, but the matmul still reads full-precision weights"),
                   ("fused kernel", "one GPU routine that multiplies the codes directly. This repo has none")])),
        sec("Try it: quantize a group, and price the formats", widget("quant", "Codes, errors, bytes, and what dequantize-then-matmul moves")),
        sec("Which layers, and why not the others",
            p("<b>Converted:</b> the attention projections, the expert, shared-expert and dense FFN weights, and the LM head. <b>Never:</b> norms, the embedding (a lookup, not a matmul), the MTP head, and the <b>router</b>. "
              "The router picks the top-<i>k</i> experts from scores that training pushed together, so rounding noise swaps the choice, and a swapped choice is a different feed-forward network for that token."),
            p(tag("measured") + " On our trained router, quantizing its weight changes the top-2 expert set of <b>0.42%</b> of tokens at int8 and <b>7.81%</b> at int4 (1 token in 13, in every MoE layer; 8,192 tokens in each of 10 layers)."),
            p("<code>QuantLinear.weight</code> is a <i>property</i> that returns the dequantized matrix, so the batched expert dispatch, the trace path and everything else that reads <code>.weight</code> run unchanged: nothing in <code>model/</code> knows quantization exists.")),
        sec("What was measured",
            p(tag("measured") + " <b>Bytes are exact.</b> The formula <i>b</i>/8 + 2/<i>g</i> per weight predicts the real model's bytes to the byte for all 15 quantized variants. Ours: 1,349.8 MB → 360.8 MB (int8, ×3.74) → 192.1 MB (int4, ×7.03). Qwen3-1.7B: 6,882 → 3,019 MB (×2.28) → 2,159 MB (×3.19), because its full-precision embedding table (1,245 MB) stays. The KV cache: ours 20,480 → 5,280 bytes per token, Qwen3 229,376 → 58,240 (×3.9)."),
            table(["", "ours (barely trained)", "Qwen3-1.7B (trained)"], [["int8 weights, perplexity", "−0.05%", "+0.67%"], ["int4 weights (group 64)", "+0.78%", "<b>+19.0%</b>"], ["int4, group 32 / 128 / per channel", "+0.68% / +0.59% / +0.76%", "+15.4% / +22.0% / <b>+72.9%</b>"],
                                          ["int8 KV cache alone", "+0.02%", "+0.80%"], ["int4: greedy continuations identical (of 8)", "3", "<b>0</b> (all depart by token 4)"]], num=(1, 2)),
            p("Ours is checkpoint step 1,231 of a planned 610,351 (5.0M tokens): its flat distributions make it easy to quantize and unrepresentative. On Qwen3 the group size is decisive: a smaller group confines an outlier's damage."),
            p(tag("measured") + " <b>No weight-quantized variant decoded faster than fp32</b>, on either model, at batch 1 or 8, in any run: ours int8 ×0.69–×0.71 and int4 ×0.45; Qwen3 int8 ×0.14–×0.27 and int4 ×0.06–×0.15. The digits move between two runs of the same laptop (fp32's own batch-8 figure read 123, then 81 tok/s), so read the sign and the size class. "
              "<b>bf16, which needs no quantization code, was the only speedup</b>: ours ×1.09 (B=1) and ×1.37 (B=8), Qwen3 ×1.50 at B=1 but ×0.56–0.62 at B=8, which I did not explain."),
            p(tag("estimated") + " <b>Why: the arithmetic of dequantize-then-matmul.</b> It reads the codes (1.03 bytes per weight at int8), <i>writes</i> a full fp32 weight (4) and the matmul <i>reads it again</i> (4): 9.03 bytes against the 4 of plain fp32, so ×0.44 if bandwidth-bound. One matrix measured ×0.46 on ours; on Qwen3's matrix, dequantizing alone took 1.28 ms against 0.55 ms for the whole fp32 matmul. "
              "A fused kernel would read only 1.03 bytes: up to ×3.9 for decode, which is bandwidth-bound (a few tokens per weight), and nothing for prefill, which is compute-bound (hundreds). This repo has no such kernel, so it cannot say what one would do."),
            measured_note("journal 061 and math doc 061; one laptop; byte counts, perplexity and router flips do not depend on timing, every time does (±35% between runs).")),
        sec("What went wrong",
            wrong(["<b>My first worked example had a tie in it</b>: 0.5 × 7 = 3.5 rounds to 3 in float32 and 4 in float64. The half-step bound holds either way; a hand example should not depend on it.",
                   "<b>Four of 19 planted bugs survived my first tests</b>, including a converted MTP head nobody noticed and an engine that ignored <code>kv_quant</code> (every KV test compared int8 with int8).",
                   "<b>A test of mine failed without any bug planted</b>, which made 18 mutants look caught for the wrong reason: I counted parameters but the model also has buffers.",
                   "<b>The byte formula was off by 768 weights</b> until I used the checkpoint's real vocabulary: one row of the head.",
                   "<b>I almost trusted the speed numbers.</b> The load average hit 28 mid-run; I repeated the Qwen3 measurement and report both runs."])),
    ]),
    qa=[("Why isn't it faster if it stores fewer bytes?", "Because the matmul still reads a full-precision weight: the codes are expanded first. Only a kernel that multiplies the codes directly reads fewer bytes, and there is none here."),
        ("Why is int4 fine on our model and terrible on Qwen3?", "Ours is barely trained, with flat distributions where swapping near-tied tokens costs little. Qwen3 is sharply trained with outliers in its weights, and the same grid error moves its distributions much more."),
        ("Why does the group size matter?", "The step is the group's largest value ÷ 7, so one outlier coarsens everything in its group. One scale per output channel lets a single outlier coarsen thousands of weights: +72.9% on Qwen3."),
        ("Why is bf16 faster when int8 is not?", "bf16 needs no extra work: the device has half-precision matmul kernels and every weight is simply 2 bytes. int8 weights need a dequantize first.")],
))

# --------------------------------------------------------------------------------------------------------- 17 (062)
L.append(dict(
    n=17, slug="moe-inference", task="17", entry="062", journal="062-moe-inference.md",
    math="062-moe-inference.md", verify="verify_062_moe_inference.py",
    title="A mixture of experts at inference", date="2026-11-26", phase=5, tests=1466,
    question="\"A mixture of experts is cheap at inference\" is true of the arithmetic each token does. Is it true of the bytes a decode step reads, of how evenly the experts are used, and of what spreading them over devices costs?",
    headline="Only at batch 1. A step reads every expert any token chose: ×1.00 a dense model of equal active size at one token, ×2.39 at eight, ×2.70 (the whole model) from 32. And the busiest expert sets the pace.",
    **{"try": "pick a batch size and see how many experts a step touches and what that costs in bytes"},
    code=[("qwenmoe/infer/moe_stats.py", "RoutingRecorder, expected_touched_uniform, imbalance_factor, simulate_uniform_routing"), ("qwenmoe/infer/ep_model.py", "estimate_layer: all-to-all volume and the straggler (every output estimated)"), ("qwenmoe/model/moe.py", "dispatch_gather"), ("scripts/bench_moe.py", "the measurements")],
    body="\n".join([
        sec("The idea: FLOPs are cheap, bytes are not",
            p("A token runs through only <i>k</i> of the <i>N</i> experts, so the <b>arithmetic</b> per token is small whatever <i>N</i> is. But a decode step is limited by the <b>bytes of weights it reads</b>, and it must have the weights of every expert <i>any</i> token in the batch chose. "
              "By linearity of expectation, if each token picks its <i>k</i> experts uniformly, the layer touches <b><i>N</i> (1 − (1 − <i>k</i>/<i>N</i>)<sup><i>T</i></sup>)</b> experts for <i>T</i> tokens: 2 for one token on our 8-expert layers, 7.2 for eight, 8 from 32 on."),
            terms([("active parameters", "the weights one token passes through: its top-k experts plus everything shared"),
                   ("imbalance factor", "the busiest expert's load divided by the mean load over all experts: 1.0 is even; with few tokens even a perfectly uniform router is far above 1"),
                   ("expert parallelism", "experts spread over several devices; each token's activations travel to the devices that hold its experts and back (an all-to-all)"),
                   ("straggler", "the device that finishes last: the layer waits for it, so its time is the maximum over devices, not the mean")])),
        sec("Try it: the bytes of a decode step", widget("moebytes", "Experts touched and bytes read, against a dense model of equal active size")),
        sec("What was measured",
            p(tag("measured") + " <b>The experts a step touches follow the uniform curve to within 4%</b> (a little fewer: experts are not equally popular, and a sequence's tokens route alike): 6.93 of 8 at batch 8 against 7.20 predicted. "
              "<b>So the bytes do too</b>: a step reads 500 MB at one token (exactly what a dense model with the same 125M active parameters reads), 1,198 MB at 8 (<b>×2.39</b>), 1,350 MB (<b>×2.70</b>, the whole model) from batch 32."),
            p(tag("measured") + " <b>Our router is skewed, and that is real.</b> Over 8,192 held-out tokens per layer the imbalance factor is <b>1.337</b> (layer 2: 1.667; the busiest expert takes 20.8% of the load, the least-used 7.7%, against 12.5% if even); a router with no skew would give 1.028. "
              "At small batches the measured factor sits above what a uniform router gives <i>by chance</i> at every size, and the gap grows with the batch (+0.06 at 2, +0.31 at 64). The checkpoint is step 1,231 of a planned 610,351, so a converged model's router would very likely be flatter: not measured."),
            p(tag("estimated") + " <b>Expert parallelism (arithmetic on those measured loads; the link numbers are assumed).</b> The slowdown of the expert part of a decode step from the busiest device setting the pace: for one token it is (<i>G</i>/2)(1 + <i>P</i><sub>same</sub>) = ×1.43, ×2.29, ×4.00 on 2, 4, 8 devices for a uniform router (measured loads: ×1.48, ×2.31, ×4.00); it falls to ×1.0 by batch 32. "
              "Over the long-run loads it is ×1.06, ×1.20, ×1.34. The all-to-all is almost all <i>latency</i> at decode (a 5 KB payload takes 0.1 µs at 50 GB/s): 20.06 µs at 50 GB/s and 20.01 µs at 400, which is the 2 × 10 µs I assumed, so its share of a layer is not a finding."),
            p(tag("measured") + " <b>The gather path helps for exactly one token.</b> <code>dispatch_gather</code> makes each (token, expert) pair a row of a batched matmul, with no sort and no padded grid. At one token per step it is <b>×1.25 faster</b> (32.3 → 25.9 ms; the layer measurement predicts 6.3 ms saved, 6.4 measured), level at 2 (×0.97), and slower from 3 (×0.63, ×0.56 at 4, ×0.24 at 16) because pairs that share an expert copy its weights. "
              "Greedy tokens are identical in every run."),
            measured_note("journal 062 and math doc 062; one laptop; counts and loads do not depend on timing, every time does (±20%, up to 90% on one bad baseline, which is why the small-batch gather runs were repeated).")),
        sec("What went wrong",
            wrong(["<b>My first wiring of the gather threshold missed the decode path</b>: <code>PagedRunner.decode</code> has its own forward call. The test that asserts the gather path <i>actually ran</i> failed; equality alone would have passed.",
                   "<b>The first small-batch gather timing was noise</b> (the same baseline read 29 and 55 tok/s in one run), so it was repeated with five runs.",
                   "<b>I wrote an all-to-all result as a finding that was my own assumption</b>: the link-bandwidth sweep showed no change, because the time is the 10 µs latency I put in. It is labelled as an assumption now.",
                   "<b>Two assertions in my first verify draft were wrong or vacuous</b>: an outcome count I wrote as 12 and 24 (it is 30 and 6) and one ending in <code>or True</code>."])),
    ]),
    qa=[("Why is an MoE not cheaper in bytes at larger batches?", "Each extra token can pick an expert nobody else picked, so the step reads more of the model. At 32 tokens it reads all eight experts of every layer. FLOPs per token do not change; bytes per step do."),
        ("Is the imbalance mostly the router's fault?", "At small batches mostly not: with 16 pairs over 8 experts even a perfect router cannot be even (about 2.0). The router's own skew is the part above that, and the long-run figure (1.337 against 1.028) is the cleaner measure."),
        ("Why does the link bandwidth not matter here?", "At decode the payload per device is kilobytes, so the all-to-all is its latency. Bandwidth would matter only past about 700 tokens per step at 50 GB/s, and the latency I used is an assumption."),
        ("Why is the gather path not the default?", "It wins only when no two pairs share an expert, which is the single-token case. Beyond that it copies weights, and the grid path's cost barely grows with tokens.")],
))

# --------------------------------------------------------------------------------------------------------- 18 (063)
L.append(dict(
    n=18, slug="serving-surface", task="18", entry="063", journal="063-the-serving-surface.md",
    math="063-serving-surface.md", verify="verify_063_serving.py",
    title="The serving surface", date="2026-11-27", phase=3, tests=1526,
    question="Put the engine behind HTTP: what has to be true so that a client hanging up frees its memory, a full queue says no quickly, a restart does not cut streams, and a load balancer knows when to send traffic? And what does HTTP cost?",
    headline="On this laptop HTTP and detokenization are free for one client (29.2-29.6 tok/s in every row) and about a tenth of the throughput at four, of which a third is a batch that is sometimes short one request. The engine is single-threaded by design and every behaviour is a tested contract.",
    **{"try": "type some latencies and see what a scraper would read back from a fixed bucket grid"},
    code=[("qwenmoe/infer/server.py", "InferenceServer: the engine thread, the HTTP handlers, drain"), ("qwenmoe/infer/metrics.py", "counters, gauges, histograms, Prometheus text"), ("scripts/serve.py", "run it; SIGTERM drains"), ("scripts/bench_server.py", "HTTP against in-process")],
    body="\n".join([
        sec("The idea: one thread owns the engine, everything else talks to it through queues",
            p("The scheduler, the block pool and the model have no locks, so two threads calling <code>add_request</code> and <code>step</code> at once would corrupt them. The server therefore builds the engine <i>inside</i> one thread, turns every request into a message on an inbox queue, and returns every token on a per-request queue. "
              "An HTTP handler thread never touches the engine: it parses and validates, waits for \"admitted / queue full / invalid\", then drains its queue into a socket. A forward pass takes tens of milliseconds and must not wait for a slow client."),
            flow(["client request", "handler thread: parse, validate, tokenize", "inbox queue", "engine thread: add_request, step", "per-request queue", "handler thread: write SSE", "client"]),
            terms([("SSE", "server-sent events: <code>Content-Type: text/event-stream</code>, each event <code>data: {...}</code> and a blank line, the last <code>data: [DONE]</code>"),
                   ("liveness vs readiness", "<code>/healthz</code> says the process is alive; <code>/readyz</code> says it should be sent traffic. A model that takes minutes to load is alive and not ready"),
                   ("drain", "stop admitting, let what is running finish for a grace period, cancel the rest, exit"),
                   ("histogram", "counts per fixed bucket, each counting the observations less than or equal to its edge; a scraper reads a quantile back by interpolating")])),
        sec("The contract, one behaviour at a time",
            table(["when", "the server"], [["the queue is full (<code>max_queue</code>)", "<b>429</b> with <code>Retry-After</code>, at once; the requests already admitted are untouched"],
                                          ["loading, draining or crashed", "<b>503</b> with <code>Retry-After</code>; <code>/readyz</code> is 503 too, <code>/healthz</code> stays 200 unless the engine thread died"],
                                          ["the client hangs up (mid-stream or while waiting)", "the handler cancels; the engine frees the request's blocks at its next iteration"],
                                          ["SIGTERM", "no new work; in-flight requests finish for up to <code>drain_grace_s</code>; the rest finish <code>cancelled</code>; the process exits 0"],
                                          ["the request outlives <code>request_timeout_s</code>", "aborted: 504, or <code>finish_reason: timeout</code> in a stream"],
                                          ["a field outside the documented subset, a bad token id, a prompt with no room", "<b>400</b>; it never reaches the engine"]])),
        sec("Try it: what a bucket grid can say", widget("servehist", "Cumulative counts and the quantile a scraper would read")),
        sec("What was measured",
            p(tag("measured") + " <b>One client: HTTP costs nothing you can see.</b> The same 24-request closed loop (64-token prompts, 32 output tokens, our 300M model on MPS) ran 29.3, 29.4 and 29.5 tok/s in process with no tokenizer, and 29.2-29.6 with a tokenizer (detokenization), over HTTP, and over HTTP streaming: three runs, four ways, all inside 1%. "
              "One run showed the tokenizer row at 25.6; the two repeats did not, so it was noise. The cost floor with a tiny model that costs almost nothing: a whole one-token request over HTTP takes 1.6 ms, a <code>GET /healthz</code> 0.12 ms, and the HTTP cost per streamed token is about 0.08 ms, against the 32 ms a 300M step takes."),
            p(tag("measured") + " <b>Four clients: about a tenth of the throughput.</b> In process 83.2, 83.6, 81.6 tok/s; over HTTP 73.7, 72.1, 71.8 (×0.86-0.89); streaming 73.4, 76.2, 76.9. Time to first token over HTTP is 0.21 s against 0.12 s. "
              "<b>Part of the reason, measured:</b> the engine's batch averaged 3.85 requests over HTTP against 4.00 in process, because a client's next request arrives a moment after its last response, and only <i>after</i> the step in progress when the engine thread next looks at its inbox. That is about 4 of the roughly 10 points, from one run on a loaded laptop. "
              "<b>The rest I did not isolate</b> (candidates: threads sharing the interpreter lock, one queue hand-off per token, a client process competing for cores)."),
            p(tag("measured") + " <b>A queued request's wait is predictable.</b> With one slot, request A running and B queued behind it, B's first token comes (<i>n</i><sub>A</sub> + 1 − <i>j</i>) iterations after it arrives, where <i>j</i> is how many iterations A had done. Predicted 0.452 s, measured 0.433 s (−4%; two more runs −3%). "
              "My first prediction used the 40 ms sleep alone and was 27% low every time: an iteration is the sleep plus the forward, scheduling and queue hand-offs, 50-55 ms here."),
            p(tag("measured") + " <b>Little's law holds on a closed loop.</b> Four clients, 24 requests: λ = 21.07 per second, mean time in the server <i>W</i> = 0.170 s, λ<i>W</i> = 3.58 for 4 in the system: 10% under, which I attribute to the client's connect and the response write that the server does not time (not separately measured)."),
            measured_note("journal 063 and math doc 063; one laptop (MPS), three repeated runs, a fourth for the batch size; every timing is wall-clock and noisy; the throughput figures are not a capacity statement for any other machine.")),
        sec("What went wrong",
            wrong(["<b>My non-streaming disconnect test failed and found a real bug</b>: the handler looked for a closed socket only when its queue was empty, but a request making a token every 30 ms never leaves it empty for 100 ms. The check now runs on a clock.",
                   "<b>My tests hung up on nothing.</b> <code>HTTPConnection.close()</code> does not close the socket while the response object still holds a reference to it, so the server saw a live client and nothing aborted.",
                   "<b>The first tiny-model tests had a context of 32 tokens</b>, so \"a request still running when the test acts\" ended by context first. A 128-token model fixed it, and a test now checks that a context-limited finish reports <code>length</code>.",
                   "<b>One mutant survived</b>: a crashed engine was still refused with 503, by a different route. The refusal reason counter now pins which route.",
                   "<b>My own mutation run left a planted bug in the file</b> when I killed it half-way. The script now restores the file on SIGTERM, and I checked every original line was back."])),
    ]),
    qa=[("Why one engine thread and not a lock?", "A lock would serialise the same work and make every handler wait for the forward pass; one thread owning all state makes the invariants true by construction, and the queues are where concurrency is allowed."),
        ("Why does a full queue say 429 instead of waiting?", "A request that would wait longer than its client stays connected is cheaper refused: the client can try another replica at once, and the work was never started."),
        ("Why is <code>/readyz</code> false while draining?", "So the load balancer stops sending new requests to a replica that is about to exit, while the ones already running finish."),
        ("Why does the server export buckets and not a p95?", "Buckets add across replicas and over time; percentiles do not. The cost is that a quantile is only as sharp as the grid around it: the widest gap in ours is a factor of 3.")],
))

# ---------------------------------------------------------------------------------------------------------- 23 (064)
L.append(dict(
    n=23, slug="capacity-and-faults", task="23", entry="064", journal="064-capacity-overload-and-faults.md",
    math="064-capacity-overload-and-faults.md", verify="verify_064_capacity.py",
    title="Capacity, overload and faults", date="2026-11-27", phase=6, tests=1598,
    question="How many replicas for thousands of users, from a curve I measured and not a guess? What does the server do when it is overloaded, and when something breaks?",
    headline="One laptop replica sustains 1.246 req/s inside the SLO; 3,000 users is 151 replicas, estimated. A bounded queue cut the admitted tail from 15.9 s to 2-3 s but never inside the 2 s SLO, and my prediction of why was wrong.",
    **{"try": "walk a latency curve to its sustainable rate and turn users into replicas"},
    code=[("qwenmoe/infer/capacity.py", "curve + SLO + target in; replicas and assumptions out; it refuses"), ("qwenmoe/infer/loadtest.py", "open-loop HTTP load and fault injectors"), ("scripts/load_test.py", "sweep, overload, faults"), ("docs/runbook-inference-serving.md", "symptoms, dashboards, alerts, first actions")],
    body="\n".join([
        sec("The idea: the arithmetic is three measured things and three chosen ones",
            p("Measured: for each offered request rate, the p99 TTFT, p99 TPOT and mean end-to-end time of <i>one</i> replica, with arrivals that do not wait for answers (open loop). Chosen: the SLO, the target (a rate, or users and their think time) and a headroom policy. "
              "The sustainable rate is the last point of the unbroken run, from the bottom, that is inside the SLO. The knee between that point and the first one outside is <b>not interpolated</b>, and a later point that comes back inside is ignored."),
            terms([("open loop", "requests arrive at instants that do not depend on earlier answers; the only way to offer more load than the server can carry"),
                   ("goodput", "requests that finished and were useful, per second; it flattens when the server saturates"),
                   ("Little's law", "mean in the system = arrival rate x mean time in the system; with users, rate = N / (think + response)"),
                   ("watchdog", "the engine loop stamps a heartbeat every iteration; a stale stamp fails liveness, so a wedged step stops looking healthy")])),
        sec("Try it: from a curve to a replica count", widget("capacity", "Sustainable rate and replicas")),
        sec("What was measured",
            p(tag("measured") + " <b>The curve.</b> Our 300M model on MPS behind the HTTP server, open-loop Poisson, 110 requests behind each p99. Inside the SLO (p99 TTFT 2 s, p99 TPOT 0.12 s) at 0.62 and 1.25 req/s; outside at 2.49 (p99 TTFT 2.72 s). Goodput saturates at 3.0-3.3 req/s. "
              "<b>3,000 users, 20 s think time, 70% utilisation, one spare: 151 replicas, estimated</b> (130.1 req/s, 0.872 per replica, 2.67 in flight each). It refuses an SLO no measured point meets, and a request mix the curve was not measured on."),
            p(tag("measured") + " <b>Overload at 5.19 req/s.</b> Queue bound 1000: admitted p99 TTFT 15.9 s. Bounds 8, 4, 2: 3.06, 2.52, 2.15 s, with 25%, 28%, 31% answered 429 with <code>Retry-After</code> and goodput not lower (3.28 against 2.80). "
              "<b>No bound met the SLO.</b> I predicted 1.84 s and 1.23 s for bounds 4 and 2 (wait = Q / service rate): 37% and 75% low. A test of one explanation (long prefill iterations) with chunked prefill changed nothing (2.54 s against 2.52 s). The floor is <b>unexplained</b>."),
            table(["fault", "what happened"], [["a wedged engine step", "<code>/healthz</code> said 200 for the whole 4 s until the watchdog existed; then 500 and 503, and it recovered when the step returned"],
                                               ["the engine thread dies", "all four streams ended within 0.92 s with an error; a new request got 503 in 2 ms; recovery is a process restart"],
                                               ["a 20-block pool, eight requests", "11 preemptions, every request still correct, pool empty after"],
                                               ["a request past its 1 s deadline", "ended at 1.03 s; a neighbour was unharmed; pool empty"],
                                               ["a client that never reads", "not reproduced at this output size: the kernel buffered 463,730 bytes (6,320 with a 4 KB cap)"]]),
            measured_note("journal 064 and math doc 064; one loaded laptop (MPS); nothing here speaks about a GPU.")),
        sec("The same manifests on a real cluster",
            p(tag("measured") + " One-node minikube on the laptop, a CPU test image and a tiny model, so this says what Kubernetes does with these files and nothing about GPUs."),
            table(["what was done", "what happened"], [["rolling update, 4 long streams in flight, a short request every second", "4/4 streams finished, 55/55 short requests 200, never below 3 ready pods"],
                                                      ["the same with a 1 s drain grace (the control)", "4/4 streams cut: the test can see a dropped stream"],
                                                      ["delete a pod with 6 streams", "6/6 finished; the delete waited 31 s for them"],
                                                      ["freeze a whole process", "out of the endpoints in 3.3 s; restarted after <b>124.1 s</b>, then <b>38.7 s</b> once the probe had its own 10 s grace"],
                                                      ["evict two pods in a row", "the second refused by the disruption budget"],
                                                      ["autoscaling", "not tested: no custom-metrics adapter"]]),
            p("The flaw the cluster found: a liveness failure stops a container like any other, so a frozen one was given the whole 90 s meant for draining healthy streams.")),
        sec("What went wrong",
            wrong(["<b>I contaminated a measurement</b> by running other things during the first sweep point: p99 TPOT 0.135 against a clean 0.089. I re-ran it quietly and kept both files.",
                   "<b>My first overload test was a burst</b> (400 req/s: five admitted, forty-three refused), not an overload.",
                   "<b>The never-reads fault did not reproduce</b>: the kernel buffered the whole stream. Measuring that led to a new setting, <code>send_buffer_bytes</code>.",
                   "<b>A wrong prediction</b> and an untested-then-tested hypothesis, both recorded as such."])),
    ]),
    qa=[("Why not interpolate the knee?", "The p99 is least smooth exactly there; a made-up point is the one most likely to be believed."),
        ("Why does shedding not lower goodput?", "A request that waited 11 s was served but late; refusing it early frees the slot for one that can still be useful."),
        ("Is 151 a real answer?", "It is arithmetic on one laptop's curve with stated policy inputs. The structure carries to a GPU; the figure does not."),
        ("Why does the watchdog skip a model that is loading?", "A model takes minutes to load, and a watchdog that fired then would restart it for ever. Loading is the startup probe's job.")],
))

# ---------------------------------------------------------------------------------------------------------- 26 (067)
L.append(dict(
    n=26, slug="importing-a-real-moe", task="26", entry="067", journal="067-importing-granite-moe.md",
    math="067-granite-import.md", verify="verify_067_granite_import.py",
    title="Importing a real mixture-of-experts", date="2026-12-06", phase=5, tests=1704,
    question="Task 25 chose IBM's Granite-3.0 MoE as the real mixture-of-experts. What does our model code lack to hold it, and how do you prove an import is right before downloading anything?",
    headline="Four scalars and a fused expert tensor: the model matches Hugging Face's on a tiny random Granite (same experts chosen in every layer, same tokens), the real config builds to exactly 1,334,625,280 parameters, and 26 of 26 planted bugs were caught. No real weight has been loaded yet.",
    **{"try": "read each scalar on numbers small enough for paper (a 1/64 attention scale against 1/8)"},
    code=[("qwenmoe/infer/hf_import.py", "convert_tensor: one Hugging Face tensor into our names; the fused expert split"), ("qwenmoe/config.py", "attention_scale, embedding_multiplier, residual_multiplier, logits_scaling"), ("tests/test_granite_import.py", "logits, routing and tokens against transformers on a tiny random Granite"), ("tests/test_granite_knobs.py", "each scalar against an independent statement of its meaning")],
    body="\n".join([
        sec("The idea: what differs from the model we already have",
            p("Granite's layer is ours almost exactly: pre-norm RMSNorm, grouped-query attention with rotate-half RoPE, SwiGLU experts, a softmax router. It differs in four numbers its authors trained with, and in how its experts are stored."),
            terms([("attention scale", "attention weights are softmax(s x q.k). The default s is 1/sqrt(head width) = 1/8 for 64-wide heads; Granite uses 1/64, eight times flatter"),
                   ("embedding multiplier", "the token embedding is multiplied by 12 before the first block"),
                   ("residual multiplier", "each sublayer's output is multiplied by 0.22 before it is added to the residual stream"),
                   ("logits scaling", "the logits are divided by 6: a temperature built into the model, which greedy decoding cannot see"),
                   ("fused experts", "one tensor holds all 32 experts' gate and up matrices (gate rows first); the importer splits it into our per-expert tensors")])),
        sec("What was checked, without downloading anything",
            table(["check", "result"], [["logits against <code>transformers</code>, tiny random Granite, tied and untied", "max error under 1e-4 (fp32)"],
                                        ["which experts each token goes to, every layer, and their weights", "identical; weights agree to 1e-5"],
                                        ["greedy tokens against <code>generate()</code>, cached and batched", "identical, three prompts"],
                                        ["the real <code>config.json</code>, built without weights", "1,334,625,280 parameters, 428,655,616 active: the derivation, the model and <code>count_params</code> agree"],
                                        ["refusals: biases, rope scaling, another activation or epsilon, a different head width, an unknown tensor, a wrong shape, a missing or duplicated tensor, a stored head that differs from the embedding", "each raises"],
                                        ["each scalar against an independent statement (logits divided; an embedding table scaled; <code>w_o</code> and <code>w_down</code> scaled; queries scaled)", "equal to float rounding"],
                                        ["planted bugs (swap gate and up, drop a multiplier, read the whole file, ...)", "<b>26 of 26 caught</b>"]]),
            measured_note("journal 067; every check runs on tiny random models or on the config. Nothing here says anything about the real weights.")),
        sec("A loader that streams",
            p("The old loader built an fp32 model first and converted it afterwards: four bytes per parameter even for a bf16 target. The new one builds the model in the target dtype and copies one tensor at a time. <b>Measured</b> on the real weights (journal 068, memory the process owns): bf16 <b>2.77 GiB against 5.9-6.2 GiB</b>; in fp32 no difference (5.36 against 5.34 GiB), because the file is mapped, not copied. The weights are identical to the old order's, bit for bit, in fp32 and bf16 (tested)."),
            p("The same change would have been unavoidable for any larger model: Qwen3-30B-A3B, the model task 25 first picked and then withdrew for want of an 80 GB card, would have needed about 114 GiB for an fp32 model built first, against 57 GiB in bf16 (derived). I first wrote 170 GiB by adding the file, which is mapped and not owned memory.")),
        sec("What went wrong",
            wrong(["<b>My hand numbers were wrong.</b> I wrote the 1/64-scale weights as (0.504986, 0.306303, 0.188699); the formula gives (0.504999, 0.306297, 0.188704). The verify script failed and I recomputed everything from formulas.",
                   "<b>A \"default scale\" that was not the default</b>: a two-wide head's default is 1/sqrt(2), not 1/8, so my first comparison was between two near-one-hot cases.",
                   "<b>A swap example that could not show a swap</b>: with large inputs SiLU saturates and swapped gate and up agree to 0.3%. It was replaced by a token where they differ.",
                   "<b>I wrote a placeholder test that asserted nothing</b> and removed it before it passed anything."])),
    ]),
    qa=[("Why can greedy decoding not see <code>logits_scaling</code>?", "Dividing by a positive number keeps the order of the logits, so the largest stays the largest. Sampling, probabilities and perplexity do change."),
        ("Why does the embedding multiplier matter if RMSNorm removes scale?", "It removes it from what the first sublayer sees, but sublayer outputs are added to the raw residual stream, so the multiplier sets how large the embedding is next to every branch (12 against 0.22 per branch)."),
        ("Is the split exact?", "Yes: it copies rows, with no arithmetic."),
        ("Has the real model run?", "No. That needs the 5.16 GiB download, after the free disk is measured again; real-weight parity against <code>transformers</code> is the next measurement.")],
))

# ---------------------------------------------------------------------------------------------------------- 27 (068)
L.append(dict(
    n=27, slug="the-real-moe-through-the-engine", task="27", entry="068", journal="068-the-real-moe-through-the-engine.md",
    math=None, verify=None,
    title="The real MoE through the engine", date="2026-12-07", phase=5, tests=1748,
    question="The engine was built and tested on our own small MoE. Granite's real weights are now loadable. Does the same engine, unchanged, serve a mixture-of-experts of that shape in every configuration, and does our model equal the reference implementation on the real weights?",
    headline="The engine needed no change. The matrix passes on a Granite-shaped model in 32 combinations; on the real weights the logits differ from transformers' by 7.6e-5 at a scale of 20, the same top-8 experts are chosen for every token in every layer, and the greedy tokens are identical.",
    **{"try": "read the parity table: how large is float32 rounding through 24 layers?"},
    code=[("tests/test_engine_matrix.py", "the model axis: a Granite-shaped MoE, the gather path, quantization with the router excluded"), ("scripts/hf_parity.py", "our model against transformers on real weights: logits, routing, greedy tokens, a probe"), ("scripts/loader_memory.py", "peak memory of the old and the streaming loader")],
    body="\n".join([
        sec("The idea: two kinds of evidence",
            p("The <b>matrix</b> checks the engine: every request must get exactly the tokens <code>generate()</code> gives it alone, whatever features are on. It cannot check the model, because both sides run the same model code. The <b>parity check</b> checks the model: our implementation against Hugging Face's, loaded from the same files."),
            terms([("model axis", "the same matrix run on a second model, here a tiny random one with Granite's shape (8 experts, top-3, no shared expert, four scalars)"),
                   ("parity", "two implementations given the same weights and tokens produce the same logits, the same expert choices and the same tokens, to a stated tolerance"),
                   ("probe", "a deliberate tiny error (a norm gain times 1.0001) that the comparison must be able to see, or its silence means nothing")])),
        sec("What was measured: the real Granite-3.0-1B-A400M, float32 on the CPU",
            table(["prompt tokens", "max |logit difference|", "logit scale", "top-8 expert sets that differ"],
                  [["5", "5.82e-05", "19.1", "0 of 120"], ["20", "5.44e-05", "21.6", "0 of 480"], ["18", "7.58e-05", "24.2", "0 of 432"], ["28", "7.25e-05", "23.2", "0 of 672"], ["15", "5.53e-05", "20.6", "0 of 360"], ["22", "7.18e-05", "24.1", "0 of 528"]]),
            p(tag("measured") + " Greedy continuations from <code>generate()</code>, the engine and <code>transformers</code> were identical on all six prompts (one ends at the model's end-of-text token after five tokens). The probe reads <b>40x</b> the floor. Every engine feature (chunked prefill, prefix cache, speculation, preemption, the gather path, the HTTP server) passes on the real model on CPU and MPS; in bfloat16 each row is within twice the generate() yardstick."),
            measured_note("journal 068; one laptop; six short prompts. A correctness check of the import and the engine, not a statement about the model's quality or speed.")),
        sec("The loader's memory, and a claim I had to retract",
            p("I had written that the old loader needed the file plus an fp32 model (10.13 GiB; about 170 GiB for the 30B model). Measured, the old loader used 5.34 GiB in fp32, the same as the streaming one (5.36), because the weight file is memory-mapped and not owned memory. The saving is real only below fp32: <b>bf16 2.77 GiB against 5.9-6.2 GiB</b>."),
            table(["", "fp32", "bf16"], [["streaming loader", "5.36 GiB", "2.77 GiB"], ["old order (fp32 model first)", "5.34 GiB", "5.9-6.2 GiB"]]),
            measured_note("peak memory footprint (what the process owns), macOS, Granite. Resident size reads 10.5 GiB in every case because it counts the mapped file; it is the wrong measure.")),
        sec("What went wrong",
            wrong(["<b>The first parity run failed</b>: transformers stops at the model's end-of-text token and my script's engine did not. The model was right and my comparison was not set up like the reference. The first run's files are kept.",
                   "<b>I put a wrong memory baseline in two journals</b> before measuring it; they are corrected where written.",
                   "<b>The matrix passed on its first run</b>, which proves little, since both sides share the model code. Seven planted engine bugs, all caught, are the evidence that it can fail.",
                   "<b>Two gaps found, not fixed</b>: <code>generate()</code> has no stop token and the HTTP server does not stop at the model's end-of-text."])),
    ]),
    qa=[("Did the engine change?", "No. That is the result: nothing in it was specific to our own model."),
        ("Why compare in float32 on the CPU?", "It is the most deterministic setting, so a difference means the import is wrong, not that half precision is noisy."),
        ("Does passing parity mean Granite is good?", "No. It means our implementation computes what the reference computes from the same file."),
        ("What is next?", "Task 28 measures what a trained router does at inference: experts touched per step, imbalance and the gather crossover.")],
))

# ---------------------------------------------------------------------------------------------------------- 28 (069)
L.append(dict(
    n=28, slug="moe-inference-on-real-routing", task="28", entry="069", journal="069-moe-inference-on-real-routing.md",
    math="069-real-moe-inference.md", verify="verify_069_real_moe_inference.py",
    title="MoE inference on a real router", date="2026-12-07", phase=5, tests=1752,
    question="Lesson 17 measured what a mixture of experts costs at inference on our own under-trained 300M model. Does it hold for a real, fully trained router, and where does a decode step's time actually go?",
    headline="The bytes follow the same curve (×1.00 the active bytes at one token, ×2.53 at eight, ×3.03 at 32), but a trained router touches fewer experts than chance, two layers have an expert every token chooses, and the per-step copy of expert weights is 26-31% of a measured decode step.",
    **{"try": "read the touched-experts table: uniform prediction, popularity prediction and measurement side by side"},
    code=[("qwenmoe/infer/moe_stats.py", "StackTimer: times the per-step expert-weight copy; RoutingRecorder and the touched-experts formulas"), ("qwenmoe/model/moe.py", "_stack_expert_weights: the copy that is timed"), ("scripts/bench_moe.py", "--hf-dir and the new stack section")],
    body="\n".join([
        sec("The idea: the same questions, a trained router",
            p("Lesson 17 asked what \"cheap at inference\" means for the bytes a step reads, the evenness of expert use and expert parallelism, on a model whose router had seen 0.2% of its training. Granite-3.0-1B-A400M (32 experts, top-8, no shared expert, 24 layers, real weights) repeats it. "
              "Everything is float32 on one laptop: counts on the CPU, timings on the GPU (two runs ran out of GPU memory and are kept)."),
            terms([("always-on expert", "an expert chosen by every token, found by measurement: its load equals the number of tokens"),
                   ("popularity", "the fraction of tokens that have an expert in their top-8; summed over experts it is 8"),
                   ("stack copy", "<code>_stack_expert_weights</code>: a <code>torch.stack</code> that copies the touched experts' weights into one tensor, three per layer, on every forward")])),
        sec("What was measured: experts touched and bytes",
            table(["batch", "touched, uniform", "touched, from popularity", "touched, measured", "× the active bytes"],
                  [["1", "8.00", "8.00", "8.00", "1.00"], ["2", "14.00", "13.27", "13.16", "1.45"], ["4", "21.88", "19.73", "20.09", "2.06"], ["8", "28.80", "25.59", "25.42", "2.53"], ["16", "31.68", "29.32", "29.16", "2.86"], ["32", "32.00", "31.06", "31.05", "3.03"]]),
            p(tag("measured") + " Real routing touches fewer experts than a uniform router, and each expert's own popularity predicts the count to within 0.4. The imbalance factor can never exceed N/k = 4: the long-run mean is <b>2.55</b> (a uniform router gives 1.04), and in two layers one expert was chosen by all 8,192 tokens, which puts them exactly on the bound."),
            measured_note("journal 069; Granite-3.0-1B-A400M, FineWeb-Edu text, 3,384 layer-forwards per row. A different model, router, tokenizer and text from lesson 17's: compare shapes, not digits.")),
        sec("Where the time goes: a copy",
            table(["batch", "decode step (synchronised run)", "the copy", "share"],
                  [["1", "81.6 ms", "21.1 ms", "25.9%"], ["4", "135.6 ms", "38.8 ms", "28.6%"], ["8", "158.0 ms", "48.5 ms", "30.7%"], ["32", "194.9 ms", "58.7 ms", "30.1%"]]),
            p(tag("measured") + " The copy moves 1.125 GiB per step at one token (derived) at 54-75% of this laptop's copy bandwidth, so it cannot be made much faster, only removed; removing it would give at most ×1.35 at batch 1, a bound and not a measurement. The rest of the step (62 ms against an 8 ms byte floor) is <b>not explained</b>."),
            measured_note("MPS, float32, one laptop, ±20% between runs; shares are taken inside one synchronised run because the timer's synchronisation slows the step.")),
        sec("The gather path again",
            p(tag("measured") + " It wins only at one token (layer ×0.73, engine ×1.23) and is slower from two (×0.58 at batch 2, ×0.22 at 16); greedy tokens are identical throughout. The bytes of its extra copy explain the direction and a third to a half of the size; the rest is unexplained.")),
        sec("What went wrong",
            wrong(["<b>Two runs ran out of GPU memory</b> (batch 64; the long-run load section) and are kept; the count sections moved to the CPU.",
                   "<b>I wrote a hand-computed bound wrongly</b> (×1.3514 from a rounded share; the data give ×1.3486); the verify script asserts the derived value.",
                   "<b>Lesson 17 guessed a converged router would be flatter.</b> Granite's is more skewed (2.55 against 1.34), with caveats about different expert counts and text; I do not know why."])),
    ]),
    qa=[("Why does the popularity prediction work so well here?", "Not isolated. The decode batch mixes different prompts, so tokens are closer to independent than a single sequence's are."),
        ("Is the copy a problem?", "It is a third of this laptop's step. Whether it is on a GPU in bf16 is not predicted: task 29 measures that."),
        ("What is next?", "Task 29 needs a rented GPU. The ideas list after task 30 includes quantizing Granite and removing the copy.")],
))

# ---------------------------------------------------------------------------------------------------------- 30 (070)
L.append(dict(
    n=30, slug="dense-vs-moe-serving", task="30", entry="070", journal="070-dense-vs-moe-serving.md",
    math="070-dense-vs-moe-serving.md", verify="verify_070_dense_vs_moe.py",
    title="Dense against a mixture of experts", date="2026-12-07", phase=5, tests=1752,
    question="A mixture of experts reads fewer bytes per decode step than a dense model of the same era. On one laptop, with the same harness, is it faster?",
    headline="No. Granite reads 1.4 to 4 times fewer bytes than Qwen3-1.7B per step and takes 1.7 to 2.4 times longer: the dense model runs at ×1.5 of its byte floor, the MoE at ×10.",
    **{"try": "read the table: bytes, byte floor, measured step and the ratio to the floor, per batch size"},
    code=[("scripts/bench_batch.py", "the harness both models ran through"), ("qwenmoe/infer/budget.py", "weight_params: the bytes a step must read"), ("qwenmoe/infer/moe_stats.py", "StackTimer: the copy that is 29% of the MoE's gap")],
    body="\n".join([
        sec("The idea: a roofline says what is possible",
            p("A decode step cannot take less than the bytes it must read divided by the memory bandwidth. A dense model reads every weight. A mixture of experts reads the shared part plus the experts some token chose, so at small batch it reads far less. That is a <b>floor</b>, a lower bound, and the interesting number is how far each implementation sits above its own."),
            terms([("byte floor", "bytes a step must read ÷ the laptop's measured copy bandwidth (213.4 GB/s): 32.25 ms for Qwen3-1.7B at every batch size, 8.0 ms for Granite at one token"),
                   ("× floor", "the measured step divided by its floor: how far an implementation is from the roofline")])),
        sec("What was measured: same laptop, same harness, same dtype",
            table(["batch", "bytes: Qwen3 / Granite", "Qwen3 step (× floor)", "Granite step (× floor)", "Granite ÷ Qwen3"],
                  [["1", "6,882 / 1,715 MB", "47.9 ms (1.48)", "80.3 ms (10.0)", "1.68"], ["4", "6,882 / 3,540 MB", "64.8 ms (2.01)", "143.0 ms (8.6)", "2.20"], ["8", "6,882 / 4,345 MB", "91.5 ms (2.84)", "181.6 ms (8.9)", "1.99"], ["16", "6,882 / 4,910 MB", "89.5 ms (2.78)", "215.1 ms (9.3)", "2.40"]]),
            p(tag("measured") + " The MoE is slower at every batch size and its throughput is about half. Journal 069's per-step expert copy is 29% of its gap to the byte floor; the other 71% is <b>not explained</b>. Prefill, which is compute-bound, closes the gap (×1.87 at one request, ×1.08 at sixteen)."),
            measured_note("journal 070; MPS, float32, <code>bench_batch.py</code> static batching, median of 3, 64-token prompts, 32 new tokens, a laptop that was not idle; ±20% between runs. It is a statement about this implementation on this GPU, not about mixtures of experts, and says nothing about quality.")),
        sec("What the engine still lacks for a mixture of experts",
            p("No fused or grouped expert kernel (the per-step copy of expert weights is 26-31% of a decode step); no expert parallelism (every expert-parallel number is estimated); quantized experts never run; no stop at the model's end-of-text token in <code>generate()</code> or the server; nothing router-aware in the scheduler. And a list of what Phase 6 did not measure: anything on a GPU other than this laptop's, vLLM or SGLang, bf16 timings of the MoE, continuous-batching throughput for this comparison, long contexts, the other 71%.")),
        sec("What went wrong across Phase 6",
            wrong(["<b>I recommended a model that needs an 80 GB card</b> without pricing the hardware; the choice became Granite.",
                   "<b>I wrote a wrong memory baseline</b> into two journals before measuring it; corrected where written.",
                   "<b>My 062 guess that a converged router is flatter</b> was not supported by Granite (more skewed, with caveats)."])),
    ]),
    qa=[("Does this mean MoE is a bad idea for serving?", "No. It means our implementation on this GPU in float32 did not turn fewer bytes into a faster step."),
        ("What would explain the other 71%?", "Not known: no per-operation profile was taken. That is the next measurement."),
        ("What is next?", "Task 29 needs a rented GPU. On the laptop: a per-operation profile of a Granite decode step, then try removing the expert copy.")],
))

LESSONS = L
