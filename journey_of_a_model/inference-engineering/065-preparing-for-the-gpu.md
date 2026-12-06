# 065 — Preparing for the GPU: five tools written on a laptop, and two half-precision bugs they turned up

**Type:** tooling + bug fixes + measurement (preparation for tasks 5 `[GPU]` and 19 of `.kiro/specs/inference-engineering/`; follow-up to [064](064-capacity-overload-and-faults.md)). **Neither task is done: nothing here has run on a CUDA GPU.** · **Date:** 2026-11-27

> **Full derivation:** [`docs/math/inference-engineering/065-half-precision.md`](../../docs/math/inference-engineering/065-half-precision.md): what bf16 rounds, RoPE with rounded frequencies, why a bf16 cumulative sum cannot reach most tokens, time per token by events against tokens, and what "the engine is right" means in half precision.
> Reproduced by [`verify_065_half_precision.py`](../../docs/math/inference-engineering/verify_065_half_precision.py).
> **Run it:** [`docs/runbook-gpu-session.md`](../../docs/runbook-gpu-session.md).

## TL;DR

- **The question.** Time on a rented GPU costs money by the hour. What can be written, tested and found broken before renting one?
- **Five things built.** (1) a [`--dtype`](../../qwenmoe/infer/precision.py) flag on the server and 13 other scripts; (2) a correctness check for the machine's device, [`scripts/gpu_smoke.py`](../../scripts/gpu_smoke.py); (3) GPU measurements in the decode profiler ([`gpu_profile.py`](../../qwenmoe/infer/gpu_profile.py)); (4) one client that replays a workload against our server, vLLM or SGLang, [`scripts/replay.py`](../../scripts/replay.py); (5) a resumable session runner, a packer for the files git does not carry, and launch scripts ([`scripts/gpu_session.py`](../../scripts/gpu_session.py), [`scripts/gpu/`](../../scripts/gpu/)).
- **Two bugs in half precision**, found before anyone relied on them. `model.to(bfloat16)` also rounded RoPE's frequencies; and sampling summed probabilities in bf16, so with a seeded request **34%** of the probability mass at our vocabulary, and **87%** at Qwen3's, could never be drawn. Both fixed; float32 behaviour is unchanged.
- **A correction to [061](061-quantization.md):** its bf16 quality rows were measured with the rounded frequencies. Re-run on the same windows: Qwen3 **+0.20%** perplexity, not +0.27%; ours +0.02%, unchanged.
- **The correctness check was wrong twice before it was right.** In bf16, "the engine gives `generate()`'s tokens" is not a valid test: `generate()` does not agree with itself. The check now compares both against float32.
- **Rehearsed:** our half of the GPU session runs end to end on this laptop (MPS, small sizes): 12 of 12 steps, 10.8 minutes. The open-engine scripts have only been dry-run.
- **Tests:** 72 new; 31 of 31 planted bugs caught; suite **1,670 passed, 2 skipped** on this laptop (was 1,598 + 2).

## The question

Tasks 19, 21 and 22 need rented hardware. A session there is wasted by a misspelt flag, a dependency that does not install, a result that cannot be traced to a command, or, worst, numbers from an engine that is quietly wrong on that device. All but the last can be rehearsed anywhere, and the last can be *checked for* anywhere.

## Terms

- **bfloat16 (bf16).** A 16-bit floating-point format with float32's range and 8 significant bits of precision (math doc 065, Part 1). Half the memory and bandwidth of float32.
- **Buffer.** A tensor a model holds that is not a trained weight, such as RoPE's table of frequencies. `Module.to(dtype)` converts buffers too.
- **Smoke check.** A fast pass over everything that must work before measuring anything.
- **Yardstick.** Here: how far the same half-precision model is from float32 *without* the engine; the engine is judged against it.
- **TTFT, TPOT, open loop.** Time to first token; time per output token after it; a load whose send instants do not wait for earlier answers ([064](064-capacity-overload-and-faults.md)).
- **Rehearsal.** The whole session with small sizes on whatever machine is at hand: it proves the commands run, not what a GPU measures.

## How it fits together

```mermaid
flowchart TB
  subgraph laptop["laptop"]
    K["pack.py<br/>checkpoint, tokenizer,<br/>2 MB of corpus + sha256"] 
    RH["gpu_session.py ours --quick<br/>(rehearsal)"]
  end
  subgraph box["rented machine"]
    B["bootstrap.sh"] --> S["gpu_smoke.py<br/>float32 + bf16 (REQUIRED)"]
    S -->|passes| M["hardware, profile,<br/>generate, engine, our server"]
    S -->|MISMATCH| STOP["stop: no measurements"]
    E["serve_engine.sh<br/>vLLM or SGLang"] --> RP["replay.py<br/>the same workload file"]
    M --> W["workload.json"] --> RP
    M --> J["session.json: command,<br/>duration, environment"]
    RP --> J
  end
  K -->|rsync| B
  J --> C["collect: one archive"]
```

## 1. The precision flag, and the first bug

`--dtype {float32, bfloat16}` goes through one function, [`to_inference`](../../qwenmoe/infer/precision.py); float32, the default, is what every earlier measurement used. `float16` is not offered (it overflows above 65,504).

Writing it meant asking what `model.to(torch.bfloat16)` converts. The answer is every floating buffer, including RoPE's frequencies and ALiBi's slopes. An "engine equals `generate()`" check cannot see this: both sides share the buffer. [`positional.py`](../../qwenmoe/model/positional.py) now recomputes them in float32 after a conversion to half precision.

**I overstated this one at first.** I computed that the *angle* error reaches 4.7 rad by position 4,096 and said the error grows along the sequence. Attention depends on the difference between two positions, so what grows is the error between distant tokens, and when I measured perplexity on 2,048-token windows, neither version won consistently (every figure within 0.31% of float32). The fix is right, the effect on quality is small.

| Qwen3-1.7B, bf16 against float32, MPS (measured) | rounded frequencies | exact |
|---|---|---|
| 32 windows of 256 tokens (journal 061's) | +0.27%, top-1 agrees 0.977 | **+0.20%**, 0.977 |
| our 300M model, the same protocol | +0.02%, 0.986 | +0.02%, 0.986 |

## 2. The second bug: sampling in bf16

Sampling took the softmax and the running sum in the logits' type. A bf16 running sum cannot resolve a small step near 1, so tokens whose cumulative value rounds to their predecessor's can never be drawn: 494 of 1,000 equal tokens, and 34.2% / 86.5% of the mass on random logits at 4,097 / 151,936 vocabulary (computed; math doc 065, Part 3). The fix casts to float32 in [`filtered_probs` and `draw_from_cdf`](../../qwenmoe/model/generate.py). No earlier result used seeded sampling in half precision; the flag would have exposed it on the first GPU run.

## 3. The correctness check, and the two ways I got it wrong

[`scripts/gpu_smoke.py`](../../scripts/gpu_smoke.py) runs every engine configuration (plain, chunked, prefix cache, speculation, tight pool, all together, the MoE gather path, MTP where the model has a head, an int8 cache) and one pass through the HTTP server against `generate()` **on the same device**.

- **First rule:** a different token is excused if the two best logits were within a few representable steps. On the 300M model in bf16 it reported a mismatch with a margin of 0.56 logits. Investigating: at that step `generate()` itself was 0.45 logits from float32, the engine closer than the reference. The same configuration was exact in float32. **The rule was testing the wrong thing.**
- **Second rule:** compare errors against float32, with `generate()`'s error as the yardstick. On a tiny model, speculative decoding with the MTP head then "failed": a drafter makes the engine read prefixes `generate()` never sees. The yardstick is now also the plain model's error **on exactly those prefixes**.
- **Third rule (current):** float32 must give identical tokens; in bf16 the engine's error against float32 must be at most twice the yardstick (a chosen allowance). On the 300M model on MPS the engine's error is 0.58–1.00 logits against a yardstick of 0.99.

It also refuses to count a pass whose feature never ran (`not_exercised`): the first version reported "ok" for a tight pool that never preempted and a prefix cache that never hit, because the prompts were too short for a 16-token block. And its HTTP row compares the server with the engine called directly, exactly; the first version excused any difference in half precision.

| 300M model, MPS (measured) | float32 | bfloat16 |
|---|---|---|
| engine configurations | all 7 exact: 8/8 requests | within precision; 4–6 of 8 requests identical to `generate()` |
| HTTP server against the engine | 8/8 | 8/8 |
| engine error / yardstick (logits) | — | 0.58–1.00 / 0.99 |

**What this means for the GPU session:** in bf16, do not expect token-for-token reproducibility between batch sizes, or between this engine and `generate()`.

## 4. GPU profiling

[`profile_decode.py`](../../scripts/profile_decode.py) measured the host side only, because on MPS the profiler reports no kernel durations. On CUDA it now also records the device's events: busy time (the **union** of kernel and copy intervals), its share of the step, kernels and copies per step, top kernels, and peak memory. **Only the arithmetic is tested**, on made-up events; the CUDA path has never executed.

## 5. One client for three servers

[`replay.py`](../../scripts/replay.py) reads a workload file (open loop only) and sends it to any `/v1/completions` server: token-id prompts, exactly the asked-for number of tokens (`ignore_eos` for vLLM and SGLang; our server never stops early), greedy, streamed, with `stream_options.include_usage`. I checked those fields against the two projects' request schemas; **whether either engine actually sends the final usage chunk I could not confirm**, so the client counts the answers that came without one, and those whose length differs from the request, and warns.

To compare like with like, this server now honours `stream_options.include_usage` (absent by default, so existing responses are unchanged). Counting tokens by stream events overstates time per token when an event carries several. Checked for [064](064-capacity-overload-and-faults.md): on this server 120 requests of that load gave 5,760 events for 5,760 tokens, so its figures stand.

## 6. The session

[`gpu_session.py`](../../scripts/gpu_session.py) runs the steps in order, with the correctness check first and **required**; records each command, duration, environment and the git commit; skips finished steps when run again; and writes one workload file per session that later runs never change. [`pack.py`](../../scripts/gpu/pack.py) gathers the 4.05 GB git does not carry, with SHA-256 sums; [`serve_engine.sh`](../../scripts/gpu/serve_engine.sh) installs and starts vLLM or SGLang in its own environment and records the versions; [`bootstrap.sh`](../../scripts/gpu/bootstrap.sh) sets the machine up.

**Rehearsal (measured, MPS, `--quick`):** 12/12 steps, 10.8 minutes, of which the checkpoint correctness check was 230 s (it computes a float32 forward for every prefix the engine reads; on this laptop each new shape is also compiled).

## 7. Update, 2026-12-06: the session now runs Qwen3-1.7B (plan revision, dense first)

The plan changed after this entry was written: the 300M MoE is not trained further, and the comparison in task 19 is **dense Qwen3-1.7B in all three engines**, from one downloaded folder. What changed in the tooling:

- [`gpu_session.py ours`](../../scripts/gpu_session.py) takes `--hf-dir` (the model measured: profile, `generate()`, in-process engine, HTTP server and the replay client's tokenizer) and `--max-seq-len` (the serving cap). `--checkpoint` may still be given beside it: the 300M model is then **checked for correctness and never measured**. `--checkpoint` alone behaves as before. `gpu_session.py engine --hf-dir` takes the same folder's `tokenizer.json`, so the three engines receive the same token ids. `profile_decode.py` and `bench_infer.py` gained `--max-seq-len`.
- [`docs/runbook-gpu-session.md`](../../docs/runbook-gpu-session.md) is rewritten for that comparison: the download, the equal-footing flags (bfloat16, a 4096 context, 64 sequences; **flag names for vLLM and SGLang are from memory, not checked on a machine**), derived memory figures (4.06 GB of bf16 weights, 112 KiB of KV cache per token), and a new apples-to-oranges list with prefix-cache defaults on it.
- **The rehearsal found a defect in the correctness check, on the first Qwen3 run.** `smoke_hf` failed with two rows `not_exercised`: the check sizes its tight pool from the model's context cap, and at the cap of 512 that the session passed, eight Qwen3 prompts of 10 to 23 tokens plus 24 new ones never overflowed it, so preemption never happened and the "pass" proved nothing. **Measured** on float32 (MPS): cap 512 leaves `tight pool` and the combined row idle; cap 256 exercises preemption but leaves the combined row's prefix reuse at 0 hits (all eight requests are admitted at once, and the 22-token shared opening is one 16-token block); cap 128 (4-token blocks) exercises every row. [`gpu_smoke.py`](../../scripts/gpu_smoke.py) now defaults to 128 for `--hf-dir` and the session no longer hands it the serving cap. The check refusing a pass it could not justify is the design working; the cause of the idle rows (the prompts are short for this tokenizer, the cap is large) was found by measuring it, not by reading the code.
- **Limit that follows:** the Qwen3 correctness check runs at a 128-token cap with 4-token blocks, not the 16-token blocks and 4096 cap of the serving steps. The 16-token-block engine is covered by the tiny and 300M rows, not by a Qwen3 row.

**Rehearsal, Qwen3-1.7B (measured, MPS, `--quick`):** 13/13 steps, 10.4 minutes of step time (smoke 58 s tiny, 179 s for the 300M checkpoint, 181 s Qwen3; the measurements a few seconds to 39 s each). The two Qwen3 smoke runs passed (float32: every row exercised; bfloat16: every exact row `within_precision`; engine error against float32 between 1.31 and 1.87 logits, the plain model's own 1.33, so the allowance of twice that, 2.66, was not reached; 5 to 7 of 8 requests token-for-token equal to `generate()`, which in bf16 is not expected to be 8 of 8, see section 3). The HTTP replays admitted 12/12 requests with no `usage_missing` and no `wrong_length`; the client warned, correctly, that 12 requests make the "p99" a maximum. **These numbers prove the commands run. They are not results and say nothing about a GPU.**

## What went wrong along the way

- **My first bf16 check agreed with itself.** "Engine equals `generate()` in bf16" passed on a tiny model for 8 tokens and told me nothing about the shared buffer.
- **I told you the angle error grows along the sequence before measuring its effect.** It does not matter that way.
- **The correctness check needed three designs**, each of the first two disproved by a measurement rather than loosened until it passed.
- **Two rows of the first smoke check proved nothing** (a pool that never preempted, a cache that never hit).
- **The replay client wrote rates in the order given**, which the capacity planner rejects; a test against our real server found it.

## Tests

[`test_half_precision.py`](../../tests/test_half_precision.py) (17), [`test_smoke.py`](../../tests/test_smoke.py) (17: planted faults in decode, verify, the server and the position buffers must each be found, in their own row; two run on whatever accelerator is present, so on a rented machine they run on CUDA), [`test_gpu_profile.py`](../../tests/test_gpu_profile.py) (5), [`test_replay.py`](../../tests/test_replay.py) (8: against this server and a stand-in that behaves in the ways an engine might), [`test_gpu_session.py`](../../tests/test_gpu_session.py) (18: flags exist in the scripts they are passed to, a failed check stops the session, finished steps are not repeated, a damaged copy is reported) and 7 in [`test_server.py`](../../tests/test_server.py) for stream usage. Suite: **1,670 passed, 2 skipped** (was 1,598 + 2).

**Mutation check:** 31 planted bugs (a buffer kept in bf16 or cast back; a sum or softmax in the logits' type; `--dtype` ignored; each of the check's judgements disabled; verify rows read from the wrong columns; the engine used as its own yardstick; profiler overlaps, copies and annotations miscounted; tokens counted by events or usage never read; the usage chunk missing, always sent or unvalidated; no `ignore_eos`; a closed-loop workload or unsorted rates accepted; a failed check not stopping the session, a lost output not rerun, a rewritten workload, a server left running, a CPU fallback accepted; a packed file unchecked or a symlink copied), all caught.

## Limits

- **No CUDA, no rented machine, no vLLM or SGLang.** The bootstrap script has only been seen to refuse a machine without a GPU; the engine scripts only dry-run; the profiler's device path only tested on made-up events.
- **The half-precision check is an allowance, not a proof.** A fault smaller than twice the model's own bf16 noise passes there; float32 is the sharp test. Run both.
- **Task 5 also asks for `torch.compile` and CUDA graphs on the decode step. That is not prepared.** Our decode path grows the KV cache every step, so shapes change each time; a fair comparison needs a static-shape decode path, which does not exist.
- **Tasks 21–22 (tensor and expert parallelism, disaggregation) are not prepared** beyond passing flags through to the engines.
- **The rounded-frequency measurement is Qwen3 on MPS**, six long windows; the long-position comparison is not resolved by that sample.
- **The loss-free router bias** (a buffer in some of our model variants) is still converted by a dtype move; it is part of the saved weights and was left as it is.
- **Part B (Qwen3)** was not in the session runner when this entry was written; it is now (section 7).

## Questions that might come to mind

**Why not simply measure everything in float32 on the GPU and skip bf16?** A GPU is bought for half precision; comparing against engines that run in bf16 while we run float32 would measure the format, not the engines.

**Does `within_precision` mean the answers are right?** It means the engine adds no error beyond what the same model already has in that precision. Whether bf16 is good enough is journal 061's question (+0.02% and +0.20% perplexity).

**Why rehearse with `--quick` if the numbers are meaningless?** To find the broken command, the missing file and the wrong flag while they cost nothing.

**Can the open engines' results be compared with ours?** Only as stacks: different models, tokenizers and kernels. The runbook's list says so and the journal for task 19 must open with it.

## Sources

- vLLM, [OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/) and its [completion request schema](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/completion/protocol.py); [quickstart](https://docs.vllm.ai/en/stable/getting_started/quickstart/).
- SGLang, [request schema](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/openai/protocol.py), [server arguments](https://docs.sglang.io/advanced_features/server_arguments.html), [install](https://docs.sglang.io/get_started/install.html).
- DeepSeek-V2, [arXiv:2405.04434](https://arxiv.org/abs/2405.04434); the [DeepSeek-V2-Lite model card](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite).
- Kalamkar et al., "A Study of BFLOAT16 for Deep Learning Training" — [arXiv:1905.12322](https://arxiv.org/abs/1905.12322).
