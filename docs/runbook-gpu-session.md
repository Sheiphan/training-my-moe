# Runbook: a rented GPU session (inference spec tasks 5 `[GPU]` and 19)

> Journal [065](../journey_of_a_model/inference-engineering/065-preparing-for-the-gpu.md); revised 2026-12-06 for the plan revision (dense first): **the
> model compared is dense Qwen3-1.7B, in all three engines**. **Nothing on this page has run on a rented machine or a CUDA GPU.** Our half of the
> session was rehearsed end to end on a laptop (MPS, `--quick`); the open-engine scripts have only been dry-run, and their install and launch
> commands follow each project's documentation as of 2026-11-27. Check them against `--help` there.

## What the session produces

| Step | Result | Task |
|---|---|---|
| correctness check | the engine matches `generate()` on CUDA, float32 and bfloat16: the tiny model, our 300M checkpoint (correctness only), and Qwen3-1.7B | before anything |
| hardware | measured bandwidth and matmul peak (the roofline's inputs) | 5 |
| decode profile | step time, module times, host syncs, **GPU busy fraction, kernels per step, peak memory** | 5 `[GPU]` |
| `generate()` and the engine in process | the earlier laptop measurements, repeated | 19 |
| our server, vLLM, SGLang on one workload file | **the same Qwen3-1.7B weights** in all three: throughput against p99 latency, the knee of each | 19 |

## Before renting (on the laptop, costs nothing)

1. **Get the code there.** The `inference-engineering` branch is **not pushed**. Push it, or copy the repository.
2. **Pack what git does not carry** (about 4.05 GB: the 300M checkpoint `step_1231.pt`, which `latest.pt` points at, for the correctness check; its tokenizer; 2 MB of the corpus):
   ```bash
   uv run python scripts/gpu/pack.py
   ```
   Qwen3-1.7B is **not** packed: it is downloaded on the machine (4.06 GB of bfloat16 safetensors, from the file sizes of the local copy).
3. **Rehearse** (small sizes; the time is in the journal), so that a broken command is found for free. `<qwen3>` is the folder holding `config.json`,
   `tokenizer.json` and the safetensors (here, the Hugging Face cache snapshot of `Qwen/Qwen3-1.7B`):
   ```bash
   uv run --group realmodel python scripts/gpu_session.py ours --hf-dir <qwen3> --checkpoint runs/fineweb_300m/checkpoints/step_1231.pt \
       --device mps --quick --max-seq-len 512 --num-blocks 256 --max-num-batched-tokens 1024 --name rehearsal_qwen3
   ```
4. **Choose the machine.** Qwen3-1.7B is 4.06 GB in bfloat16 (the two safetensors files, 4,063,515,592 bytes) and about 8.1 GB in float32 (twice the bytes, **derived**).
   The KV cache is 28 layers x 2 x 8 KV heads x 128 head width = 57,344 values per token: 112 KiB per token in bfloat16, 224 KiB in float32; the default pool
   (1024 blocks of 16 tokens) is then 1.75 GiB / 3.5 GiB (**derived**, from `config.json` and `EngineConfig`). So our float32 run needs about 12 GB for weights and
   cache before activations, and any 16 GB card should hold it; **not measured**. vLLM and SGLang reserve a fraction of GPU memory by default, so run them one at a
   time and not beside our server. Disk: the model, the 300M checkpoint (4.05 GB) and two engine environments (**not measured**; budget generously, 100 GB or
   more). The open-engine installers expect a recent CUDA driver: check each project's current requirement against `nvidia-smi` first.
   DeepSeek-V2-Lite (15.7B, a 40 GB card per its model card) is no longer the comparison model, and Phase 6 did not choose it either: the real MoE is Granite-3.0-1B-A400M (journal 066), measured on the laptop in journals 067-070; running it on a GPU and in vLLM/SGLang is spec task 29, not done.

## On the machine

```bash
git clone <repository> && cd training-my-moe && git checkout inference-engineering
# from the laptop:  rsync -aP runs/gpu_bundle/ <user>@<host>:<repository folder>/
python3 scripts/gpu/pack.py --verify                 # the copy is what was packed
bash scripts/gpu/bootstrap.sh                        # uv, dependencies, "can torch see the GPU?"
```

### 1. Our engine

```bash
uv run --group realmodel hf download Qwen/Qwen3-1.7B --local-dir models/qwen3-1.7b
uv run --group realmodel python scripts/gpu_session.py ours --hf-dir models/qwen3-1.7b --checkpoint runs/fineweb_300m/checkpoints/step_1231.pt \
    --name h100 2>&1 | tee runs/gpu/h100.log
```

* `--hf-dir` is **the model measured**: the profile, `generate()`, the in-process engine and the HTTP server all load it, and the replay client takes its
  `tokenizer.json`. `--checkpoint` (optional) is our 300M model and is **only checked for correctness**; give `--checkpoint` alone to measure it instead.
  `--max-seq-len` (default 4096) is the context cap for Qwen3; the block pool (`--num-blocks` x the block size) must hold one full sequence.
* It runs the correctness checks first (a tiny model, the checkpoint, then Qwen3-1.7B, each in float32 and bfloat16) and **stops if any fails**.
* Every step is recorded in `runs/gpu/h100/session.json`. **Run the same command again after any interruption**: finished steps are skipped.
* `--rates` sets the load sweep (default 1 2 4 8 16 32 req/s). Look at the first results: if the knee is not inside the sweep, rerun the
  server steps with higher rates under a new `--name` (the workload file is per session and never rewritten).
* `--max-num-seqs 64 --num-blocks 1024 --max-num-batched-tokens 8192` are starting values, **not tuned**.

**If a correctness check fails**, read `logs/smoke_checkpoint.log` or `logs/smoke_hf.log`:

| What it says | What it means | Do |
|---|---|---|
| `MISMATCH` in float32 | a real difference from `generate()` | stop; it is a bug (or a CUDA kernel behaving unlike the CPU and MPS). Keep the report |
| `near_tie` in float32 | the two best tokens were equal to within a few representable steps | fine; the margins are printed |
| `within_precision` in bf16 | tokens differ, the engine is no further from float32 than the plain model is | expected in half precision (math doc 065, Part 5) |
| `MISMATCH` in bf16 only | engine error above twice the model's own | look at the row's two numbers; a bookkeeping bug would also show in float32 |
| `not_exercised` | a feature never ran with these prompts, so its pass means nothing | adjust the prompts or pool in `smoke.py` |

### 2. vLLM, then SGLang (one at a time, each in its own environment, **the same folder**)

```bash
bash scripts/gpu/serve_engine.sh vllm models/qwen3-1.7b runs/gpu/h100 --dtype bfloat16 --max-model-len 4096 --max-num-seqs 64   # shell 1: installs once, records versions, serves on :8000
curl -s http://127.0.0.1:8000/v1/models                                                # shell 2: the served model's name
uv run --group realmodel python scripts/gpu_session.py engine --name h100 --target vllm --url http://127.0.0.1:8000 \
    --model <name from /v1/models> --hf-dir models/qwen3-1.7b --meta runs/gpu/h100/vllm_meta.json
```

Then stop vLLM and repeat with `serve_engine.sh sglang models/qwen3-1.7b runs/gpu/h100 --dtype bfloat16 --context-length 4096 --max-running-requests 64`
(port 30000, `--target sglang`). `--label` names variants (`--label no_prefix_cache`) so they do not overwrite each other.

The extra flags put the three engines on equal footing where each has an equivalent: **bfloat16** (compare with our `http_ours_bfloat16`, not float32), a 4096-token
context, 64 concurrent sequences (our `--max-num-seqs 64`). **The flag names are from memory of each project's documentation, not checked on a machine**:
read `--help` first and record any difference. Replay uses the same `tokenizer.json` for all three, so every engine receives the same token ids.

**Check before believing a number** (the client prints these as warnings):

* `usage_missing` above 0: the engine sent no usage chunk, so tokens were counted by events and TPOT is too high.
* `wrong_length` above 0: `ignore_eos` was not honoured; throughput and TPOT are not comparable.
* failed requests with a 400: the message is in the output file; a field the engine does not accept.
* fewer than 100 admitted requests: the "p99" is a maximum.

### 3. Bring it home, then stop the machine

```bash
uv run python scripts/gpu_session.py collect --name h100          # runs/gpu/h100.tar.gz
rsync -P <user>@<host>:<repo>/runs/gpu/h100.tar.gz runs/gpu/      # from the laptop; check it opens BEFORE terminating the machine
```

Also copy `runs/gpu/h100.log`. **Terminate the instance** (a stopped instance may still bill for its disk).

## The apples-to-oranges list (write it first in the journal entry)

Model, weights, tokenizer, workload file and (set by flag) dtype and context length are **equal**: one Qwen3-1.7B folder, three engines. What still differs, and
must be listed with whatever the logs show for each:

* **Kernels and attention implementation**: ours are PyTorch's operators (attention through `scaled_dot_product_attention` over a gathered paged cache);
  theirs are their own, usually fused, kernels.
* **CUDA graphs and compilation**: ours runs eagerly (no `torch.compile`, no graphs: the cache grows every step, journal 065). Whether theirs are on is in their
  startup logs; read it, do not assume.
* **Scheduler and block management**: different policies and block sizes; ours is the one in this repository.
* **Prefix caching and similar defaults**: ours is off (`EngineConfig.prefix_caching`); the open engines may enable a prefix cache by default. The replay prompts come
  from one corpus, so a cache can make their prefill cheaper for reasons unrelated to kernels. **Check each engine's startup log**, and run a `--label no_prefix_cache` variant
  if it is on.
* **Sampling and detokenization paths** (our sampling is float32 by construction, journal 065), and the HTTP front end.
* **Hardware use**: our engine and the open engines are each given the whole GPU, one at a time.

A gap is attributed to one of these only where a measurement isolates it (one flag turned at a time, a profile); otherwise it is written "unexplained".
The 300M model is **not** in this comparison: it is a correctness check only.

## What is not prepared

* **Tasks 21 and 22** (tensor parallelism, expert parallelism, prefill/decode disaggregation) need a multi-GPU machine. `serve_engine.sh`
  passes extra flags through (`--tensor-parallel-size 2` for vLLM, `--tp 2` for SGLang), but no scaling script, all-reduce profile or
  disaggregated launch is written.
* **`torch.compile` and CUDA graphs** on our decode step (task 5): the KV cache grows every step, so shapes change; a static-shape path is needed first.
* **Cause attribution** inside the open engines (their schedulers, CUDA graphs, kernels) is manual: turn one flag at a time and use `--label`.
