# Runbook: a rented GPU session (inference spec tasks 5 `[GPU]` and 19)

> Journal [065](../journey_of_a_model/inference-engineering/065-preparing-for-the-gpu.md). **Nothing on this page has run on a rented machine or a
> CUDA GPU.** Our half of the session was rehearsed end to end on a laptop (MPS, `--quick`); the open-engine scripts have only been
> dry-run, and their install and launch commands follow each project's documentation as of 2026-11-27. Check them against `--help` there.

## What the session produces

| Step | Result | Task |
|---|---|---|
| correctness check | the engine matches `generate()` on CUDA, float32 and bfloat16 | before anything |
| hardware | measured bandwidth and matmul peak (the roofline's inputs) | 5 |
| decode profile | step time, module times, host syncs, **GPU busy fraction, kernels per step, peak memory** | 5 `[GPU]` |
| `generate()` and the engine in process | the earlier laptop measurements, repeated | 19 |
| our server, vLLM, SGLang on one workload file | throughput against p99 latency, the knee of each | 19 |

## Before renting (on the laptop, costs nothing)

1. **Get the code there.** The `inference-engineering` branch is **not pushed**. Push it, or copy the repository.
2. **Pack what git does not carry** (about 4.05 GB: the checkpoint, its tokenizer, 2 MB of the corpus):
   ```bash
   uv run python scripts/gpu/pack.py
   ```
3. **Rehearse** (about 11 minutes here), so that a broken command is found for free:
   ```bash
   uv run python scripts/gpu_session.py ours --checkpoint runs/fineweb_300m/checkpoints/latest.pt --device mps --quick --name rehearsal
   ```
4. **Choose the machine.** The model card of DeepSeek-V2-Lite (the spec's "smallest DeepSeek-V2-family checkpoint": 15.7B parameters, 2.4B active
   per token, per its paper) asks for **40 GB** of GPU memory for bfloat16 inference, so a 24 GB card is not enough for it. Our 300M model fits
   anything. Disk: allow room for the model download and two engine environments (**not measured**; budget generously, 150 GB or more).
   The open-engine installers expect a recent CUDA driver: check each project's current requirement against the machine's `nvidia-smi` first.

## On the machine

```bash
git clone <repository> && cd training-my-moe && git checkout inference-engineering
# from the laptop:  rsync -aP runs/gpu_bundle/ <user>@<host>:<repository folder>/
python3 scripts/gpu/pack.py --verify                 # the copy is what was packed
bash scripts/gpu/bootstrap.sh                        # uv, dependencies, "can torch see the GPU?"
```

### 1. Our engine

```bash
uv run python scripts/gpu_session.py ours --checkpoint runs/fineweb_300m/checkpoints/latest.pt --name h100 2>&1 | tee runs/gpu/h100.log
```

* It runs the correctness check first (a tiny model, then the checkpoint, float32 and bfloat16) and **stops if either fails**.
* Every step is recorded in `runs/gpu/h100/session.json`. **Run the same command again after any interruption**: finished steps are skipped.
* `--rates` sets the load sweep (default 1 2 4 8 16 32 req/s). Look at the first results: if the knee is not inside the sweep, rerun the
  server steps with higher rates under a new `--name` (the workload file is per session and never rewritten).
* `--max-num-seqs 64 --num-blocks 1024 --max-num-batched-tokens 8192` are starting values, **not tuned**.

**If the correctness check fails**, read `logs/smoke_checkpoint.log`:

| What it says | What it means | Do |
|---|---|---|
| `MISMATCH` in float32 | a real difference from `generate()` | stop; it is a bug (or a CUDA kernel behaving unlike the CPU and MPS). Keep the report |
| `near_tie` in float32 | the two best tokens were equal to within a few representable steps | fine; the margins are printed |
| `within_precision` in bf16 | tokens differ, the engine is no further from float32 than the plain model is | expected in half precision (math doc 065, Part 5) |
| `MISMATCH` in bf16 only | engine error above twice the model's own | look at the row's two numbers; a bookkeeping bug would also show in float32 |
| `not_exercised` | a feature never ran with these prompts, so its pass means nothing | adjust the prompts or pool in `smoke.py` |

### 2. vLLM, then SGLang (one at a time, each in its own environment)

```bash
uv run hf download deepseek-ai/DeepSeek-V2-Lite --local-dir models/dsv2lite
bash scripts/gpu/serve_engine.sh vllm models/dsv2lite runs/gpu/h100                    # shell 1: installs once, records versions, serves on :8000
curl -s http://127.0.0.1:8000/v1/models                                                # shell 2: the served model's name
uv sync --group realmodel
uv run --group realmodel python scripts/gpu_session.py engine --name h100 --target vllm --url http://127.0.0.1:8000 \
    --model <name from /v1/models> --tokenizer-json models/dsv2lite/tokenizer.json --meta runs/gpu/h100/vllm_meta.json
```

Then stop vLLM and repeat with `serve_engine.sh sglang ...` (port 30000, `--target sglang`). `--label` names variants (`--label no_prefix_cache`)
so they do not overwrite each other.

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

Our server runs a **300M**-parameter MoE from this repository in PyTorch; vLLM and SGLang run **DeepSeek-V2-Lite** (15.7B, MLA attention). Different
models, different tokenizers (so different token contents, the same lengths), different kernels (ours: PyTorch's; theirs: their own), possibly
different precisions. The comparison is at the level of **a workload**: what each stack does with the same lengths arriving at the same instants.
A gap is attributed to a cause only where a measurement isolates it; otherwise it is written "unexplained".

## What is not prepared

* **Tasks 21 and 22** (tensor parallelism, expert parallelism, prefill/decode disaggregation) need a multi-GPU machine. `serve_engine.sh`
  passes extra flags through (`--tensor-parallel-size 2` for vLLM, `--tp 2` for SGLang), but no scaling script, all-reduce profile or
  disaggregated launch is written.
* **`torch.compile` and CUDA graphs** on our decode step (task 5): the KV cache grows every step, so shapes change; a static-shape path is needed first.
* **Cause attribution** inside the open engines (their schedulers, CUDA graphs, kernels) is manual: turn one flag at a time and use `--label`.
