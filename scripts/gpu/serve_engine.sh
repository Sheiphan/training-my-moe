#!/usr/bin/env bash
# Install (once) and start an open engine in its own environment, and record exactly what was started (journal 065).
# NOT yet run: the install and launch commands follow each project's documentation as of 2026-11-27 and must be checked
# against `--help` on the machine.
#
#   bash scripts/gpu/serve_engine.sh vllm   models/qwen3-1.7b runs/gpu/<name> [extra server flags...]
#   bash scripts/gpu/serve_engine.sh sglang models/qwen3-1.7b runs/gpu/<name> --tp 2
#
# The model is the SAME downloaded Qwen3-1.7B folder that `gpu_session.py ours --hf-dir` loads (plan revision 2026-12-06),
# so model, weights and tokenizer are equal across the three engines. Any other model (a Phase 6 MoE) is a path or a hub name.
# --trust-remote-code is kept from the first draft; Qwen3 does not need it.
# Environment: PORT (default 8000 for vllm, 30000 for sglang), VENVS (default .venvs).
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ $# -lt 3 ]; then sed -n '2,12p' "$0" >&2; exit 2; fi
engine=$1 model=$2 out=$3; shift 3
VENVS=${VENVS:-.venvs}
case $engine in
    vllm)   PORT=${PORT:-8000};  cmd=("$VENVS/vllm/bin/vllm" serve "$model" --port "$PORT" --trust-remote-code "$@") ;;
    sglang) PORT=${PORT:-30000}; cmd=("$VENVS/sglang/bin/python" -m sglang.launch_server --model-path "$model" --port "$PORT" --trust-remote-code "$@") ;;
    *) echo "engine must be vllm or sglang, not '$engine'" >&2; exit 2 ;;
esac
if [ "${DRY_RUN:-0}" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; exit 0; fi
mkdir -p "$out"
meta="$out/${engine}_meta.json"

if [ ! -x "$VENVS/$engine/bin/python" ]; then
    uv venv --python 3.12 --seed "$VENVS/$engine"
    case $engine in
        vllm)   VIRTUAL_ENV="$VENVS/vllm"   uv pip install vllm --torch-backend=auto ;;
        sglang) VIRTUAL_ENV="$VENVS/sglang" uv pip install --prerelease=allow sglang ;;
    esac
fi
VIRTUAL_ENV="$VENVS/$engine" uv pip freeze > "$out/${engine}_freeze.txt"

# the record beside the numbers: the command, the installed version, the hardware
"$VENVS/$engine/bin/python" - "$engine" "$meta" "${cmd[@]}" <<'PY'
import importlib.metadata, json, subprocess, sys
engine, meta, cmd = sys.argv[1], sys.argv[2], sys.argv[3:]
def run(*c):
    try:
        return subprocess.run(c, capture_output=True, text=True, timeout=60).stdout.strip()
    except OSError as exc:
        return f"unavailable ({exc})"
versions = {}
for name in (engine, "torch", "transformers"):
    try:
        versions[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        versions[name] = "not installed"
json.dump({"engine": engine, "command": cmd, "versions": versions,
           "environment": {"device": "cuda", "nvidia_smi": run("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv")}},
          open(meta, "w"), indent=2)
PY
echo "wrote $meta; starting on port $PORT (leave this running, and replay from another shell)"
exec "${cmd[@]}"
