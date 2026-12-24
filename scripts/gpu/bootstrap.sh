#!/usr/bin/env bash
# First command on a rented Linux GPU machine (journal 065; docs/runbook-gpu-session.md). NOT yet run on one.
#   bash scripts/gpu/bootstrap.sh
# Installs uv if missing, installs this repository, and checks that the GPU is visible and the copied files are present.
set -euo pipefail
cd "$(dirname "$0")/../.."

command -v nvidia-smi >/dev/null || { echo "no nvidia-smi: this is not a CUDA machine" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv sync

uv run python - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.exit(f"torch {torch.__version__} (built for CUDA {torch.version.cuda}) cannot see a GPU: check the driver version")
print("torch", torch.__version__, "CUDA", torch.version.cuda, "|", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
PY

missing=0
for f in runs/fineweb_300m/checkpoints/latest.pt .cache/data/fineweb_edu_3500Mchars_bpe4096/tokenizer.json .cache/data/fineweb_edu_400Mchars.txt; do
    [ -s "$f" ] || { echo "missing: $f   (on the laptop: uv run python scripts/gpu/pack.py)" >&2; missing=1; }
done
[ "$missing" = 0 ] || exit 1
df -h . | tail -1
echo "ready. Next: uv run python scripts/gpu_session.py ours --checkpoint runs/fineweb_300m/checkpoints/latest.pt --name <name>"
