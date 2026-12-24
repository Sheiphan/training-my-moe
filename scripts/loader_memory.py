#!/usr/bin/env python
"""Peak memory of loading a checkpoint, by the old order and by the streaming loader (journal 068).

    /usr/bin/time -l .venv/bin/python scripts/loader_memory.py <mode> <folder>      # macOS: read "peak memory footprint"
    modes: stream_fp32  stream_bf16  old_fp32  old_bf16

`old_*` is the loader before task 26: read the whole file, build an fp32 model, copy, then convert. Run the interpreter
directly, not through `uv run` (the wrapper's footprint is what `time` would report). The number that matters is the **peak memory
footprint**, the memory the process owns. "maximum resident set size" also counts the pages of the memory-mapped weight file,
which the system can drop, and reads the same in every mode (10.5 GiB for Granite in fp32), so it does not distinguish them.
"""
import json
import resource
import sys

import torch

from qwenmoe.infer import hf_import

mode, folder = sys.argv[1], sys.argv[2]
if mode.startswith("stream"):
    model, _ = hf_import.load_qwen3(folder, dtype=torch.float32 if mode.endswith("fp32") else torch.bfloat16, max_seq_len=256)
elif mode in ("old_fp32", "old_bf16"):
    hf = json.load(open(folder + "/config.json"))
    with hf_import._skip_random_init():
        model = hf_import.QwenMoEModel(hf_import.config_from_hf(hf, max_seq_len=256))
    hf_import.load_state(model, hf_import.read_safetensors(folder), family=hf["model_type"])
    model = model.eval().to(torch.bfloat16) if mode == "old_bf16" else model.eval()
else:
    sys.exit(__doc__)
print(json.dumps({"mode": mode, "parameters": sum(p.numel() for p in model.parameters()),
                  "max_resident_GiB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2)}))
