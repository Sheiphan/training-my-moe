#!/usr/bin/env python
"""Gather the files a rented machine needs that git does not carry, into one folder with the same relative paths (journal 065).

    uv run python scripts/gpu/pack.py                       # writes runs/gpu_bundle/ and prints the rsync commands
    rsync -aP runs/gpu_bundle/ <user>@<host>:<repo>/        # from the laptop, after cloning the repository there

Three things: the checkpoint (symlinks are followed, so `latest.pt` arrives as a real file), its tokenizer, and the first
`--corpus-bytes` bytes of the text the benchmark prompts are cut from. The benchmarks read at most the first 300,000
characters, so the whole 400 MB file is not needed; the cut is recorded in the manifest. SHA-256 sums are written so the copy
can be checked there with `python scripts/gpu/pack.py --verify`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = Path("runs/fineweb_300m/checkpoints/latest.pt")
CORPUS = Path(".cache/data/fineweb_edu_400Mchars.txt")
CORPUS_BYTES = 2_000_000
MANIFEST = "gpu_bundle_manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def tokenizer_path(checkpoint: Path) -> Path:
    from qwenmoe.train.trainer import load_checkpoint

    meta = load_checkpoint(checkpoint)["tokenizer_meta"]
    return Path(meta["tokenizer_path"])


def pack(root: Path, out: Path, checkpoint: Path, corpus: Path, corpus_bytes: int, tokenizer: Path) -> dict:
    """Copy into `out` under the same relative paths; return the manifest (also written there)."""
    for p in (checkpoint, corpus, tokenizer):
        if p.is_absolute():
            raise SystemExit(f"{p} must be a path relative to the repository: the copy has to land at the same place")
        if not (root / p).is_file():
            raise SystemExit(f"missing {root / p}")
    files = {}
    for rel in (checkpoint, tokenizer, corpus):
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if rel == corpus:
            with (root / rel).open("rb") as f:
                dest.write_bytes(f.read(corpus_bytes))
        else:
            shutil.copyfile((root / rel).resolve(), dest)              # copyfile follows a symlink and writes a real file
        files[str(rel)] = {"bytes": dest.stat().st_size, "sha256": sha256(dest)}
    manifest = {"files": files, "corpus_cut_to_bytes": corpus_bytes}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify(root: Path) -> list[str]:
    """Problems with the copied files under `root`, against the manifest there."""
    path = root / MANIFEST
    if not path.is_file():
        return [f"no {MANIFEST} in {root}"]
    problems = []
    for rel, want in json.loads(path.read_text())["files"].items():
        p = root / rel
        if not p.is_file():
            problems.append(f"{rel}: missing")
        elif p.stat().st_size != want["bytes"] or sha256(p) != want["sha256"]:
            problems.append(f"{rel}: differs from what was packed")
    return problems


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "gpu_bundle")
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    p.add_argument("--corpus-bytes", type=int, default=CORPUS_BYTES)
    p.add_argument("--verify", action="store_true", help="check the files in this repository against the manifest copied with them")
    args = p.parse_args(argv)
    if args.verify:
        problems = verify(ROOT)
        print("\n".join(problems) if problems else "all copied files match the manifest")
        return 1 if problems else 0
    manifest = pack(ROOT, args.out, args.checkpoint, CORPUS, args.corpus_bytes, tokenizer_path(ROOT / args.checkpoint))
    total = sum(f["bytes"] for f in manifest["files"].values())
    for rel, f in manifest["files"].items():
        print(f"{f['bytes'] / 1e6:10.1f} MB  {rel}")
    print(f"{total / 1e9:10.2f} GB in {args.out}\n\nthen:  rsync -aP {args.out}/ <user>@<host>:<repository folder>/\nthere: uv run python scripts/gpu/pack.py --verify")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
