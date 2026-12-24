"""Reproduces every number in `054-paged-kv-cache.md`.

Run it from the repo root:
    uv run python docs/math/inference-engineering/verify_054_paged_kv_cache.py

  HAND      internal fragmentation (at most b-1 token slots per sequence, (b-1)/2 on average), the reservation
            ratios of the three contiguous/paged schemes, block-table indexing and the gather layout, each worked
            on a small example and then asserted against the real `BlockPool` / `BlockTable` / `PagedBatch`.
  COMPUTED  the memory table (seeded lengths, real block tables: deterministic, so recomputed, not embedded);
            gathered K/V against the contiguous cache with `torch.equal`.
  MEASURED  one session on 2026-11-25 (MPS, torch 2.13.0, fp32): `scripts/bench_paged.py`. Embedded as labelled
            inputs; every ratio and prediction is recomputed here.

Part B is Qwen3-1.7B (dense, so the cache is the plain GQA one; MLA is exercised on a tiny model in the tests).
"""
from __future__ import annotations

import dataclasses
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from configs.presets import SCALE_300M  # noqa: E402
from qwenmoe.infer import budget  # noqa: E402
from qwenmoe.infer.hf_import import config_from_hf  # noqa: E402
from qwenmoe.infer.paged_cache import BlockPool, BlockTable, PagedBatch, PagedLatentKVCache, PagedLayerKVCache  # noqa: E402
from qwenmoe.model.kv_cache import LatentKVCache, LayerKVCache  # noqa: E402
from scripts.bench_paged import memory_table, snapshot_lengths  # noqa: E402


def hr(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


HF = {"model_type": "qwen3", "vocab_size": 151936, "hidden_size": 2048, "num_hidden_layers": 28,
      "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 6144,
      "rope_theta": 1000000, "rms_norm_eps": 1e-06, "tie_word_embeddings": True, "hidden_act": "silu",
      "attention_bias": False, "use_sliding_window": False, "rope_scaling": None}
REAL = config_from_hf(HF)                                   # max_seq_len 4096: the importer's cap, not Qwen3's own 40,960
OURS = dataclasses.replace(SCALE_300M, vocab_size=4097)

# ---------------------------------------------------------------------------------------
hr("Part 1 -- internal fragmentation: at most b-1 slots per sequence  (HAND, then the real pool)")
b = 4
lengths = [5, 8, 9]
print(f"  block size b = {b}; three sequences of {lengths} tokens")
blocks = [-(-n // b) for n in lengths]
slots = [k * b for k in blocks]
waste = [s - n for s, n in zip(slots, lengths)]
print(f"  blocks = ceil(n/b)  = {blocks} -> {sum(blocks)} blocks = {sum(slots)} slots; waste = slots - n = {waste} = {sum(waste)} slots")
print(f"  fragmentation = {sum(waste)}/{sum(slots)} = {sum(waste) / sum(slots):.4f}")
pool = BlockPool(sum(blocks), b)
for n in lengths:
    BlockTable(pool).extend(n)
assert blocks == [2, 2, 3] and waste == [3, 0, 3] and (pool.n_used, pool.n_free) == (7, 0)
assert abs(pool.fragmentation - 6 / 28) < 1e-12
print(f"  real pool: used {pool.n_used}, live tokens {pool.live_tokens}, fragmentation {pool.fragmentation:.4f}")

print("\n  worst case and average, by enumerating every length n = 1..b*K with the real BlockTable (K = 8):")
print(f"  {'b':>4} {'max waste':>10} {'= b-1':>6} {'mean waste':>11} {'= (b-1)/2':>10}")
for bb in (1, 4, 16, 64):
    ws = []
    for n in range(1, bb * 8 + 1):
        p = BlockPool(-(-n // bb) + 1, bb)
        t = BlockTable(p)
        t.extend(n)
        ws.append(p.n_used * bb - n)
    print(f"  {bb:>4} {max(ws):>10} {bb - 1:>6} {statistics.mean(ws):11.3f} {(bb - 1) / 2:10.3f}")
    assert max(ws) == bb - 1 and abs(statistics.mean(ws) - (bb - 1) / 2) < 1e-12
print("  The waste cycles b-1, b-2, ..., 0 as n grows, so it is exactly (b-1)/2 on average when the length is equally likely")
print("  to end anywhere in a block. A length that is a multiple of b wastes nothing.")

# ---------------------------------------------------------------------------------------
hr("Part 2 -- what each scheme reserves against what is live  (COMPUTED: seeded lengths, real tables)")
SEQ, PROMPT, OUT, SEED = 64, (32, 128), (16, 128), 0
L = snapshot_lengths(SEQ, PROMPT, OUT, SEED)
mean_len = sum(L) / len(L)
print(f"  {SEQ} sequences, each part-way through its life (prompt uniform {PROMPT}, then a uniform share of an output uniform {OUT}), seed {SEED}")
print(f"  lengths {min(L)}..{max(L)}, mean {mean_len:.4f}, total {sum(L)} tokens")
assert (len(L), min(L), max(L)) == (SEQ, 42, 214) and sum(L) == mean_len * SEQ
BS = [1, 4, 8, 16, 32, 64, 128]
tables = {}
for name, cfg in (("ours (max_seq_len 256)", OURS), ("Qwen3-1.7B (max_seq_len 4096, importer cap)", REAL)):
    tables[name] = memory_table(cfg, L, BS, 4)
for name, t in tables.items():
    print(f"\n  {name}: {t['kv_bytes_per_token']:,} B/token, live {t['live_bytes'] / 1e6:.1f} MB")
    for k, v in t["schemes"].items():
        print(f"    {k:<24} reserved {v['reserved_bytes'] / 1e6:10.1f} MB   reserved/live {v['reserved_over_live']:7.3f}")
assert OURS.max_seq_len == 256 and REAL.max_seq_len == 4096
assert budget.kv_bytes_per_token(OURS, 4) == 20480 and budget.kv_bytes_per_token(REAL, 4) == 229376

print("\n  The two contiguous schemes are identities, not measurements:")
print("    reserve max_seq_len per sequence : ratio = max_seq_len / mean length")
print("    one tensor padded to the longest : ratio = max length / mean length")
for name, cfg in (("ours", OURS), ("Qwen3", REAL)):
    t = tables[[k for k in tables if k.startswith(name)][0]]["schemes"]
    r_max, r_grow = cfg.max_seq_len / mean_len, max(L) / mean_len
    print(f"    {name:<6} {cfg.max_seq_len} / {mean_len:.4f} = {r_max:.4f}   {max(L)} / {mean_len:.4f} = {r_grow:.4f}")
    assert abs(t["contiguous_max_length"]["reserved_over_live"] - r_max) < 1e-9
    assert abs(t["contiguous_growing"]["reserved_over_live"] - r_grow) < 1e-9
print("  Both ratios depend only on the lengths, so growing-contiguous is 1.816 for either model; max-length reservation is")
print("  34.8x for Qwen3 only because the importer capped its context at 4096 (Qwen3's own limit, 40,960, would make it 10x larger: see Part 7).")

print("\n  Paged, against the approximation  ratio ~ 1 + (b-1) / (2 * mean length)  (from Part 1's average waste):")
print(f"  {'b':>4} {'exact':>8} {'approx':>8} {'gap':>8}")
ours_t = tables["ours (max_seq_len 256)"]["schemes"]
for bb in BS:
    exact = ours_t[f"paged_{bb}"]["reserved_over_live"]
    approx = 1 + (bb - 1) / (2 * mean_len)
    print(f"  {bb:>4} {exact:8.4f} {approx:8.4f} {approx - exact:+8.4f}")
    if bb <= 32:
        assert abs(approx - exact) / exact < 0.02
assert abs(ours_t["paged_1"]["reserved_over_live"] - 1.0) < 1e-12              # block size 1 wastes nothing
print("  The approximation holds to 2% while b is small against the lengths; at b = 128 (longer than most sequences) it does not,")
print("  because a sequence of 57 tokens cannot waste 63 slots on average when a block is 128 wide: it wastes 71. The residue is not uniform.")
assert min(L) < 64 and ours_t["paged_128"]["reserved_over_live"] > 1 + (128 - 1) / (2 * mean_len) - 0.1

# ---------------------------------------------------------------------------------------
hr("Part 3 -- block-table indexing  (HAND)")
bs, blocks_of_seq, p = 4, [7, 2, 5], 10
idx, off = divmod(p, bs)
slot = blocks_of_seq[idx] * bs + off
print(f"  block size {bs}, block table {blocks_of_seq}, position p = {p}:  p // b = {idx} -> block id {blocks_of_seq[idx]};  p % b = {off};")
print(f"  flat slot = {blocks_of_seq[idx]} * {bs} + {off} = {slot}")
pool = BlockPool(8, bs)
t = BlockTable(pool)
t.blocks, t.length = list(blocks_of_seq), 11
assert (idx, off, slot) == (2, 2, 22) and t.slot(p) == slot
print(f"  real BlockTable.slot({p}) = {t.slot(p)}")

# ---------------------------------------------------------------------------------------
hr("Part 4 -- the gather layout of a ragged batch  (HAND, then the real step)")
bs, counts, W = 4, [2, 6, 4], 6
print(f"  b = {bs}; a width-{W} left-padded prefill whose rows hold {counts} real tokens; the pool hands out blocks 0, 1, 2, ... in order")
print("  row 0: 2 tokens -> block 0                          slots 0, 1")
print("  row 1: 6 tokens -> blocks 1, 2                      slots 4,5,6,7, 8,9")
print("  row 2: 4 tokens -> block 3                          slots 12,13,14,15")
Z = 4 * bs                                                    # the extra always-zero slot after the 4 x 4 real ones
want = [[Z, Z, Z, Z, 0, 1], [4, 5, 6, 7, 8, 9], [Z, Z, 12, 13, 14, 15]]
print(f"  gather index (row-major, width {W}; padding -> the zero slot {Z}):")
for r in want:
    print("   ", r)
pool = BlockPool(4, bs)
batch = PagedBatch(pool, 3, 1, torch.device("cpu"))
batch.begin_step(W, counts)
step = batch._step
got = step.gather_idx.view(3, W).tolist()
assert got == want, got
assert step.write_dst.tolist() == [0, 1, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15] and step.width == W
# the new tokens are the LAST counts[b] columns of each row's new block: flattened source index = b*W + W - count + j
# row 0 keeps its last 2 columns (4, 5); row 1 all 6 (6..11); row 2 its last 4 columns (2..5 -> 14..17)
assert step.write_src.tolist() == [4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17]
print(f"  real PagedBatch.begin_step: gather index equal; write slots {step.write_dst.tolist()}")
print(f"  real source columns {step.write_src.tolist()}  (row b, new column c is element b*{W}+c; row 0 keeps columns 4,5; row 2 columns 2..5)")
assert (pool.n_used, sum(-(-c // bs) for c in counts)) == (4, 4)
print(f"  blocks used: {pool.n_used} = sum of ceil(count/b); a contiguous cache would hold 3 x {W} = {3 * W} token slots, this holds {pool.n_used * bs} (4 blocks x {bs}) with {sum(counts)} live")

# ---------------------------------------------------------------------------------------
hr("Part 5 -- gathered K/V equal the contiguous cache's  (COMPUTED, torch.equal)")
g = torch.Generator().manual_seed(0)
B_, H, d, bs = 3, 2, 4, 3
pool = BlockPool(64, bs)
paged = PagedLayerKVCache(PagedBatch(pool, B_, 1, torch.device("cpu")), H, d, torch.float32)
flat = LayerKVCache()
widths = []
for new_len in [5, 1, 1, 3, 1, 1, 1, 4]:
    k, v = torch.randn(B_, H, new_len, d, generator=g), torch.randn(B_, H, new_len, d, generator=g)
    pk, pv = paged.append(k, v)
    fk, fv = flat.append(k, v)
    assert torch.equal(pk, fk) and torch.equal(pv, fv)
    widths.append(pk.shape[-2])
print(f"  GQA, b = {bs}, appends of 5,1,1,3,1,1,1,4 tokens; width after each: {widths}; every K and V torch.equal to LayerKVCache's")
assert widths == [5, 6, 7, 10, 11, 12, 13, 17] and 17 > 5 * bs
Lt, R = 6, 4
pool = BlockPool(64, bs)
pl = PagedLatentKVCache(PagedBatch(pool, 2, 1, torch.device("cpu")), Lt, R, torch.float32)
fl = LatentKVCache()
for new_len in [4, 1, 1, 2, 1]:
    c, r = torch.randn(2, new_len, Lt, generator=g), torch.randn(2, 1, new_len, R, generator=g)
    (pc, pr), (fc, fr) = pl.append(c, r), fl.append(c, r)
    assert torch.equal(pc, fc) and torch.equal(pr, fr)
print("  MLA, appends of 4,1,1,2,1: latent and shared RoPE key torch.equal to LatentKVCache's")

# ---------------------------------------------------------------------------------------
hr("Part 6 -- MEASURED: what the gather costs  (scripts/bench_paged.py, 2026-11-25)")
# decode step of generate_batch, contiguous vs paged (block size 16), 64-token prompts, 32 new tokens, seconds; all repetitions
STEP = {("ours", 1): ([0.02674, 0.02686, 0.02688, 0.02741, 0.02653], [0.02845, 0.02821, 0.02841, 0.02812, 0.02902]),
        ("ours", 8): ([0.04686, 0.04672, 0.04753, 0.04687, 0.04682], [0.04717, 0.04932, 0.0478, 0.04658, 0.04848]),
        ("qwen3", 1): ([0.03978, 0.0397, 0.03953], [0.04302, 0.04365, 0.04155]),
        ("qwen3", 8): ([0.05909, 0.05913, 0.0592], [0.06271, 0.06295, 0.06275])}
# one layer, batch 8, one token appended to a cache holding T tokens: microseconds (cat, begin_step per STEP, paged total per layer incl. begin)
MICRO = {"ours": {64: (38.8, 165.0, 318.0), 128: (48.9, 174.9, 290.8), 256: (70.2, 161.0, 333.0), 512: (134.4, 162.5, 356.9), 1024: (215.7, 183.2, 471.4)},
         "qwen3": {64: (74.4, 184.9, 373.4), 128: (123.6, 180.8, 390.2), 256: (209.7, 188.5, 520.2), 512: (389.2, 205.1, 717.3), 1024: (749.3, 210.0, 1106.6)}}
LAYERS = {"ours": 10, "qwen3": 28}
KVH_D = {"ours": (4, 64), "qwen3": (8, 128)}
assert (OURS.n_layers, OURS.n_kv_heads, OURS.d_model // OURS.n_heads) == (LAYERS["ours"], *KVH_D["ours"])
assert (REAL.n_layers, REAL.n_kv_heads, REAL.d_model // REAL.n_heads) == (LAYERS["qwen3"], *KVH_D["qwen3"])

print("  (a) the whole decode step")
print(f"  {'model':<6} {'B':>2} {'contiguous ms':>14} {'paged ms':>9} {'delta ms':>9} {'delta %':>8}  paged slower in every repetition?")
delta = {}
for (m, B), (c, p) in STEP.items():
    mc, mp = statistics.median(c), statistics.median(p)
    delta[(m, B)] = mp - mc
    every = min(p) > max(c)
    print(f"  {m:<6} {B:>2} {mc * 1e3:14.2f} {mp * 1e3:9.2f} {(mp - mc) * 1e3:9.2f} {(mp / mc - 1) * 100:8.1f}  {'yes' if every else 'NO: ranges overlap'}")
assert min(STEP[("ours", 8)][1]) < max(STEP[("ours", 8)][0])                     # ours B=8: the +2% is inside the noise
assert all(min(STEP[k][1]) > max(STEP[k][0]) for k in [("ours", 1), ("qwen3", 1), ("qwen3", 8)])

print("\n  (b) one layer: write one token and return the T+1 prefix (batch 8)")
print(f"  {'model':<6} {'T':>5} {'cat us':>8} {'begin us':>9} {'append us':>10} {'append - cat':>13} {'x cat':>6} {'GB/s cat':>9} {'GB/s paged':>11}")
extra = {}
for m, rows in MICRO.items():
    kvh, hd = KVH_D[m]
    for T, (cat, begin, paged_total) in rows.items():
        append = paged_total - begin
        out_bytes = 2 * 8 * kvh * (T + 1) * hd * 4
        extra[(m, T)] = (cat, begin, append)
        print(f"  {m:<6} {T:>5} {cat:8.1f} {begin:9.1f} {append:10.1f} {append - cat:13.1f} {append / cat:6.2f} "
              f"{2 * out_bytes / (cat * 1e-6) / 1e9:9.1f} {2 * out_bytes / (append * 1e-6) / 1e9:11.1f}")
print("  'GB/s' counts one read plus one write of the returned bytes. The contiguous `cat` at Qwen3's T=1024 moves bytes at about the")
print("  copy probe's 220 GB/s; the paged append is within 1.2x of it there, and its excess over `cat` is ~60-150 us per layer at every T.")
q = {T: extra[("qwen3", T)][2] - extra[("qwen3", T)][0] for T in MICRO["qwen3"]}
assert max(q.values()) < 2 * min(q.values()) and MICRO["qwen3"][1024][0] > 5 * MICRO["qwen3"][64][0]     # excess barely moves while cat grows 10x
print(f"  Qwen3's excess per layer by T: {', '.join(f'{T}: {v:.0f}' for T, v in q.items())} us while `cat` itself grows {MICRO['qwen3'][1024][0] / MICRO['qwen3'][64][0]:.1f}x:")
print("  the cost of paging here is a roughly fixed number of extra kernels per layer, not bytes.")

print("\n  (c) does the micro predict the step?  predicted extra = begin (once per step) + layers x (append - cat), at the step's T = 65..95")
print(f"  {'model':<6} {'at T=64 ms':>11} {'at T=128 ms':>12} {'mean ms':>8} {'measured B=8':>13} {'measured B=1':>13}")
for m in ("ours", "qwen3"):
    pred = [(extra[(m, T)][1] + LAYERS[m] * (extra[(m, T)][2] - extra[(m, T)][0])) * 1e-3 for T in (64, 128)]
    mean = statistics.mean(pred)
    print(f"  {m:<6} {pred[0]:11.3f} {pred[1]:12.3f} {mean:8.3f} {delta[(m, 8)] * 1e3:13.3f} {delta[(m, 1)] * 1e3:13.3f}")
    assert abs(mean - delta[(m, 8)] * 1e3) / (delta[(m, 8)] * 1e3) < 0.25
print("  The prediction lands within 25% of the measured B=8 step difference for both models. It is a micro-benchmark taken at batch 8:")
print("  the measured B=1 difference is larger for ours (host-bound launches do not shrink with the batch), so read the agreement as an order of magnitude.")

print("\n  (d) the two changes made after the first version, ours, batch 8, microseconds at T = 64, 128, 256, 512, 1024 (same session, back to back)")
HIST = {"v1 (index tensors on the device, masked_fill)": {"begin": [839.2, 759.7, 784.3, 793.4, 800.1], "append": [174.2, 263.7, 309.5, 404.5, 689.9], "cat1024": 210.7},
        "v2 (index tensors on the CPU)":                 {"begin": [319.1, 265.6, 245.3, 259.8, 272.8], "append": [169.6, 173.5, 248.9, 354.7, 668.6], "cat1024": 207.4},
        "v3 (+ a zero slot instead of masked_fill)":     {"begin": [177.5, 161.1, 158.4, 168.6, 210.9], "append": [175.7, 123.3, 153.4, 180.7, 285.5], "cat1024": 215.1},
        "final (the table above)":                       {"begin": [165.0, 174.9, 161.0, 162.5, 183.2], "append": [153.0, 115.9, 172.0, 194.4, 288.2], "cat1024": 215.7}}
for name, h in HIST.items():
    print(f"  {name:<48} begin {min(h['begin']):6.1f}-{max(h['begin']):6.1f}   append at T=1024 {h['append'][-1]:6.1f}   (cat at T=1024: {h['cat1024']:.1f})")
v1, v2, v3, fin = HIST.values()
assert min(v1["begin"]) > 700 and max(v2["begin"]) < 330 and max(v3["begin"]) < 215                  # begin_step: ~0.8 ms -> ~0.3 -> ~0.2
assert v2["append"][-1] > 600 and v3["append"][-1] < 300 and fin["append"][-1] < 300                # append at T=1024: ~690 -> ~670 -> ~290
cats = [h["cat1024"] for h in HIST.values()]
assert max(cats) / min(cats) < 1.05                                                                 # the control barely moved: not machine drift
print(f"  `cat` at T=1024 (the control) stays within {(max(cats) / min(cats) - 1) * 100:.1f}% across the four runs, so the improvement is the code, not the machine.")

hr("Part 7 -- reading the numbers together")
pct = {k: delta[k] / statistics.median(STEP[k][0]) * 100 for k in delta}
paged16 = ours_t["paged_16"]["reserved_over_live"]
print(f"  memory : paged b=16 reserves {paged16:.3f}x the live bytes; reserving max_seq_len per sequence reserves "
      f"{ours_t['contiguous_max_length']['reserved_over_live']:.2f}x (ours) / {REAL.max_seq_len / mean_len:.1f}x (Qwen3 at a 4096 cap).")
print(f"           (At Qwen3's own 40,960-token limit that ratio would be {40960 / mean_len:.0f}x: exactly 10x the capped figure, since it is max_seq_len / mean length.)")
print(f"  time   : the gather-based paged cache costs {pct[('ours', 1)]:+.1f}% / {pct[('ours', 8)]:+.1f}% (ours, B=1 / B=8) and "
      f"{pct[('qwen3', 1)]:+.1f}% / {pct[('qwen3', 8)]:+.1f}% (Qwen3) of a decode step,")
print("           the ours B=8 figure not distinguishable from noise (the repetitions' ranges overlap). The benchmark script printed 5.7% for")
print("           ours B=1 from unrounded timings; the rounded inputs embedded here give the figure above. A fused paged-attention kernel")
print("           (not built; task 19 compares with a real engine) would remove the copy; this measures what the simple version costs, not what paging costs.")
assert all(v > 0 for v in pct.values()) and 5.0 < pct[("ours", 1)] < 6.5 and 8.0 < pct[("qwen3", 1)] < 9.0 and 5.5 < pct[("qwen3", 8)] < 6.5
assert abs(40960 / mean_len - 10 * REAL.max_seq_len / mean_len) < 1e-9
print("\nALL CHECKS PASSED")
