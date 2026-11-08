#!/usr/bin/env python3
"""Accuracy of the in-graph next-layer prediction (ffn_moe_pred-L, from llama-duckllm-dump with LLAMA_MOE_PREFETCH)
against the next layer's actual top-8, and against the offline pre-gate computed from ffn_inp (pregate.py)."""
import struct, sys
import numpy as np
from collections import defaultdict
data = open(sys.argv[1], "rb").read()
off = 4
logits, pred = {}, {}
while off + 16 <= len(data):
    tok, il, kind, n = struct.unpack_from("<4i", data, off); off += 16
    if kind == 3:
        pred[(tok, il)] = np.frombuffer(data, dtype=np.int32, count=n, offset=off)
    elif kind == 2 and tok >= 0:
        logits[(tok, il)] = np.frombuffer(data, dtype=np.float32, count=n, offset=off)
    off += 4 * n
hits = defaultdict(int); tot = defaultdict(int)
for (tok, il), p in pred.items():
    lg = logits.get((tok, il + 1))
    if lg is None:
        continue
    act = set(np.argsort(-lg)[:8].tolist())
    for k in (4, 6, 8):
        hits[k] += len(set(p[:k].tolist()) & act); tot[k] += k
print(f"{len(pred)} predictions;", ", ".join(f"precision@{k} {hits[k]/max(tot[k],1):.3f}" for k in (4, 6, 8)))
