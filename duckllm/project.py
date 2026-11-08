#!/usr/bin/env python3
"""DuckLLM step 1: project decode speed with and without expert prefetch, from llama-duckllm-dump files.

Per-layer timeline per token, one serial IO channel (NVMe->RAM on the laptop, PCIe upload on the server), one global
LRU cache of `cap` experts. Layer l: attention takes a seconds, its routing is then known; demand misses queue on the
IO channel; the MoE (m seconds) starts when all its experts have arrived. With prefetch, as soon as layer l's routing
input exists (after its attention), the predicted experts of layer l+1 that are not cached are queued on the IO
channel (and inserted in the cache, so wrong guesses evict useful experts: pollution is modeled).
Baseline time is fully serial (compute + IO), like llama.cpp today: the cache copy callback blocks the compute stream.

usage: project.py router.npz dump.bin [...] [--setup laptop|server] [--cap-gib X] [--io-gbs B] [--compute-s C]
"""
import argparse
from collections import OrderedDict

import numpy as np

from pregate import read_dump, rms, topk

U = 8
EXPERT_BYTES = {True: 11.671875 * 2**20, False: 10.125 * 2**20}


def simulate(actual, preds, k, cap, expert_bytes, io_bps, a_s, m_s, warm=8, lead=1, overlap=True, staging=0):
    """actual [T, L, 8]; preds [T, L, kmax] predicted experts for layer l (made from layer l-lead's state) or None.
    staging > 0: prefetched experts go to a separate FIFO of that many slots (taken from cap) and enter the LRU only
    when used, so wrong guesses do not evict cached experts. 0: they are inserted in the LRU as most recent.
    Returns (s/token, hit rate of demand lookups, IO bytes/token, waste bytes/token) over tokens >= warm."""
    T, L, _ = actual.shape
    cache = OrderedDict()   # (l, e) -> ready time
    stage = OrderedDict()
    main_cap = cap - staging
    t = 0.0
    io_free = 0.0
    t_start = None
    hits = looks = 0
    io_bytes = waste = 0.0

    def insert(d, c, key, ready):
        d[key] = ready
        d.move_to_end(key)
        while len(d) > c:
            d.popitem(last=False)

    for tok in range(T):
        if tok == warm:
            t_start, hits, looks, io_bytes, waste = t, 0, 0, 0.0, 0.0
        pending = {}
        for l in range(L):
            t_route = t + a_s
            # prefetch for layer l + lead, issued when layer l's routing input exists
            if preds is not None and l + lead < L:
                for e in preds[tok, l + lead, :k].tolist():
                    key = (l + lead, e)
                    if key in cache or key in stage:
                        continue
                    start = max(io_free, t_route)
                    io_free = start + expert_bytes(l + lead) / io_bps
                    io_bytes += expert_bytes(l + lead)
                    if staging:
                        insert(stage, staging, key, io_free)
                    else:
                        insert(cache, main_cap, key, io_free)
                    pending[key] = True
            # demand
            ready = t_route
            for e in actual[tok, l].tolist():
                key = (l, e)
                looks += 1
                if key in cache or key in stage:
                    r = cache[key] if key in cache else stage.pop(key)
                    insert(cache, main_cap, key, r)
                    if r <= t_route:
                        hits += 1
                    ready = max(ready, r)
                    pending.pop(key, None)
                else:
                    start = max(io_free, t_route)
                    io_free = start + expert_bytes(l) / io_bps
                    io_bytes += expert_bytes(l)
                    insert(cache, main_cap, key, io_free)
                    ready = max(ready, io_free)
            t = ready + m_s
        for key in pending:
            waste += expert_bytes(key[0])
    n = max(T - warm, 1)
    return (t - t_start) / n, hits / max(looks, 1), io_bytes / n, waste / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("router")
    ap.add_argument("dumps", nargs="+")
    ap.add_argument("--setup", default="laptop")
    ap.add_argument("--cap-gib", type=float, default=None)
    ap.add_argument("--io-gbs", type=float, default=None)
    ap.add_argument("--compute-s", type=float, default=None, help="compute per token with all experts resident")
    ap.add_argument("--attn-frac", type=float, default=None, help="share of per-layer compute before the routing")
    ap.add_argument("--ks", default="8,12,16")
    args = ap.parse_args()
    # defaults: laptop = simulate_cache.py's 32 GB RAM / 8 GB VRAM, 24 GiB expert cache, Gen4 NVMe ~7 GB/s,
    # 0.30 s/token compute; server = GPU expert cache over PCIe, see NOTES for the fitted numbers
    d = {"laptop": dict(cap=24.0, io=7.0, comp=0.30, af=0.1),
         "server": dict(cap=16.0, io=20.0, comp=0.10, af=0.5)}[args.setup]
    cap_gib = args.cap_gib or d["cap"]
    io = (args.io_gbs or d["io"]) * 1e9
    comp = args.compute_s or d["comp"]
    af = args.attn_frac if args.attn_frac is not None else d["af"]

    rz = np.load(args.router)
    W, FN = rz["W"].astype(np.float64), rz["ffn_norm"].astype(np.float64)
    q6 = None
    for path in args.dumps:
        ffn_inp, l_out, logits, prompt = read_dump(path)
        T, L, _ = logits.shape
        actual = topk(logits, U)
        # which layers have the bigger (Q6_K down) experts is not in the dump: use the average size
        eb = lambda l: 10.9 * 2**20
        cap = int(cap_gib * 2**30 / eb(0))
        a_s, m_s = comp / L * af, comp / L * (1 - af)
        kmax = max(int(x) for x in args.ks.split(","))
        oracle = np.zeros((T, L, kmax), np.int64)
        oracle[..., :U] = actual
        oracle[..., U:] = actual[..., :1]
        print(f"\n## {path.split('/')[-1]} [{args.setup}] cache {cap_gib:g} GiB ({cap} experts, {100*cap/(L*128):.0f}%), "
              f"IO {io/1e9:g} GB/s, compute {comp:g} s/token (attention share {af:g})")
        print("| policy | k | tok/s | demand hit % | IO GiB/tok | wasted GiB/tok |")
        print("|---|---|---|---|---|---|")
        rows = [("reactive LRU (today: misses fetched when routed)", None, 8, 1, 0)]
        preds = {}
        for lead in (1, 2):
            p = np.zeros((T, L, kmax), np.int64)
            lg = np.einsum("tld,led->tle", rms(ffn_inp[:, :L - lead], FN[None, lead:]), W[lead:])
            p[:, lead:] = topk(lg, kmax)
            preds[lead] = p
        for k in map(int, args.ks.split(",")):
            for lead in (1, 2):
                for st in (0, 4 * k):
                    rows.append((f"pre-gate L+{lead}, {'staging ' + str(st) if st else 'into LRU'}", preds[lead], k, lead, st))
        rows.append(("oracle L+1 prefetch", oracle, 8, 1, 0))
        rows.append(("oracle L+2 prefetch", oracle, 8, 2, 0))
        for name, p, k, lead, st in rows:
            s_, h, b, w = simulate(actual, p, k, cap, eb, io, a_s, m_s, lead=lead, staging=st)
            print(f"| {name} | {k if p is not None else '-'} | {1/s_:.2f} | {100*h:.1f} | {b/2**30:.2f} | {w/2**30:.2f} |")
        # lower bound: all IO hidden behind compute and vice versa
        s, h, b, w = simulate(actual, None, 8, cap, eb, io, a_s, m_s)
        print(f"bound: IO-only {b/io:.3f} s/tok, compute-only {comp:.3f} s/tok -> max {1/max(b/io, comp):.2f} tok/s")


if __name__ == "__main__":
    main()
