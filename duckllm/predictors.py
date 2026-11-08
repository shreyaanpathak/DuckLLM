#!/usr/bin/env python3
"""DuckLLM step 1: accuracy of history-based expert predictors on MCT1 routing traces (LLAMA_MOE_CACHE_TRACE),
and how much of a reactive cache's misses they would have covered.

For each decode token t and MoE layer L, a predictor outputs a set P of k experts from information available
before token t starts; A is the actual top-8. precision = |P&A|/|P|, recall = |P&A|/|A|.
"miss coverage" = share of the misses of an LRU cache of the given size (in experts per layer, i.e. a
per-layer slice of the cache) that are in P: only those are useful prefetches, since everything else is already
cached. Prefetches of predicted experts that are not used cost bandwidth ("waste", experts/token).
"""
import argparse
import struct
from collections import Counter, OrderedDict, deque

import numpy as np


def read_mct1(path):
    data = open(path, "rb").read()
    assert data[:4] == b"MCT1"
    off = 4

    def take(fmt):
        nonlocal off
        v = struct.unpack_from("<" + fmt, data, off)
        off += struct.calcsize("<" + fmt)
        return v

    n_layer, n_used, n_group = take("III")
    layer_bytes, n_expert = {}, 0
    for _ in range(n_group):
        _dev, n_expert, nl = take("III")
        layers = take(f"{nl}I")
        take("dd")
        take("QQQ")
        (nt,) = take("I")
        per = sum(take(f"{nt}Q"))
        for il in layers:
            layer_bytes[il] = per
    recs = []
    while off + 12 <= len(data):
        il, nu, n_ids = take("iii")
        if off + 4 * n_ids > len(data):
            break  # truncated trace
        ids = take(f"{n_ids}i")
        recs.append((il, n_ids // max(nu, 1), ids))
    return n_used, n_expert, layer_bytes, recs


def decode_matrix(recs, layers):
    """[n_tok, n_layer, 8] of the decode tokens (records with one token), complete tokens only"""
    per_layer = {il: [] for il in layers}
    for il, nt, ids in recs:
        if nt == 1:
            per_layer[il].append(ids)
    n = min(len(v) for v in per_layer.values())
    return np.array([[per_layer[il][t] for il in layers] for t in range(n)], dtype=np.int32)


def rankings(seq, n_expert, kind, param=None, kmax=32):
    """[T, L, kmax] predicted experts, best first, from tokens < t only (row t < 1 is arbitrary)"""
    T, L, U = seq.shape
    out = np.zeros((T, L, kmax), dtype=np.int32)
    score = np.zeros((L, n_expert))
    last = np.full((L, n_expert), -1.0)
    rows = np.arange(L)[:, None]
    if kind == "global":
        g = np.zeros((L, n_expert))
        for t in range(T):
            np.add.at(g, (np.repeat(np.arange(L), U), seq[t].ravel()), 1)
    for t in range(T):
        if t > 0:
            prev = seq[t - 1]
            if kind == "window":
                np.add.at(score, (np.repeat(np.arange(L), U), prev.ravel()), 1)
                if t - 1 - param >= 0:
                    np.add.at(score, (np.repeat(np.arange(L), U), seq[t - 1 - param].ravel()), -1)
            elif kind == "ewma":
                score *= 0.5 ** (1.0 / param)
                np.add.at(score, (np.repeat(np.arange(L), U), prev.ravel()), 1)
            last[rows, prev] = t - 1
        s = g if kind == "global" else score
        key = s + 1e-6 * (last + 1)  # ties: most recent first
        out[t] = np.argsort(-key, axis=1)[:, :kmax]
    if kind == "temporal":
        out[1:, :, :U] = seq[:-1]
    return out


def evaluate(seq, n_expert, rank, ks, cache_slots, warm=16):
    T, L, U = seq.shape
    res = {k: dict(tp=0, pn=0, an=0, cov=0, waste=0) for k in ks}
    miss_n = act_n = 0
    caches = [OrderedDict() for _ in range(L)]
    for t in range(T):
        for l in range(L):
            actual = set(seq[t, l].tolist())
            c = caches[l]
            if t >= warm:
                misses = [e for e in actual if e not in c]
                miss_n += len(misses)
                act_n += len(actual)
                for k in ks:
                    ps = set(rank[t, l, :k].tolist())
                    r = res[k]
                    r["tp"] += len(ps & actual)
                    r["pn"] += len(ps)
                    r["cov"] += sum(1 for e in misses if e in ps)
                    r["waste"] += sum(1 for e in ps if e not in c and e not in actual)
            for e in actual:
                if e in c:
                    c.move_to_end(e)
                else:
                    c[e] = 1
                    if len(c) > cache_slots:
                        c.popitem(last=False)
    n_tok = max(T - warm, 1)
    return miss_n / act_n, {k: dict(precision=r["tp"] / r["pn"], recall=r["tp"] / act_n, miss_cov=r["cov"] / max(miss_n, 1),
                                    waste=r["waste"] / n_tok) for k, r in res.items()}


PREDICTORS = [("temporal (prev token)", "temporal", None), ("window 8", "window", 8), ("window 32", "window", 32),
              ("window 128", "window", 128), ("ewma hl=16", "ewma", 16), ("oracle in-sample freq", "global", None)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--k", default="8,16,32")
    ap.add_argument("--cache-frac", default="0.1,0.25,0.5", help="LRU cache size as fraction of experts per layer")
    args = ap.parse_args()
    for path in args.traces:
        n_used, n_expert, lb, recs = read_mct1(path)
        layers = sorted(lb)
        seq = decode_matrix(recs, layers)
        print(f"\n## {path.split('/')[-1]}: {seq.shape[0]} decode tokens, {len(layers)} layers, top-{n_used}/{n_expert}")
        ks = [int(x) for x in args.k.split(",")]
        fracs = [float(x) for x in args.cache_frac.split(",")]
        print("| predictor | k | precision | recall |" + "".join(f" LRU {f:g}: miss-cov% / waste exp/tok |" for f in fracs))
        print("|---|---|---|---|" + "---|" * len(fracs))
        miss = {}
        table = {}
        for name, kind, param in PREDICTORS:
            rank = rankings(seq, n_expert, kind, param, max(ks))
            for f in fracs:
                miss[f], table[(name, f)] = evaluate(seq, n_expert, rank, ks, int(f * n_expert))
            for k in ks:
                if kind == "temporal" and k != n_used:
                    continue
                r0 = table[(name, fracs[0])][k]
                print(f"| {name} | {k} | {r0['precision']:.3f} | {r0['recall']:.3f} |" +
                      "".join(f" {100*table[(name, f)][k]['miss_cov']:.1f} / {table[(name, f)][k]['waste']:.0f} |" for f in fracs))
        print("LRU miss rate per layer-slice: " + ", ".join(f"{f:g} of experts -> {100*miss[f]:.1f}%" for f in fracs))

if __name__ == "__main__":
    main()
