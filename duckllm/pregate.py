#!/usr/bin/env python3
"""DuckLLM step 1(c): cross-layer pre-gating accuracy from llama-duckllm-dump files.

Predict the experts of layer L+d for the current token by applying layer L+d's router (ffn_norm + ffn_gate_inp) to a
residual-stream state that exists earlier in the same token:
  - from l_out[L]   (the input of layer L+1, before its attention), d = 1
  - from ffn_inp[L] (after layer L's attention, before its MoE: available while layer L's experts run), d = 1, 2, 3
Also: the prompt hot set (most used experts of the prompt's prefill, per layer) and history predictors, on the same tokens.
usage: pregate.py router.npz dump1.bin [dump2.bin ...]
"""
import struct
import sys
from collections import OrderedDict

import numpy as np

EPS = 1e-6
U = 8


def read_dump(path, n_layer=94, n_embd=4096, n_expert=128):
    data = open(path, "rb").read()
    assert data[:4] == b"DKD1"
    off = 4
    recs = {}
    prompt = [[] for _ in range(n_layer)]
    n_tok = 0
    while off + 16 <= len(data):
        tok, il, kind, n = struct.unpack_from("<4i", data, off)
        off += 16
        if off + 4 * n > len(data):
            break
        arr = np.frombuffer(data, dtype=np.float32, count=n, offset=off)
        off += 4 * n
        if tok < 0:
            prompt[il].append(arr.reshape(-1, n_expert))
        else:
            recs[(tok, il, kind)] = arr
            n_tok = max(n_tok, tok + 1)
    # complete tokens only
    while n_tok > 0 and any((n_tok - 1, il, k) not in recs for il in range(n_layer) for k in range(3)):
        n_tok -= 1
    X = {k: np.stack([np.stack([recs[(t, il, k)] for il in range(n_layer)]) for t in range(n_tok)]) for k in range(3)}
    P = [np.concatenate(p) if p else np.zeros((0, n_expert), np.float32) for p in prompt]
    return X[0], X[1], X[2], P


def rms(x, w):
    return x / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + EPS) * w


def topk(logits, k):
    return np.argsort(-logits, axis=-1)[..., :k]


def evaluate(actual, pred, ks, cache_frac, n_expert=128, warm=8):
    """actual [T, L', 8], pred [T, L', kmax] (layers aligned). LRU slices per layer of cache_frac*n_expert."""
    T, L, _ = actual.shape
    out = {}
    slots = int(cache_frac * n_expert)
    caches = [OrderedDict() for _ in range(L)]
    tot = {k: [0, 0, 0, 0] for k in ks}  # tp, cov, waste, (unused)
    act_n = miss_n = 0
    for t in range(T):
        for l in range(L):
            a = set(actual[t, l].tolist())
            c = caches[l]
            if t >= warm:
                misses = [e for e in a if e not in c]
                miss_n += len(misses)
                act_n += len(a)
                for k in ks:
                    ps = set(pred[t, l, :k].tolist())
                    tot[k][0] += len(ps & a)
                    tot[k][1] += sum(1 for e in misses if e in ps)
                    tot[k][2] += sum(1 for e in ps if e not in c and e not in a)
            for e in a:
                if e in c:
                    c.move_to_end(e)
                else:
                    c[e] = 1
                    if len(c) > slots:
                        c.popitem(last=False)
    n_tok = max(T - warm, 1)
    for k in ks:
        tp, cov, waste, _ = tot[k]
        out[k] = dict(precision=tp / (act_n / U * k), recall=tp / act_n, miss_cov=cov / max(miss_n, 1),
                      waste_per_layer=waste / n_tok / L, miss_per_layer=miss_n / n_tok / L)
    return out


def main():
    rz = np.load(sys.argv[1])
    W, FN = rz["W"].astype(np.float64), rz["ffn_norm"].astype(np.float64)
    ks = [8, 12, 16, 24]
    fracs = [0.1, 0.25, 0.5]
    for path in sys.argv[2:]:
        ffn_inp, l_out, logits, prompt = read_dump(path)
        T, L, _ = logits.shape
        actual = topk(logits, U)
        print(f"\n## {path.split('/')[-1]}: {T} decode tokens, {L} layers, prompt tokens {prompt[0].shape[0]}")
        # sanity: own router on own ffn_inp reproduces the logits
        own = np.einsum("tld,led->tle", rms(ffn_inp, FN[None]), W)
        same = np.mean([len(set(a) & set(b)) / U for a, b in zip(topk(own, U).reshape(-1, U), actual.reshape(-1, U))])
        print(f"sanity: own router on ffn_inp reproduces top-8 overlap {same:.4f}, max |dlogit| {np.abs(own - logits).max():.3g}")

        rows = []

        def add(name, pred_full, d):
            # pred_full [T, L-d, kmax] predicts layers d..L-1
            r = {f: evaluate(actual[:, d:], pred_full, ks, f) for f in fracs}
            rows.append((name, r))

        for d in (1, 2, 3):
            src = rms(ffn_inp[:, :L - d], FN[None, d:])
            lg = np.einsum("tld,led->tle", src, W[d:])
            add(f"pre-gate ffn_inp[L] -> L+{d}", topk(lg, max(ks)), d)
        src = rms(l_out[:, :L - 1], FN[None, 1:])
        add("pre-gate l_out[L] -> L+1", topk(np.einsum("tld,led->tle", src, W[1:]), max(ks)), 1)

        # history: previous token's experts (k=8), EWMA frequency (hl 16 tokens)
        prev = np.concatenate([actual[:1], actual[:-1]])
        prevpad = np.concatenate([prev, np.repeat(prev[..., :1], max(ks) - U, -1)], -1)
        add("temporal (prev token)", prevpad, 0)
        score = np.zeros((L, 128))
        ew = np.zeros((T, L, max(ks)), np.int64)
        for t in range(T):
            ew[t] = np.argsort(-score, axis=1)[:, :max(ks)]
            score *= 0.5 ** (1 / 16)
            np.add.at(score, (np.repeat(np.arange(L), U), actual[t].ravel()), 1)
        add("ewma freq hl=16", ew, 0)
        # prompt hot set: per layer, experts most selected by the prompt's prefill tokens
        hot = np.zeros((L, max(ks)), np.int64)
        for il in range(L):
            cnt = np.bincount(topk(prompt[il], U).ravel(), minlength=128)
            hot[il] = np.argsort(-cnt)[:max(ks)]
        add("prompt hot set", np.broadcast_to(hot, (T, L, max(ks))), 0)
        # pre-gate + temporal union (k = 8 pregate top-k/2 ... ) skipped: see NOTES

        hdr = "| predictor | k | precision | recall |" + "".join(f" LRU {f:g}: miss-cov% / extra exp/layer |" for f in fracs)
        print(hdr)
        print("|---|---|---|---|" + "---|" * len(fracs))
        for name, r in rows:
            for k in ks:
                x = r[fracs[0]][k]
                print(f"| {name} | {k} | {x['precision']:.3f} | {x['recall']:.3f} |" +
                      "".join(f" {100*r[f][k]['miss_cov']:.1f} / {r[f][k]['waste_per_layer']:.2f} |" for f in fracs))
        print("LRU misses per layer per token: " + ", ".join(f"{f:g}: {rows[0][1][f][8]['miss_per_layer']:.2f}" for f in fracs))


if __name__ == "__main__":
    main()
