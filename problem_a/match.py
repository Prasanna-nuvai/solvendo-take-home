#!/usr/bin/env python3
"""Problem A: match company records between register_a.csv and register_b.csv.

    python3 match.py data/ matches.csv          # train on sample_key, write all matches
    python3 match.py data/ matches.csv --cv 5   # also report cross-validated P/R/F1

Pipeline (stdlib only):
  1. normalise every field (normalize.py)
  2. blocking: cheap keys so true pairs share >=1 key despite typos (features.block_keys)
  3. prefilter: keep a pair if it shares hard evidence (registry ref / address / full date)
     or its compact-name trigram Dice >= PREFILTER
  4. features + logistic regression trained on the labelled sample_key
  5. keep pairs with p >= threshold (picked by cross-validated F1); one A may match
     several B (the registers contain internal duplicates, and so does the key)
"""
import argparse
import csv
import math
import random
import sys
import time
from collections import defaultdict

from features import (FEATURES, build_city_lookup, candidate_pairs, load,
                      pair_features, prepare)

PREFILTER = 0.55


def trigrams(s):
    s = "##" + s + "#"
    return {s[i:i + 3] for i in range(len(s) - 2)}


def prefilter(pairs, A, B):
    for r in list(A.values()) + list(B.values()):
        r["tg"] = trigrams(r["core_compact"]) if r["core_compact"] else set()
    keep = []
    for a, b in pairs:
        x, y = A[a], B[b]
        if ((x["ref"] and x["ref"] == y["ref"]) or (x["addr"] and x["addr"] == y["addr"])
                or (x["date"][1] & y["date"][1])):
            keep.append((a, b))
            continue
        if x["tg"] and y["tg"]:
            if 2 * len(x["tg"] & y["tg"]) / (len(x["tg"]) + len(y["tg"])) >= PREFILTER:
                keep.append((a, b))
        elif x["city"] and x["city"] == y["city"]:
            keep.append((a, b))                # one side has no name at all
    return keep


# ------------------------------------------------------------------ interactions

def vectorise(f):
    v = [f[k] for k in FEATURES]
    # A few hand-picked interactions: name similarity matters more with corroboration.
    v += [f["name_sim"] * f["date_match"], f["name_sim"] * f["addr_eq"],
          f["name_sim"] * f["legal_conflict"], f["name_sim"] ** 4,
          f["stem_eq"] * f["tok_jacc"], f["name_missing"] * f["evidence_n"]]
    return v


# ------------------------------------------------------------------ logistic regression

def sigmoid(z):
    return 1 / (1 + math.exp(-max(-35, min(35, z))))


def train_lr(X, y, epochs=40, lr=0.1, l2=1e-4, seed=0):
    rng = random.Random(seed)
    n = len(X[0])
    w = [0.0] * n
    idx = list(range(len(X)))
    pos = sum(y) or 1
    wpos = (len(y) - pos) / pos              # balance classes
    for ep in range(epochs):
        rng.shuffle(idx)
        step = lr / (1 + ep * 0.2)
        for i in idx:
            x = X[i]
            p = sigmoid(sum(wi * xi for wi, xi in zip(w, x)))
            g = (p - y[i]) * (wpos if y[i] else 1.0)
            for j in range(n):
                w[j] -= step * (g * x[j] + l2 * w[j])
    return w


def predict(w, x):
    return sigmoid(sum(wi * xi for wi, xi in zip(w, x)))


# ------------------------------------------------------------------ evaluation

def prf(pred, truth, scope):
    """Precision/recall restricted to A ids in scope (the labelled sample)."""
    pred = {p for p in pred if p[0] in scope}
    tp = len(pred & truth)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(truth) if truth else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f, tp, len(pred) - tp, len(truth) - tp


def best_threshold(scored, truth, scope):
    best = (0, 0.5)
    for t in [i / 100 for i in range(5, 100)]:
        f = prf({pr for pr, s in scored if s >= t}, truth, scope)[2]
        if f > best[0]:
            best = (f, t)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out")
    ap.add_argument("--cv", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=None)
    args = ap.parse_args()
    t0 = time.time()
    d = args.data_dir.rstrip("/")
    ra, rb = load(f"{d}/register_a.csv"), load(f"{d}/register_b.csv")
    lut = build_city_lookup([r["city"] for r in ra + rb])
    A, B = prepare(ra, lut), prepare(rb, lut)
    pairs = prefilter(candidate_pairs(A, B), A, B)
    print(f"candidates after prefilter: {len(pairs):,}  ({time.time()-t0:.0f}s)", file=sys.stderr)

    vecs = {p: vectorise(pair_features(A[p[0]], B[p[1]])) for p in pairs}
    print(f"features done ({time.time()-t0:.0f}s)", file=sys.stderr)

    key = load(f"{d}/sample_key.csv")
    scope = {k["a_record_id"] for k in key}
    truth = {(k["a_record_id"], k["b_record_id"]) for k in key if k["b_record_id"]}
    lab = [p for p in pairs if p[0] in scope]
    reach = len(truth & set(lab))
    print(f"labelled candidates {len(lab):,}; blocking recall {reach}/{len(truth)}", file=sys.stderr)

    if args.cv:
        ids = sorted(scope)
        random.Random(1).shuffle(ids)
        folds = [set(ids[i::args.cv]) for i in range(args.cv)]
        oof = []
        for k, fold in enumerate(folds):
            tr = [p for p in lab if p[0] not in fold]
            w = train_lr([vecs[p] for p in tr], [int(p in truth) for p in tr])
            oof += [(p, predict(w, vecs[p])) for p in lab if p[0] in fold]
        t = best_threshold(oof, truth, scope)
        p, r, f, tp, fp, fn = prf({pr for pr, s in oof if s >= t}, truth, scope)
        print(f"CV ({args.cv}-fold) threshold={t:.2f}  P={p:.3f} R={r:.3f} F1={f:.3f} "
              f"tp={tp} fp={fp} fn={fn}", file=sys.stderr)
        if args.threshold is None:
            args.threshold = t
        with open("cv_errors.tsv", "w", encoding="utf-8") as fh:
            pred = {pr for pr, s in oof if s >= t}
            sc = dict(oof)
            for pr in sorted((pred - truth) | (truth - pred)):
                kind = "FP" if pr in pred else "FN"
                fh.write("\t".join([kind, f"{sc.get(pr, -1):.2f}", A[pr[0]]["raw"]["name"],
                                    B[pr[1]]["raw"]["name"], str(A[pr[0]]["raw"]),
                                    str(B[pr[1]]["raw"])]) + "\n")

    w = train_lr([vecs[p] for p in lab], [int(p in truth) for p in lab])
    names = FEATURES + ["sim*date", "sim*addr", "sim*legalconf", "sim^4", "stem*jacc", "noname*ev"]
    print("weights:", ", ".join(f"{n}={x:+.2f}" for n, x in zip(names, w)), file=sys.stderr)
    thr = args.threshold if args.threshold is not None else 0.5
    out = sorted(p for p in pairs if predict(w, vecs[p]) >= thr)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(out)
    per_a = defaultdict(int)
    for a, _ in out:
        per_a[a] += 1
    print(f"wrote {len(out):,} pairs for {len(per_a):,} A records, threshold {thr:.2f} "
          f"({time.time()-t0:.0f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()
