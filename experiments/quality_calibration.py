"""Step 5d (E12): label-free acoustic quality-measure calibration, within and across corpora.

Calibration maps a cosine score to a log-LR with logistic regression. The "acoustic"
variant adds the absolute between-recording differences of five standardised acoustic
descriptors (see acoustics.py) and their interactions with the score. No emotion labels
or classifiers are needed at test time.

  within corpus : speaker-disjoint 4-fold CV (as E5)
  cross corpus  : fit on all trials of one corpus, apply to the other

Speaker-level bootstrap CIs are reported for the Cllr improvement (plain - acoustic).

Usage: python quality_calibration.py [--out outputs] [--model ecapa] [--n 100]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from common import DATASETS, build_pairs, cllr, eer, speaker_folds

MAX_NONTARGET = 1_000_000


def standardised_acoustics(out, d, ref=None):
    a = pd.read_csv(out / d / "acoustics.csv").replace([np.inf, -np.inf], np.nan)
    a = a.fillna(a.mean())
    ref = a if ref is None else ref  # standardise with the training corpus statistics
    return ((a - ref.mean()) / ref.std()).values, a


def feats(p, A, kind):
    s = p.score.values
    if kind == "plain":
        return s[:, None]
    d = np.abs(A[p.i.values] - A[p.j.values])
    return np.c_[s, d, s[:, None] * d]


def fit(p, A, kind):
    return LogisticRegression(C=1e4, class_weight="balanced", max_iter=3000).fit(feats(p, A, kind), p.target)


def weighted_cllr(llr, y, w):
    t = np.sum(w[y] * np.logaddexp(0, -llr[y])) / w[y].sum()
    n = np.sum(w[~y] * np.logaddexp(0, llr[~y])) / w[~y].sum()
    return 0.5 * (t + n) / np.log(2)


def boot_delta(llr_a, llr_b, y, spk_a, spk_b, n, seed=0):
    speakers = np.unique(np.r_[spk_a, spk_b])
    ia, ib = np.searchsorted(speakers, spk_a), np.searchsorted(speakers, spk_b)
    rng, d = np.random.default_rng(seed), []
    for _ in range(n):
        c = np.bincount(rng.integers(0, len(speakers), len(speakers)), minlength=len(speakers)).astype(float)
        w = c[ia] * c[ib]
        d.append(weighted_cllr(llr_a, y, w) - weighted_cllr(llr_b, y, w))
    return np.percentile(d, [2.5, 97.5])


def report(setting, p, llr, n_boot):
    y = p.target.values
    row = {"setting": setting}
    for k in ["plain", "acoustic"]:
        row[f"Cllr_{k}"] = round(cllr(llr[k][y], llr[k][~y]), 3)
        row[f"EER_{k}"] = round(eer(llr[k][y], llr[k][~y])[0], 2)
        mm = ~p.emo_match.values
        row[f"EER_mismatch_{k}"] = round(eer(llr[k][y & mm], llr[k][~y & mm])[0], 2)
    lo, hi = boot_delta(llr["plain"], llr["acoustic"], y, p.spk_a.values, p.spk_b.values, n_boot)
    row["dCllr"] = round(row["Cllr_plain"] - row["Cllr_acoustic"], 3)
    row["dCllr_CI95"] = f"[{lo:.3f}, {hi:.3f}]"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--model", default="ecapa")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    out = Path(args.out)

    data = {}
    for d in DATASETS:
        meta = pd.read_csv(out / d / "metadata.csv")
        data[d] = (meta, build_pairs(meta, np.load(out / d / f"spk_{args.model}.npy"), MAX_NONTARGET))

    rows = []
    for d, (meta, pairs) in data.items():
        A, _ = standardised_acoustics(out, d)
        fold = meta.speaker.map(speaker_folds(meta, 4)).values
        p = pairs[fold[pairs.i.values] == fold[pairs.j.values]]
        pf = fold[p.i.values]
        llr = {k: np.zeros(len(p)) for k in ["plain", "acoustic"]}
        for f in range(4):
            for k in llr:
                llr[k][pf == f] = fit(p[pf != f], A, k).decision_function(feats(p[pf == f], A, k))
        rows.append(report(f"CV within {d}", p, llr, args.n))
        print(rows[-1], flush=True)

    for src, tgt in [("ravdess", "cremad"), ("cremad", "ravdess")]:
        A_src, raw_src = standardised_acoustics(out, src)
        A_tgt, _ = standardised_acoustics(out, tgt, ref=raw_src)
        ps, pt = data[src][1], data[tgt][1]
        llr = {k: fit(ps, A_src, k).decision_function(feats(pt, A_tgt, k)) for k in ["plain", "acoustic"]}
        rows.append(report(f"train {src} -> test {tgt}", pt, llr, args.n))
        print(rows[-1], flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "combined" / "results" / f"E12_quality_calibration_{args.model}.csv", index=False)
    print("\n", df.to_string(index=False))


if __name__ == "__main__":
    main()
