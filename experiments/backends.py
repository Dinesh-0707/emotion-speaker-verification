"""Step 5c (E10): adaptive symmetric score normalisation (AS-norm) as a standard back-end.

For each trial (e, t): s' = 0.5 * [(s - mu_e)/sd_e + (s - mu_t)/sd_t], where mu/sd are the
mean/std of the top-N cosine scores of that recording against a cohort of other speakers.
Cohorts: within a corpus, the training folds of 4-fold speaker-disjoint CV; cross-corpus,
the other corpus. Needs no emotion labels at all.

Usage: python backends.py [--out outputs] [--top-n 200]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATASETS, build_pairs, l2norm, pair_metrics, speaker_folds

MODELS = ["ecapa", "xvector", "wavlm"]
MAX_NONTARGET = 1_000_000


def cohort_stats(Z, C, top_n):
    S = Z @ C.T
    top = -np.partition(-S, top_n - 1, axis=1)[:, :top_n]
    return top.mean(1), top.std(1) + 1e-6


def asnorm(pairs, mu, sd):
    s, i, j = pairs.score.values, pairs.i.values, pairs.j.values
    return pairs.assign(score=0.5 * ((s - mu[i]) / sd[i] + (s - mu[j]) / sd[j]))


def summarise(p):
    return {"EER_all": pair_metrics(p)["EER_%"], "EER_same": pair_metrics(p[p.emo_match])["EER_%"],
            "EER_mismatch": pair_metrics(p[~p.emo_match])["EER_%"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--top-n", type=int, default=200)
    args = ap.parse_args()
    out = Path(args.out)
    rows = []
    for model in MODELS:
        data = {d: (pd.read_csv(out / d / "metadata.csv"), np.load(out / d / f"spk_{model}.npy")) for d in DATASETS}
        for d, (meta, X) in data.items():
            Z = l2norm(X)
            pairs = build_pairs(meta, X, MAX_NONTARGET)
            # within-corpus CV: cohort = training-fold speakers
            fold = meta.speaker.map(speaker_folds(meta, 4)).values
            cv = pairs[fold[pairs.i.values] == fold[pairs.j.values]]
            mu, sd = np.zeros(len(Z)), np.zeros(len(Z))
            for f in range(4):
                te = fold == f
                mu[te], sd[te] = cohort_stats(Z[te], Z[~te], args.top_n)
            rows.append({"setting": f"CV within {d}", "model": model, "backend": "raw cosine", **summarise(cv)})
            rows.append({"setting": f"CV within {d}", "model": model, "backend": "AS-norm", **summarise(asnorm(cv, mu, sd))})
            # cross-corpus: cohort = the other corpus
            other = [o for o in DATASETS if o != d][0]
            mu, sd = cohort_stats(Z, l2norm(data[other][1]), args.top_n)
            rows.append({"setting": f"{other} cohort -> test {d}", "model": model, "backend": "raw cosine", **summarise(pairs)})
            rows.append({"setting": f"{other} cohort -> test {d}", "model": model, "backend": "AS-norm",
                         **summarise(asnorm(pairs, mu, sd))})
            print(pd.DataFrame(rows[-4:]).to_string(index=False), flush=True)
    df = pd.DataFrame(rows)
    df["gap"] = (df.EER_mismatch - df.EER_same).round(2)
    df.to_csv(out / "combined" / "results" / "E10_asnorm.csv", index=False)
    print("\n", df.to_string(index=False))


if __name__ == "__main__":
    main()
