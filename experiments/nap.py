"""Step 3 (E6): emotion compensation in the embedding space.

Emotion-NAP (nuisance attribute projection, Campbell et al. 2006, applied to emotion):
for each training speaker, the mean embedding of each (emotion, intensity) condition minus
that speaker's overall mean is an "emotion offset". The top-k principal directions of those
offsets span the emotion subspace, which is projected out of every embedding. Emotion labels
are needed only for TRAINING speakers; at test time nothing about the recordings is known.

Baselines: no transform, train-mean centering only, and WCCN (within-speaker covariance
normalisation; uses speaker labels only, so it removes all within-speaker variability, not
emotion specifically).

Evaluated (a) within each dataset with speaker-disjoint 4-fold CV, and (b) cross-corpus:
fit on all of one dataset, test on the other.

Usage: python nap.py [--out outputs]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DATASETS, build_pairs, l2norm, pair_metrics, rescore, speaker_folds

KS = [1, 2, 4, 8, 16, 32]
MODELS = ["ecapa", "xvector", "wavlm"]
N_FOLDS = 4
MAX_NONTARGET = 1_000_000


# ------------------------------------------------------------------ transforms

class Center:
    name = "centering"

    def fit(self, X, meta):
        self.mu = X.mean(0)
        return self

    def __call__(self, X):
        return l2norm(X - self.mu)


class EmotionNAP(Center):
    def __init__(self, k):
        self.k, self.name = k, f"emotion-NAP k={k}"

    def fit(self, X, meta):
        super().fit(X, meta)
        Z = Center.__call__(self, X)
        offsets = []
        for _, idx in meta.reset_index(drop=True).groupby("speaker").groups.items():
            zs = Z[idx]
            mu_s = zs.mean(0)
            cond = meta.iloc[idx][["emotion", "intensity"]].astype(str).agg("|".join, axis=1).values
            for c in np.unique(cond):
                offsets.append(zs[cond == c].mean(0) - mu_s)
        _, _, vt = np.linalg.svd(np.stack(offsets), full_matrices=False)
        self.U = vt[: self.k]
        return self

    def __call__(self, X):
        Z = Center.__call__(self, X)
        return l2norm(Z - (Z @ self.U.T) @ self.U)


class WCCN(Center):
    name = "WCCN (speaker labels only)"

    def __init__(self, reg=0.1):
        self.reg = reg

    def fit(self, X, meta):
        super().fit(X, meta)
        Z = Center.__call__(self, X)
        spk = meta.speaker.values
        D = np.concatenate([Z[spk == s] - Z[spk == s].mean(0) for s in np.unique(spk)])
        W = np.cov(D, rowvar=False)
        W = (1 - self.reg) * W + self.reg * np.trace(W) / len(W) * np.eye(len(W))
        vals, vecs = np.linalg.eigh(W)
        self.B = vecs @ np.diag(vals ** -0.5) @ vecs.T
        return self

    def __call__(self, X):
        return l2norm(Center.__call__(self, X) @ self.B)


def transforms():
    return [Center(), WCCN()] + [EmotionNAP(k) for k in KS]


def summarise(pairs):
    same, mism = pairs[pairs.emo_match], pairs[~pairs.emo_match]
    e_all, e_same, e_mis = (pair_metrics(p)["EER_%"] for p in (pairs, same, mism))
    return {"EER_all": e_all, "EER_same_emotion": e_same, "EER_mismatch": e_mis,
            "gap": round(e_mis - e_same, 2)}


# ------------------------------------------------------------------ evaluations

def within_dataset(dataset, model, out):
    meta = pd.read_csv(out / dataset / "metadata.csv")
    X = np.load(out / dataset / f"spk_{model}.npy")
    pairs = build_pairs(meta, X, MAX_NONTARGET)
    folds = speaker_folds(meta, N_FOLDS)
    fold = meta.speaker.map(folds).values
    pairs = pairs[fold[pairs.i.values] == fold[pairs.j.values]]

    rows = [{"transform": "none (raw cosine)", **summarise(pairs)}]
    saved = {"none": pairs.score.values}
    for tf in transforms():
        Z = np.zeros_like(X)
        for f in range(N_FOLDS):
            tr, te = fold != f, fold == f
            Z[te] = tf.fit(X[tr], meta[tr])(X[te])
        scored = rescore(pairs, Z)
        rows.append({"transform": tf.name, **summarise(scored)})
        saved[tf.name] = scored.score.values
    np.savez(out / dataset / f"E6_cv_scores_{model}.npz", i=pairs.i.values, j=pairs.j.values,
             target=pairs.target.values, emo_match=pairs.emo_match.values, **saved)
    return pd.DataFrame(rows).assign(setting=f"CV within {dataset}", model=model)


def cross_corpus(src, tgt, model, out):
    ms, mt = (pd.read_csv(out / d / "metadata.csv") for d in (src, tgt))
    Xs, Xt = (np.load(out / d / f"spk_{model}.npy") for d in (src, tgt))
    pairs = build_pairs(mt, Xt, MAX_NONTARGET)
    rows = [{"transform": "none (raw cosine)", **summarise(pairs)}]
    for tf in transforms():
        rows.append({"transform": tf.name, **summarise(rescore(pairs, tf.fit(Xs, ms)(Xt)))})
    return pd.DataFrame(rows).assign(setting=f"train {src} -> test {tgt}", model=model)


def plot(df, fig):
    for setting, d in df.groupby("setting"):
        plt.figure(figsize=(6, 3.8))
        for c, (model, dm) in enumerate(d.groupby("model")):
            nap = dm[dm["transform"].str.startswith("emotion-NAP")]
            k = nap["transform"].str.extract(r"k=(\d+)")[0].astype(int)
            base = dm[dm["transform"] == "centering"].iloc[0]
            plt.plot(k, nap.EER_mismatch, "-o", color=f"C{c}", label=f"{model} mismatch")
            plt.plot(k, nap.EER_same_emotion, "--o", color=f"C{c}", alpha=.6, label=f"{model} same")
            plt.axhline(base.EER_mismatch, color=f"C{c}", lw=.8, ls=":")
        plt.xscale("log", base=2); plt.xlabel("NAP dimensions removed (k)"); plt.ylabel("EER (%)")
        plt.title(f"E6: emotion-NAP, {setting}\n(dotted = centering baseline, mismatched pairs)")
        plt.legend(fontsize=7, ncol=2); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(fig / f"E6_nap_{setting.replace(' ', '_').replace('->', 'to')}.png", dpi=200)
        plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--plot-only", action="store_true", help="redraw figures from the saved CSV")
    args = ap.parse_args()
    out = Path(args.out)
    res, fig = out / "combined" / "results", out / "combined" / "figures"
    res.mkdir(parents=True, exist_ok=True); fig.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        plot(pd.read_csv(res / "E6_emotion_compensation.csv"), fig)
        return

    have = [d for d in DATASETS if (out / d / "metadata.csv").exists()]
    frames = []
    for model in MODELS:
        for d in have:
            if (out / d / f"spk_{model}.npy").exists():
                frames.append(within_dataset(d, model, out))
                print(frames[-1].to_string(index=False), "\n", flush=True)
        for src in have:
            for tgt in have:
                if src != tgt and all((out / x / f"spk_{model}.npy").exists() for x in (src, tgt)):
                    frames.append(cross_corpus(src, tgt, model, out))
                    print(frames[-1].to_string(index=False), "\n", flush=True)
    df = pd.concat(frames)[["setting", "model", "transform", "EER_all", "EER_same_emotion",
                            "EER_mismatch", "gap"]]
    df.to_csv(res / "E6_emotion_compensation.csv", index=False)
    plot(df, fig)


if __name__ == "__main__":
    main()
