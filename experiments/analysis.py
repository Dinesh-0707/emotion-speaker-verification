"""Step 5b: why does emotion hurt? (E8 mechanism, E9 probing, E11 gender, score shifts)

E8   Mechanism. On same-speaker (target) trials, regress the similarity score on the
     emotion-mismatch indicator, then add absolute acoustic differences between the two
     recordings (F0 level, F0 spread, energy, speech duration, spectral centroid). The drop
     in the mismatch coefficient is the share of the emotion effect carried by those
     acoustic changes. Standard errors are clustered by speaker.
E8b  Score shifts: does mismatch lower genuine (target) scores, raise impostor scores, or both?
E9   Probing. How much emotion can be decoded from each speaker embedding, with a linear
     classifier vs a small MLP, under speaker-disjoint 4-fold CV.
E11  Gender: the mismatch effect separately for female and male speakers.

Usage: python analysis.py [--out outputs]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import DATASETS, build_pairs, l2norm, pair_metrics, speaker_folds

MODELS = ["ecapa", "xvector", "wavlm"]
ACOUSTIC = ["f0_median_st", "f0_sd_st", "energy_db", "speech_dur_s", "log_centroid"]
LABELS = {"f0_median_st": "|ΔF0 level|", "f0_sd_st": "|ΔF0 spread|", "energy_db": "|Δenergy|",
          "speech_dur_s": "|Δduration|", "log_centroid": "|Δspectral centroid|"}
MAX_NONTARGET = 1_000_000


def load(out, d, model):
    meta = pd.read_csv(out / d / "metadata.csv")
    pairs = build_pairs(meta, np.load(out / d / f"spk_{model}.npy"), MAX_NONTARGET,
                        levels=DATASETS[d]["levels"])
    return meta, pairs


# ------------------------------------------------------------------ E8

def mechanism(meta, pairs, ac, d, model):
    t = pairs[pairs.target].copy()
    A = ac.values
    ok = np.isfinite(A).all(1)
    t = t[ok[t.i.values] & ok[t.j.values]]
    X = pd.DataFrame({c: np.abs(A[t.i.values, k] - A[t.j.values, k]) for k, c in enumerate(ACOUSTIC)})
    X = (X - X.mean()) / X.std()  # standardised: coefficients are per 1 SD of difference
    X["mismatch"] = (~t.emo_match.values).astype(float)
    X["same_text"] = t.same_text.values.astype(float)
    y = t.score.values
    groups = t.spk_a.values

    def fit(cols):
        return sm.OLS(y, sm.add_constant(X[cols])).fit(cov_type="cluster", cov_kwds={"groups": groups})

    base = fit(["mismatch", "same_text"])
    full = fit(["mismatch", "same_text"] + ACOUSTIC)
    acoustic_only = fit(["same_text"] + ACOUSTIC)
    b0, b1 = base.params["mismatch"], full.params["mismatch"]
    row = {"dataset": d, "model": model, "n_target": len(t),
           "mismatch_coef_alone": round(b0, 4), "mismatch_coef_with_acoustics": round(b1, 4),
           "share_explained_%": round(100 * (1 - b1 / b0), 1),
           "R2_mismatch_only": round(base.rsquared, 3), "R2_acoustics_only": round(acoustic_only.rsquared, 3),
           "R2_full": round(full.rsquared, 3)}
    coefs = [{"dataset": d, "model": model, "term": LABELS.get(c, c), "coef": full.params[c],
              "ci_low": full.conf_int().loc[c, 0], "ci_high": full.conf_int().loc[c, 1],
              "p": full.pvalues[c]} for c in ACOUSTIC + ["mismatch"]]
    return row, coefs


# ------------------------------------------------------------------ E8b

def score_shifts(pairs, d, model):
    rows = []
    for kind, sel in [("target", pairs.target), ("non-target", ~pairs.target)]:
        p = pairs[sel]
        s_same, s_mis = p.score[p.emo_match].mean(), p.score[~p.emo_match].mean()
        rows.append({"dataset": d, "model": model, "trials": kind,
                     "mean_score_same": round(s_same, 4), "mean_score_mismatch": round(s_mis, 4),
                     "shift": round(s_mis - s_same, 4),
                     "pooled_sd": round(p.score.std(), 4)})
    return rows


# ------------------------------------------------------------------ E9

def probe(meta, X, d, model):
    folds = speaker_folds(meta, 4)
    f = meta.speaker.map(folds).values
    y = pd.factorize(meta.emotion)[0]  # integer labels (MLP early stopping rejects strings)
    Z = l2norm(X)
    res = {}
    for name, clf in [("linear", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))),
                      ("MLP", lambda: make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-3, max_iter=500,
                                                                                     early_stopping=True, random_state=0)))]:
        pred = np.empty(len(y), dtype=int)
        for k in range(4):
            m = clf().fit(Z[f != k], y[f != k])
            pred[f == k] = m.predict(Z[f == k])
        res[name] = balanced_accuracy_score(y, pred)
    n = meta.emotion.nunique()
    return {"dataset": d, "model": model, "classes": n, "chance_%": round(100 / n, 1),
            "linear_bal_acc_%": round(100 * res["linear"], 1), "MLP_bal_acc_%": round(100 * res["MLP"], 1)}


# ------------------------------------------------------------------ E11

def gender(meta, pairs, d, model):
    g = meta.gender.values
    rows = []
    for sex in ["female", "male"]:
        sel = (g[pairs.i.values] == sex) & (g[pairs.j.values] == sex)
        p = pairs[sel]
        rows.append({"dataset": d, "model": model, "gender": sex,
                     "EER_same": pair_metrics(p[p.emo_match])["EER_%"],
                     "EER_mismatch": pair_metrics(p[~p.emo_match])["EER_%"]})
    return rows


def plot_mechanism(coefs, fig):
    df = pd.DataFrame(coefs)
    df = df[df.model == "ecapa"]
    fig_, axes = plt.subplots(1, 2, figsize=(7, 2.4), sharey=True)
    for ax, (d, g) in zip(axes, df.groupby("dataset", sort=False)):
        g = g.iloc[::-1]
        ax.errorbar(g.coef, range(len(g)), xerr=[g.coef - g.ci_low, g.ci_high - g.coef], fmt="o", ms=3)
        ax.axvline(0, color="k", lw=.7)
        ax.set_yticks(range(len(g)), g.term); ax.set_title(f"{d}: effect on same-speaker score")
        ax.grid(alpha=.3); ax.set_xlabel("Δ cosine (per SD / mismatch)")
    fig_.tight_layout(); fig_.savefig(fig / "E8_mechanism.png", dpi=200); plt.close(fig_)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    out = Path(ap.parse_args().out)
    res, fig = out / "combined" / "results", out / "combined" / "figures"
    res.mkdir(parents=True, exist_ok=True); fig.mkdir(parents=True, exist_ok=True)

    mech, coefs, shifts, probes, genders = [], [], [], [], []
    for d in DATASETS:
        ac = pd.read_csv(out / d / "acoustics.csv").replace([np.inf, -np.inf], np.nan)
        for model in MODELS:
            meta, pairs = load(out, d, model)
            r, c = mechanism(meta, pairs, ac, d, model)
            mech.append(r); coefs += c
            shifts += score_shifts(pairs, d, model)
            genders += gender(meta, pairs, d, model)
            probes.append(probe(meta, np.load(out / d / f"spk_{model}.npy"), d, model))
            print(r, "\n", probes[-1], flush=True)

    pd.set_option("display.width", 200)
    for name, rows in [("E8_mechanism", mech), ("E8_coefficients", coefs), ("E8b_score_shifts", shifts),
                       ("E9_probing", probes), ("E11_gender", genders)]:
        df = pd.DataFrame(rows)
        df.to_csv(res / f"{name}.csv", index=False)
        print(f"\n{name}\n", df.round(4).to_string(index=False))
    plot_mechanism(coefs, fig)


if __name__ == "__main__":
    main()
