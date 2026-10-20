"""Step 2: experiments E1-E5 and the model comparison (E7) for one dataset.

E1  Baseline speaker verification (cosine scoring): EER, minDCF, DET curve
E2  Emotional mismatch: EER for every emotion pair (heatmap) + grouped conditions
E3  Emotional intensity: neutral reference vs emotional probe, per intensity level
E4  Emotion recognition accuracy of the candidate emotion models
E5  Calibration to likelihood ratios with speaker-disjoint cross-validation,
    plain vs emotion-aware (oracle labels and predicted labels)
E7  Same-emotion vs mismatched EER for every speaker model (ECAPA, x-vector, WavLM)

E1-E5 use the primary model (ECAPA-TDNN, the dissertation's model).

Usage: python evaluate.py <ravdess|cremad> [--out outputs]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_curve

from common import DATASETS, build_pairs, cllr, eer, min_cllr, pair_metrics, rescore, speaker_folds

PRIMARY = "ecapa"
MAX_NONTARGET = 1_000_000
N_FOLDS = 4


def neutral_vs(pairs, emo, level):
    """Neutral recording on one side, `emo` at intensity `level` on the other."""
    return (((pairs.emo_a == "neutral") & (pairs.emo_b == emo) & (pairs.int_b == level)) |
            ((pairs.emo_b == "neutral") & (pairs.emo_a == emo) & (pairs.int_a == level)))


def neutral_vs_level(pairs, level):
    return pairs.has_neutral & ~pairs.emo_match & (
        ((pairs.emo_a != "neutral") & (pairs.int_a == level)) |
        ((pairs.emo_b != "neutral") & (pairs.int_b == level)))


# ------------------------------------------------------------------ E1

def e1(pairs, res, fig, name):
    rows = {"all pairs": pair_metrics(pairs),
            "same sentence": pair_metrics(pairs[pairs.same_text]),
            "different sentence": pair_metrics(pairs[~pairs.same_text]),
            "same-gender non-targets only": pair_metrics(pairs[pairs.target | pairs.same_gender])}
    df = pd.DataFrame(rows).T
    df.to_csv(res / "E1_baseline.csv")

    t, n = pairs.score[pairs.target].values, pairs.score[~pairs.target].values
    fpr, tpr, _ = roc_curve(np.r_[np.ones(len(t)), np.zeros(len(n))], np.r_[t, n])
    keep = (fpr > 0) & (tpr < 1)
    plt.figure(figsize=(4.5, 4.5))
    plt.plot(norm.ppf(fpr[keep]), norm.ppf(1 - tpr[keep]))
    ticks = [0.001, 0.01, 0.05, 0.2, 0.5]
    plt.xticks(norm.ppf(ticks), [f"{100*x:g}" for x in ticks])
    plt.yticks(norm.ppf(ticks), [f"{100*x:g}" for x in ticks])
    plt.xlabel("False acceptance rate (%)"); plt.ylabel("False rejection rate (%)")
    plt.title(f"E1: ECAPA-TDNN on {name} (EER {rows['all pairs']['EER_%']}%)")
    plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(fig / "E1_det.png", dpi=200); plt.close()

    plt.figure(figsize=(5, 3.5))
    plt.hist(n, bins=100, alpha=.6, density=True, label="different speaker")
    plt.hist(t, bins=100, alpha=.6, density=True, label="same speaker")
    plt.xlabel("cosine similarity"); plt.legend(); plt.title(f"E1: score distributions ({name})")
    plt.tight_layout(); plt.savefig(fig / "E1_scores.png", dpi=200); plt.close()
    return df


# ------------------------------------------------------------------ E2

def emotion_groups(pairs):
    return {
        "same emotion": pairs.emo_match,
        "neutral vs neutral": (pairs.emo_a == "neutral") & (pairs.emo_b == "neutral"),
        "neutral vs emotional": pairs.has_neutral & ~pairs.emo_match,
        "emotional vs different emotional": ~pairs.has_neutral & ~pairs.emo_match,
        "any mismatch": ~pairs.emo_match,
    }


def e2(pairs, res, fig, name, emotions):
    k = len(emotions)
    mat = np.full((k, k), np.nan)
    for x in range(k):
        for y in range(x, k):
            ex, ey = emotions[x], emotions[y]
            sel = ((pairs.emo_a == ex) & (pairs.emo_b == ey)) | ((pairs.emo_a == ey) & (pairs.emo_b == ex))
            mat[x, y] = mat[y, x] = pair_metrics(pairs[sel])["EER_%"]
    pd.DataFrame(mat, index=emotions, columns=emotions).to_csv(res / "E2_eer_matrix.csv")
    df = pd.DataFrame({g: pair_metrics(pairs[s]) for g, s in emotion_groups(pairs).items()}).T
    df.to_csv(res / "E2_groups.csv")

    plt.figure(figsize=(6.2, 5.2))
    plt.imshow(mat, cmap="viridis_r")
    plt.colorbar(label="EER (%)")
    plt.xticks(range(k), emotions, rotation=45, ha="right"); plt.yticks(range(k), emotions)
    for x in range(k):
        for y in range(k):
            plt.text(y, x, f"{mat[x, y]:.1f}", ha="center", va="center", fontsize=7,
                     color="white" if mat[x, y] > np.nanmean(mat) else "black")
    plt.title(f"E2: speaker-verification EER by emotion pair ({name})")
    plt.tight_layout(); plt.savefig(fig / "E2_heatmap.png", dpi=200); plt.close()
    return df


# ------------------------------------------------------------------ E3

def e3(pairs, res, fig, name, emotions, levels):
    rows = []
    for emo in emotions:
        if emo == "neutral":
            continue
        for lvl in levels:
            sel = neutral_vs(pairs, emo, lvl)
            if sel.any():
                rows.append({"emotion": emo, "intensity": lvl, **pair_metrics(pairs[sel])})
    df = pd.DataFrame(rows)
    df.to_csv(res / "E3_intensity.csv", index=False)

    piv = df.pivot(index="emotion", columns="intensity", values="EER_%")
    piv = piv.loc[[e for e in emotions if e in piv.index], [l for l in levels if l in piv.columns]]
    ax = piv.plot.bar(figsize=(6, 3.6), rot=30)
    ax.set_ylabel("EER (%)"); ax.set_title(f"E3: neutral vs emotional probe, by intensity ({name})")
    plt.tight_layout(); plt.savefig(fig / "E3_intensity.png", dpi=200); plt.close()
    return piv


# ------------------------------------------------------------------ E4

def e4(meta, out, res, fig, emotions):
    rows, preds = [], {}
    for p in sorted(out.glob("emotion_*.npy")):
        key = p.stem.replace("emotion_", "")
        labels = json.loads((out / f"emotion_{key}_labels.json").read_text())
        probs = np.load(p)
        known = [l for l in labels if l in emotions]
        # Restrict to classes both the model and the dataset have.
        keep_cols = [labels.index(l) for l in known]
        pred = np.array(known)[probs[:, keep_cols].argmax(1)]
        preds[key] = pred
        mask = meta.emotion.isin(known).values
        y, yhat = meta.emotion.values[mask], pred[mask]
        rows.append({"model": key, "classes": len(known), "n_files": int(mask.sum()),
                     "accuracy_%": round(100 * accuracy_score(y, yhat), 1),
                     "macro_F1": round(f1_score(y, yhat, average="macro"), 3),
                     "chance_%": round(100 / len(known), 1)})
        cm = confusion_matrix(y, yhat, labels=known, normalize="true")
        plt.figure(figsize=(5, 4.4))
        plt.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        plt.xticks(range(len(known)), known, rotation=45, ha="right"); plt.yticks(range(len(known)), known)
        for a in range(len(known)):
            for b in range(len(known)):
                plt.text(b, a, f"{cm[a, b]:.2f}", ha="center", va="center", fontsize=7,
                         color="white" if cm[a, b] > .5 else "black")
        plt.xlabel("predicted"); plt.ylabel("true"); plt.title(f"E4: {key}")
        plt.tight_layout(); plt.savefig(fig / f"E4_confusion_{key}.png", dpi=200); plt.close()
    df = pd.DataFrame(rows)
    df.to_csv(res / "E4_emotion.csv", index=False)
    return df, preds


# ------------------------------------------------------------------ E5

def features(df, kind, pred=None):
    s = df.score.values
    if kind == "plain":
        return s[:, None]
    if kind == "oracle":
        m = (~df.emo_match).values.astype(float)
        k = df.n_strong.values.astype(float)
        return np.c_[s, m, s * m, k, s * k]
    if kind.startswith("pred:"):
        m = (pred[df.i.values] != pred[df.j.values]).astype(float)
        return np.c_[s, m, s * m]
    if kind == "acoustic":
        # label-free quality measures: |differences| of standardised acoustic descriptors
        d = np.abs(pred[df.i.values] - pred[df.j.values])
        return np.c_[s, d, s[:, None] * d]
    raise ValueError(kind)


def e5(pairs, meta, preds, res, fig, acoustics=None):
    folds = speaker_folds(meta, N_FOLDS)
    fa, fb = pairs.spk_a.map(folds).values, pairs.spk_b.map(folds).values
    pairs = pairs[fa == fb].assign(fold=fa[fa == fb])  # keep only pairs fully inside one fold
    kinds = ["plain", "oracle"] + [f"pred:{k}" for k in preds] + (["acoustic"] if acoustics is not None else [])
    llrs = {k: np.zeros(len(pairs)) for k in kinds}
    for f in range(N_FOLDS):
        tr, te = (pairs.fold != f).values, (pairs.fold == f).values
        for k in kinds:
            p = preds.get(k.split(":", 1)[1]) if k.startswith("pred:") else (acoustics if k == "acoustic" else None)
            lr = LogisticRegression(C=1e4, class_weight="balanced", max_iter=2000)
            lr.fit(features(pairs[tr], k, p), pairs.target[tr])
            # Balanced classes => fitted log-odds is the log-likelihood ratio.
            llrs[k][te] = lr.decision_function(features(pairs[te], k, p))

    tgt = pairs.target.values
    raw_t, raw_n = pairs.score[tgt].values, pairs.score[~tgt].values
    rows = {"raw cosine (uncalibrated)": {"Cllr": None, "minCllr": round(min_cllr(raw_t, raw_n), 3),
                                          "EER_%": round(eer(raw_t, raw_n)[0], 2)}}
    for k in kinds:
        t, n = llrs[k][tgt], llrs[k][~tgt]
        rows[f"calibrated: {k}"] = {"Cllr": round(cllr(t, n), 3), "minCllr": round(min_cllr(t, n), 3),
                                    "EER_%": round(eer(t, n)[0], 2)}
    df = pd.DataFrame(rows).T
    df.to_csv(res / "E5_calibration.csv")

    plt.figure(figsize=(5.5, 4))
    for k, style in zip(["plain", "oracle"], ["-", "--"]):
        t, n = np.sort(llrs[k][tgt] / np.log(10)), np.sort(llrs[k][~tgt] / np.log(10))
        plt.plot(t, 1 - np.arange(len(t)) / len(t), style, color="C0", label=f"same speaker ({k})")
        plt.plot(n, 1 - np.arange(len(n)) / len(n), style, color="C3", label=f"different speaker ({k})")
    plt.xlabel("log10 likelihood ratio"); plt.ylabel("proportion ≥ x")
    plt.title("E5: Tippett plot (speaker-disjoint CV)"); plt.legend(fontsize=7); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(fig / "E5_tippett.png", dpi=200); plt.close()
    return df


# ------------------------------------------------------------------ E7

def e7(pairs, out, res, levels):
    rows = []
    for p in sorted(out.glob("spk_*.npy")):
        model = p.stem.replace("spk_", "")
        pp = rescore(pairs, np.load(p))
        g = emotion_groups(pp)
        row = {"model": model,
               "all": pair_metrics(pp)["EER_%"],
               "same emotion": pair_metrics(pp[g["same emotion"]])["EER_%"],
               "any mismatch": pair_metrics(pp[g["any mismatch"]])["EER_%"]}
        for lvl in levels:
            row[f"neutral vs {lvl}"] = pair_metrics(pp[neutral_vs_level(pp, lvl)])["EER_%"]
        rows.append(row)
    df = pd.DataFrame(rows).set_index("model")
    df["mismatch / same (x)"] = (df["any mismatch"] / df["same emotion"]).round(2)
    df.to_csv(res / "E7_models.csv")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=list(DATASETS))
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    cfg = DATASETS[args.dataset]
    out = Path(args.out) / args.dataset
    res, fig = out / "results", out / "figures"
    res.mkdir(exist_ok=True); fig.mkdir(exist_ok=True)
    name = {"ravdess": "RAVDESS", "cremad": "CREMA-D"}[args.dataset]

    meta = pd.read_csv(out / "metadata.csv")
    pairs = build_pairs(meta, np.load(out / f"spk_{PRIMARY}.npy"), MAX_NONTARGET, levels=cfg["levels"])
    print(f"{name}: {pairs.target.sum()} target / {(~pairs.target).sum()} non-target pairs\n")

    pd.set_option("display.width", 160)
    print("E1 baseline\n", e1(pairs, res, fig, name), "\n")
    print("E2 emotion groups\n", e2(pairs, res, fig, name, cfg["emotions"]), "\n")
    print("E3 intensity\n", e3(pairs, res, fig, name, cfg["emotions"], cfg["levels"]), "\n")
    e4df, preds = e4(meta, out, res, fig, cfg["emotions"])
    print("E4 emotion recognition\n", e4df, "\n")
    acoustics = None
    if (out / "acoustics.csv").exists():
        a = pd.read_csv(out / "acoustics.csv").replace([np.inf, -np.inf], np.nan)
        a = a.fillna(a.mean())
        acoustics = ((a - a.mean()) / a.std()).values
    print("E5 calibration\n", e5(pairs, meta, preds, res, fig, acoustics), "\n")
    print("E7 speaker models\n", e7(pairs, out, res, cfg["levels"]))


if __name__ == "__main__":
    main()
