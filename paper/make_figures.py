"""Paper figures, built from the CSVs written by experiments/{evaluate,nap}.py.

Usage: python make_figures.py [../experiments/outputs]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "../experiments/outputs")
FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)
NAMES = {"ravdess": "RAVDESS", "cremad": "CREMA-D"}
MODELS = {"ecapa": "ECAPA-TDNN", "xvector": "x-vector", "wavlm": "WavLM-SV"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "font.family": "serif"})


def heatmaps():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [8, 6], "wspace": 0.42})
    vmax = max(pd.read_csv(OUT / d / "results" / "E2_eer_matrix.csv", index_col=0).values.max() for d in NAMES)
    for ax, d in zip(axes, NAMES):
        m = pd.read_csv(OUT / d / "results" / "E2_eer_matrix.csv", index_col=0)
        im = ax.imshow(m.values, cmap="viridis_r", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(m)), m.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(m)), m.index)
        for i in range(len(m)):
            for j in range(len(m)):
                v = m.values[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6,
                        color="white" if v > vmax * 0.55 else "black")
        ax.set_title(f"{NAMES[d]} (ECAPA-TDNN)")
    fig.colorbar(im, ax=axes, shrink=0.85, label="EER (%)")
    fig.savefig(FIG / "fig_heatmaps.pdf", bbox_inches="tight"); plt.close(fig)


def intensity():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for ax, d in zip(axes, NAMES):
        e7 = pd.read_csv(OUT / d / "results" / "E7_models.csv", index_col="model")
        same = e7["same emotion"]
        lv = [c for c in e7.columns if c.startswith("neutral vs ")]
        x = np.arange(len(lv) + 1)
        for k, (m, label) in enumerate(MODELS.items()):
            ax.plot(x, [same[m]] + [e7.loc[m, c] for c in lv], "-o", ms=3.5, color=f"C{k}", label=label)
        ax.set_xticks(x, ["same\nemotion"] + [c.replace("neutral vs ", "neutral vs\n") for c in lv])
        ax.set_title(NAMES[d]); ax.grid(alpha=.3)
    axes[0].set_ylabel("EER (%)"); axes[1].legend(fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "fig_intensity.pdf", bbox_inches="tight"); plt.close(fig)


def nap_curves():
    df = pd.read_csv(OUT / "combined" / "results" / "E6_emotion_compensation.csv")
    settings = ["CV within ravdess", "CV within cremad", "train ravdess -> test cremad", "train cremad -> test ravdess"]
    titles = ["RAVDESS (CV)", "CREMA-D (CV)", "RAVDESS → CREMA-D", "CREMA-D → RAVDESS"]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.2), sharey=False)
    for ax, s, t in zip(axes, settings, titles):
        for k, (m, label) in enumerate(MODELS.items()):
            d = df[(df.setting == s) & (df.model == m)]
            nap = d[d["transform"].str.startswith("emotion-NAP")]
            ks = nap["transform"].str.extract(r"k=(\d+)")[0].astype(int)
            raw = d[d["transform"] == "none (raw cosine)"].EER_mismatch.iloc[0]
            wccn = d[d["transform"].str.startswith("WCCN")].EER_mismatch.iloc[0]
            ax.plot(ks, nap.EER_mismatch / raw, "-o", ms=3, color=f"C{k}", label=label)
            ax.plot([ks.min(), ks.max()], [wccn / raw] * 2, ":", color=f"C{k}", lw=1)
        ax.axhline(1, color="k", lw=.7)
        ax.set_xscale("log", base=2); ax.set_title(t); ax.grid(alpha=.3); ax.set_xlabel("k")
    axes[0].set_ylabel("EER$_{mismatch}$ / raw cosine")
    axes[0].legend(fontsize=6.5, loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "fig_nap.pdf", bbox_inches="tight"); plt.close(fig)


def mechanism():
    df = pd.read_csv(OUT / "combined" / "results" / "E8_coefficients.csv")
    df = df[df.term != "mismatch"]
    terms = list(dict.fromkeys(df.term))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1), sharey=True)
    for ax, d in zip(axes, NAMES):
        for k, (m, label) in enumerate(MODELS.items()):
            g = df[(df.dataset == d) & (df.model == m)].set_index("term").loc[terms]
            # express each coefficient relative to that model's pooled target-score SD
            sd = pd.read_csv(OUT / "combined" / "results" / "E8b_score_shifts.csv").query(
                "dataset == @d and model == @m and trials == 'target'").pooled_sd.iloc[0]
            y = np.arange(len(terms)) + (k - 1) * 0.22
            ax.errorbar(g.coef / sd, y, xerr=[(g.coef - g.ci_low) / sd, (g.ci_high - g.coef) / sd],
                        fmt="o", ms=3, color=f"C{k}", label=label, capsize=1.5)
        ax.axvline(0, color="k", lw=.7)
        ax.set_yticks(range(len(terms)), terms); ax.invert_yaxis()
        ax.set_title(NAMES[d]); ax.grid(alpha=.3)
        ax.set_xlabel("change in same-speaker score\n(target-score SDs per 1 SD of difference)")
    axes[1].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout(); fig.savefig(FIG / "fig_mechanism.pdf", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    heatmaps(); intensity(); nap_curves(); mechanism()
    print("wrote", sorted(p.name for p in FIG.iterdir()))
