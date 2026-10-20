"""Step 4: speaker-level bootstrap 95% confidence intervals for the headline comparisons.

Speakers are resampled with replacement; each pair is weighted by the product of how many
times its two speakers were drawn, so the speaker (not the pair) is the unit of sampling.

  A. emotional-mismatch effect: EER(mismatch) - EER(same emotion), per dataset x model
  B. intensity effect: EER(neutral vs strongest) - EER(neutral vs weakest), per dataset x model
  C. emotion-NAP benefit: EER(mismatch) after centering - after emotion-NAP (CV scores from nap.py)

Usage: python bootstrap.py [--out outputs] [--n 200] [--nap-k 8]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from common import DATASETS, build_pairs
from evaluate import MAX_NONTARGET, neutral_vs_level
from nap import MODELS


def weighted_eer(y, s, w):
    keep = w > 0
    fpr, tpr, _ = roc_curve(y[keep], s[keep], sample_weight=w[keep])
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return 100 * (fpr[i] + fnr[i]) / 2


def bootstrap_diff(spk_a, spk_b, y, s_hi, m_hi, s_lo, m_lo, n, seed=0):
    """CI of EER(s_hi on mask m_hi) - EER(s_lo on mask m_lo) under speaker resampling."""
    speakers = np.unique(np.r_[spk_a, spk_b])
    ia, ib = np.searchsorted(speakers, spk_a), np.searchsorted(speakers, spk_b)
    point = weighted_eer(y[m_hi], s_hi[m_hi], np.ones(m_hi.sum())) - \
        weighted_eer(y[m_lo], s_lo[m_lo], np.ones(m_lo.sum()))
    rng, d = np.random.default_rng(seed), []
    for _ in range(n):
        c = np.bincount(rng.integers(0, len(speakers), len(speakers)), minlength=len(speakers)).astype(float)
        w = c[ia] * c[ib]
        d.append(weighted_eer(y[m_hi], s_hi[m_hi], w[m_hi]) - weighted_eer(y[m_lo], s_lo[m_lo], w[m_lo]))
    return round(point, 2), round(np.percentile(d, 2.5), 2), round(np.percentile(d, 97.5), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--nap-k", type=int, default=8)
    args = ap.parse_args()
    out = Path(args.out)

    rows = []
    for d, cfg in DATASETS.items():
        if not (out / d / "metadata.csv").exists():
            continue
        meta = pd.read_csv(out / d / "metadata.csv")
        for model in MODELS:
            if not (out / d / f"spk_{model}.npy").exists():
                continue
            p = build_pairs(meta, np.load(out / d / f"spk_{model}.npy"), MAX_NONTARGET, levels=cfg["levels"])
            y, s, a, b = p.target.values.astype(int), p.score.values, p.spk_a.values, p.spk_b.values
            mm = (~p.emo_match).values
            rows.append({"dataset": d, "model": model, "effect": "mismatch - same emotion",
                         **dict(zip(["delta_EER", "CI95_low", "CI95_high"],
                                    bootstrap_diff(a, b, y, s, mm, s, ~mm, args.n)))})
            hi, lo = neutral_vs_level(p, cfg["levels"][-1]).values, neutral_vs_level(p, cfg["levels"][0]).values
            rows.append({"dataset": d, "model": model,
                         "effect": f"neutral vs {cfg['levels'][-1]} - neutral vs {cfg['levels'][0]}",
                         **dict(zip(["delta_EER", "CI95_low", "CI95_high"],
                                    bootstrap_diff(a, b, y, s, hi, s, lo, args.n)))})

            cv = out / d / f"E6_cv_scores_{model}.npz"
            if cv.exists():
                z = np.load(cv)
                sa, sb = meta.speaker.values[z["i"]], meta.speaker.values[z["j"]]
                yy, mism = z["target"].astype(int), ~z["emo_match"]
                base, nap = z["centering"], z[f"emotion-NAP k={args.nap_k}"]
                for label, mask in [("mismatched pairs", mism), ("all pairs", np.ones_like(mism))]:
                    rows.append({"dataset": d, "model": model,
                                 "effect": f"NAP k={args.nap_k} benefit, {label} (centering - NAP)",
                                 **dict(zip(["delta_EER", "CI95_low", "CI95_high"],
                                            bootstrap_diff(sa, sb, yy, base, mask, nap, mask, args.n)))})
            print(pd.DataFrame(rows[-4:]).to_string(index=False), flush=True)

    df = pd.DataFrame(rows)
    (out / "combined" / "results").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "combined" / "results" / "bootstrap_ci.csv", index=False)
    print("\n", df.to_string(index=False))


if __name__ == "__main__":
    main()
