"""Shared helpers: dataset parsing, audio loading, pair building, and scoring metrics."""
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.functional as AF

TARGET_SR = 16000

# ---------------------------------------------------------------- datasets
# Every dataset is reduced to the same metadata columns:
#   file, speaker, gender, emotion, intensity, sentence

RAVDESS_EMOTIONS = {"01": "neutral", "02": "calm", "03": "happy", "04": "sad",
                    "05": "angry", "06": "fearful", "07": "disgust", "08": "surprised"}
CREMAD_EMOTIONS = {"NEU": "neutral", "HAP": "happy", "SAD": "sad",
                   "ANG": "angry", "FEA": "fearful", "DIS": "disgust"}
CREMAD_INTENSITY = {"LO": "low", "MD": "medium", "HI": "high", "XX": "unspecified"}

# Emotion order used in tables/figures, and intensity levels from weakest to strongest.
DATASETS = {
    "ravdess": {"emotions": list(RAVDESS_EMOTIONS.values()), "levels": ["normal", "strong"]},
    "cremad": {"emotions": list(CREMAD_EMOTIONS.values()), "levels": ["low", "medium", "high"]},
}


def list_ravdess(root):
    rows = []
    for f in sorted(Path(root).rglob("03-01-*.wav")):
        p = f.stem.split("-")  # modality-channel-emotion-intensity-statement-repetition-actor
        actor = int(p[6])
        rows.append({"file": str(f), "speaker": actor, "gender": "female" if actor % 2 == 0 else "male",
                     "emotion": RAVDESS_EMOTIONS[p[2]], "intensity": "normal" if p[3] == "01" else "strong",
                     "sentence": int(p[4])})
    return pd.DataFrame(rows)


def list_cremad(root):
    root = Path(root)
    demo = pd.read_csv(root / "VideoDemographics.csv").set_index("ActorID")
    rows = []
    for f in sorted((root / "AudioWAV").glob("*.wav")):
        if f.stat().st_size < 2000:  # a handful of CREMA-D files are empty/truncated
            continue
        spk, sent, emo, inten = f.stem.split("_")
        rows.append({"file": str(f), "speaker": int(spk), "gender": demo.loc[int(spk), "Sex"].lower(),
                     "emotion": CREMAD_EMOTIONS[emo], "intensity": CREMAD_INTENSITY[inten],
                     "sentence": sent})
    return pd.DataFrame(rows)


LISTERS = {"ravdess": list_ravdess, "cremad": list_cremad}


def load_audio(path, sr=TARGET_SR):
    wav, file_sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(wav.mean(axis=1))
    if file_sr != sr:
        wav = AF.resample(wav, file_sr, sr)
    return wav


def speaker_folds(meta, n_folds=4):
    """Speaker -> fold, balanced by gender (speakers alternate across folds within each gender)."""
    spk = meta.drop_duplicates("speaker").sort_values(["gender", "speaker"])
    rank = spk.groupby("gender").cumcount()
    return dict(zip(spk.speaker, rank % n_folds))


# ---------------------------------------------------------------- pairs

def l2norm(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def build_pairs(meta, emb, max_nontarget=None, seed=0, levels=None):
    """All same-speaker pairs plus all (or a uniform random sample of) different-speaker pairs."""
    emb = l2norm(emb)
    spk = meta.speaker.values
    ti, tj = [], []
    for s in np.unique(spk):
        idx = np.flatnonzero(spk == s)
        a, b = np.triu_indices(len(idx), k=1)
        ti.append(idx[a]); tj.append(idx[b])
    ti, tj = np.concatenate(ti), np.concatenate(tj)

    n = len(meta)
    n_nontarget = n * (n - 1) // 2 - len(ti)
    if max_nontarget is None or n_nontarget <= max_nontarget:
        i, j = np.triu_indices(n, k=1)
        keep = spk[i] != spk[j]
        ni, nj = i[keep], j[keep]
    else:
        rng = np.random.default_rng(seed)
        i, j = rng.integers(0, n, int(max_nontarget * 1.2)), rng.integers(0, n, int(max_nontarget * 1.2))
        keep = spk[i] != spk[j]
        ni, nj = np.minimum(i, j)[keep][:max_nontarget], np.maximum(i, j)[keep][:max_nontarget]

    i, j = np.r_[ti, ni], np.r_[tj, nj]
    score = np.einsum("ij,ij->i", emb[i], emb[j])
    m = meta.reset_index(drop=True)
    strongest = levels[-1] if levels else None
    pairs = pd.DataFrame({
        "i": i, "j": j, "score": score, "target": np.r_[np.ones(len(ti), bool), np.zeros(len(ni), bool)],
        "spk_a": spk[i], "spk_b": spk[j],
        "emo_a": m.emotion.values[i], "emo_b": m.emotion.values[j],
        "int_a": m.intensity.values[i], "int_b": m.intensity.values[j],
        "same_text": m.sentence.values[i] == m.sentence.values[j],
        "same_gender": m.gender.values[i] == m.gender.values[j],
    })
    pairs["emo_match"] = pairs.emo_a == pairs.emo_b
    pairs["has_neutral"] = (pairs.emo_a == "neutral") | (pairs.emo_b == "neutral")
    pairs["n_strong"] = (pairs.int_a == strongest).astype(int) + (pairs.int_b == strongest).astype(int)
    return pairs


def rescore(pairs, emb):
    emb = l2norm(emb)
    return pairs.assign(score=np.einsum("ij,ij->i", emb[pairs.i.values], emb[pairs.j.values]))


# ---------------------------------------------------------------- metrics

def _roc(target_scores, nontarget_scores, weights=None):
    from sklearn.metrics import roc_curve
    y = np.r_[np.ones(len(target_scores)), np.zeros(len(nontarget_scores))]
    s = np.r_[target_scores, nontarget_scores]
    fpr, tpr, thr = roc_curve(y, s, sample_weight=weights, drop_intermediate=True)
    return fpr, tpr, thr


def eer(target_scores, nontarget_scores):
    """Equal error rate (%) and the threshold where it occurs."""
    fpr, tpr, thr = _roc(target_scores, nontarget_scores)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return 100 * (fpr[i] + fnr[i]) / 2, thr[i]


def min_dcf(target_scores, nontarget_scores, p_target=0.01, c_miss=1, c_fa=1):
    fpr, tpr, _ = _roc(target_scores, nontarget_scores)
    dcf = c_miss * (1 - tpr) * p_target + c_fa * fpr * (1 - p_target)
    return dcf.min() / min(c_miss * p_target, c_fa * (1 - p_target))


def cllr(target_llr, nontarget_llr):
    """Log-likelihood-ratio cost (natural-log LLRs in, bits out)."""
    t = np.mean(np.logaddexp(0, -target_llr)) / np.log(2)
    n = np.mean(np.logaddexp(0, nontarget_llr)) / np.log(2)
    return 0.5 * (t + n)


def min_cllr(target_scores, nontarget_scores):
    """Cllr after optimal monotonic (PAV) calibration: the discrimination-only floor."""
    from sklearn.isotonic import IsotonicRegression
    y = np.r_[np.ones(len(target_scores)), np.zeros(len(nontarget_scores))]
    s = np.r_[target_scores, nontarget_scores]
    p = IsotonicRegression(y_min=1e-6, y_max=1 - 1e-6, out_of_bounds="clip").fit_transform(s, y)
    prior_logodds = np.log(len(target_scores) / len(nontarget_scores))
    llr = np.log(p / (1 - p)) - prior_logodds
    return cllr(llr[y == 1], llr[y == 0])


def pair_metrics(df):
    t, n = df.score[df.target].values, df.score[~df.target].values
    e, _ = eer(t, n)
    return {"EER_%": round(e, 2), "minDCF_0.01": round(min_dcf(t, n), 3),
            "n_target": len(t), "n_nontarget": len(n)}
