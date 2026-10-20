"""Step 5a: per-utterance acoustic descriptors used to explain the emotion effect (E8).

For each file: median F0 and robust F0 spread (semitones re 100 Hz, YIN on active-speech frames),
mean energy of active frames (dBFS), active-speech duration (s), and mean spectral centroid
(log Hz, a coarse voice-quality / vocal-effort proxy).

Usage: python acoustics.py <ravdess|cremad> [--out outputs]
"""
import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from common import load_audio

HOP = 160  # 10 ms at 16 kHz


def describe(path):
    y = load_audio(path).numpy()
    rms = librosa.feature.rms(y=y, frame_length=400, hop_length=HOP)[0]
    db = 20 * np.log10(rms + 1e-8)
    active = db > db.max() - 35  # frames within 35 dB of the loudest frame
    f0 = librosa.yin(y, fmin=60, fmax=600, sr=16000, frame_length=1024, hop_length=HOP)
    n = min(len(f0), len(active))
    f0, active, db = f0[:n], active[:n], db[:n]
    st = 12 * np.log2(f0[active] / 100.0)
    cent = librosa.feature.spectral_centroid(y=y, sr=16000, n_fft=512, hop_length=HOP)[0][:n]
    return {
        "f0_median_st": float(np.median(st)) if len(st) else np.nan,
        "f0_sd_st": float(np.subtract(*np.percentile(st, [75, 25])) / 1.349) if len(st) else np.nan,  # robust SD (IQR)
        "energy_db": float(db[active].mean()),
        "speech_dur_s": float(active.sum() * HOP / 16000),
        "log_centroid": float(np.log(cent[active].mean())),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    out = Path(args.out) / args.dataset
    meta = pd.read_csv(out / "metadata.csv")
    rows = []
    for i, f in enumerate(meta.file):
        rows.append(describe(f))
        if i % 1000 == 0:
            print(f"  {args.dataset} acoustics {i}/{len(meta)}", flush=True)
    pd.DataFrame(rows).to_csv(out / "acoustics.csv", index=False)


if __name__ == "__main__":
    main()
