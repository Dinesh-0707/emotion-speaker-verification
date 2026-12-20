"""
Extracts a 192-dim speaker embedding for each selected clip using
SpeechBrain's pretrained ECAPA-TDNN model (speechbrain/spkrec-ecapa-voxceleb)
— the same model referenced (but never actually run, per the repo's
commented-out first attempt) in the original dissertation code.

Run once, offline. Output (embeddings.csv) is what the deployed Streamlit
app actually reads — the app itself does not depend on torch/speechbrain,
keeping it light enough to deploy for free.
"""
import csv
from pathlib import Path

import torch
from speechbrain.inference import EncoderClassifier

ROOT = Path(__file__).resolve().parent.parent
CLIPS_DIR = ROOT / "data" / "clips"
OUT_FILE = ROOT / "data" / "embeddings.csv"


def main():
    print("Loading speechbrain/spkrec-ecapa-voxceleb (first run downloads ~80MB)...")
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(ROOT / "data" / "pretrained_ecapa"),
    )

    clips = sorted(CLIPS_DIR.glob("*.flac"))
    if not clips:
        raise SystemExit(f"No clips found in {CLIPS_DIR} — run select_clips.py first.")

    rows = []
    for clip in clips:
        speaker_id, chapter_id, idx = clip.stem.split("_")
        signal = classifier.load_audio(str(clip))
        embedding = classifier.encode_batch(signal.unsqueeze(0)).squeeze().detach()
        rows.append({
            "file": clip.name,
            "speaker_id": speaker_id,
            "chapter_id": chapter_id,
            "embedding": ",".join(f"{v:.6f}" for v in embedding.tolist()),
        })
        print(f"{clip.name}: embedding dim {embedding.shape[0]}")

    with OUT_FILE.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "speaker_id", "chapter_id", "embedding"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} embeddings -> {OUT_FILE}")


if __name__ == "__main__":
    main()
