"""
Computes pairwise cosine similarity between every pair of extracted
embeddings, labels each pair same-speaker / different-speaker, and picks
a verification threshold by sweeping for the accuracy-maximizing cut point
— a simplified stand-in for the equal-error-rate (EER) analysis a real
forensic voice comparison system would report.
"""
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EMB_FILE = ROOT / "data" / "embeddings.csv"
OUT_PAIRS = ROOT / "data" / "similarity_pairs.csv"
OUT_SUMMARY = ROOT / "data" / "summary.csv"


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    rows = list(csv.DictReader(EMB_FILE.open()))
    for r in rows:
        r["embedding"] = np.array([float(x) for x in r["embedding"].split(",")])

    pairs = []
    for a, b in combinations(rows, 2):
        sim = cosine(a["embedding"], b["embedding"])
        same = a["speaker_id"] == b["speaker_id"]
        pairs.append({
            "file_a": a["file"], "file_b": b["file"],
            "speaker_a": a["speaker_id"], "speaker_b": b["speaker_id"],
            "similarity": round(sim, 4), "same_speaker": same,
        })

    with OUT_PAIRS.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file_a", "file_b", "speaker_a", "speaker_b", "similarity", "same_speaker"])
        writer.writeheader()
        writer.writerows(pairs)

    same_sims = np.array([p["similarity"] for p in pairs if p["same_speaker"]])
    diff_sims = np.array([p["similarity"] for p in pairs if not p["same_speaker"]])

    best_thresh, best_acc = 0.5, 0.0
    for t in np.arange(same_sims.min() if len(same_sims) else 0, diff_sims.max() if len(diff_sims) else 1, 0.01):
        correct = (same_sims > t).sum() + (diff_sims <= t).sum()
        acc = correct / (len(same_sims) + len(diff_sims))
        if acc > best_acc:
            best_acc, best_thresh = acc, t

    with OUT_SUMMARY.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["n_pairs", len(pairs)])
        writer.writerow(["n_same_speaker_pairs", len(same_sims)])
        writer.writerow(["n_diff_speaker_pairs", len(diff_sims)])
        writer.writerow(["mean_similarity_same_speaker", round(float(same_sims.mean()), 4)])
        writer.writerow(["mean_similarity_diff_speaker", round(float(diff_sims.mean()), 4)])
        writer.writerow(["best_threshold", round(float(best_thresh), 4)])
        writer.writerow(["accuracy_at_best_threshold", round(float(best_acc), 4)])

    print(f"Pairs: {len(pairs)} ({len(same_sims)} same-speaker, {len(diff_sims)} different-speaker)")
    print(f"Mean similarity — same speaker: {same_sims.mean():.4f} | different speaker: {diff_sims.mean():.4f}")
    print(f"Best threshold: {best_thresh:.4f} -> accuracy {best_acc:.4f}")
    print(f"\nWrote {OUT_PAIRS} and {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
