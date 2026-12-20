"""
Longitudinal Forensic Voice Comparison System — MSc dissertation, live demo.

Speaker verification via ECAPA-TDNN embeddings + cosine similarity, run
end-to-end on LibriSpeech audio and served through this Streamlit app so
the dissertation's core method is something you can actually try, not just
read about.

The app itself only needs pandas/numpy/streamlit at runtime: embeddings are
precomputed offline (src/extract_embeddings.py) so this deploys for free
without needing torch/speechbrain in the hosting environment.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

st.set_page_config(page_title="Voice Comparison", layout="wide", page_icon="🎙️")


@st.cache_data
def load_data():
    emb_df = pd.read_csv(DATA_DIR / "embeddings.csv")
    emb_df["embedding"] = emb_df["embedding"].apply(lambda s: np.array([float(x) for x in s.split(",")]))
    pairs_df = pd.read_csv(DATA_DIR / "similarity_pairs.csv")
    summary_df = pd.read_csv(DATA_DIR / "summary.csv").set_index("metric")["value"]
    return emb_df, pairs_df, summary_df


emb_df, pairs_df, summary = load_data()

st.title("Longitudinal Forensic Voice Comparison System")
st.caption(
    "MSc dissertation project — speaker embeddings via SpeechBrain's ECAPA-TDNN model "
    "(speechbrain/spkrec-ecapa-voxceleb), compared with cosine similarity to verify whether "
    "two audio clips are from the same speaker."
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Speakers", emb_df["speaker_id"].nunique())
col2.metric("Clips", len(emb_df))
col3.metric("Best threshold", f"{float(summary['best_threshold']):.3f}")
col4.metric("Accuracy at threshold", f"{float(summary['accuracy_at_best_threshold']) * 100:.1f}%")

st.subheader("Same-speaker vs. different-speaker similarity")
st.caption(
    "A working verification system needs separation between these two distributions — "
    "same-speaker pairs should score consistently higher than different-speaker pairs."
)
hist_data = pd.DataFrame({
    "Same speaker": pairs_df[pairs_df["same_speaker"]]["similarity"],
})
diff_data = pd.DataFrame({
    "Different speaker": pairs_df[~pairs_df["same_speaker"]]["similarity"],
})
bins = np.linspace(0, 1, 21)
same_hist, _ = np.histogram(hist_data["Same speaker"].dropna(), bins=bins)
diff_hist, _ = np.histogram(diff_data["Different speaker"].dropna(), bins=bins)
chart_df = pd.DataFrame({
    "similarity": [f"{b:.2f}" for b in bins[:-1]],
    "Same speaker": same_hist,
    "Different speaker": diff_hist,
}).set_index("similarity")
st.bar_chart(chart_df)

st.divider()
st.subheader("Try a comparison")

speakers = sorted(emb_df["speaker_id"].unique())
c1, c2 = st.columns(2)
with c1:
    spk_a = st.selectbox("Speaker A", speakers, key="spk_a")
    clips_a = emb_df[emb_df["speaker_id"] == spk_a]["file"].tolist()
    clip_a = st.selectbox("Clip A", clips_a, key="clip_a")
    st.audio(str(DATA_DIR / "clips" / clip_a))
with c2:
    spk_b = st.selectbox("Speaker B", speakers, index=min(1, len(speakers) - 1), key="spk_b")
    clips_b = emb_df[emb_df["speaker_id"] == spk_b]["file"].tolist()
    clip_b = st.selectbox("Clip B", clips_b, key="clip_b")
    st.audio(str(DATA_DIR / "clips" / clip_b))

emb_a = emb_df[emb_df["file"] == clip_a]["embedding"].iloc[0]
emb_b = emb_df[emb_df["file"] == clip_b]["embedding"].iloc[0]
similarity = float(np.dot(emb_a, emb_b) / (np.linalg.norm(emb_a) * np.linalg.norm(emb_b)))
threshold = float(summary["best_threshold"])
is_match = similarity > threshold

st.metric("Cosine similarity", f"{similarity:.4f}")
if is_match:
    st.success(f"Above threshold ({threshold:.3f}) — predicted **same speaker**.")
else:
    st.info(f"Below threshold ({threshold:.3f}) — predicted **different speakers**.")

if spk_a == spk_b and clip_a != clip_b:
    st.caption("Ground truth: these clips are actually the same speaker.")
elif spk_a != spk_b:
    st.caption("Ground truth: these clips are actually different speakers.")

with st.expander("About this dissertation project", expanded=True):
    st.markdown(
        "**What it is.** My MSc dissertation project: a system for forensic voice "
        "comparison — deciding whether two audio recordings were spoken by the same "
        "person, and, longitudinally, tracking how a speaker's voice changes over time.\n\n"
        "**What's used.**\n"
        "- **SpeechBrain's ECAPA-TDNN** (`spkrec-ecapa-voxceleb`) — a pretrained neural "
        "network that converts a raw audio clip into a 192-dimensional speaker embedding: "
        "a numeric fingerprint of *how someone's voice sounds*, independent of what "
        "they're saying.\n"
        "- **Cosine similarity** between two embeddings as the comparison metric — close "
        "to 1 means very similar voices, close to 0 means very different.\n"
        "- **Threshold selection** — sweeping possible cut-off scores to find the one "
        "that best separates same-speaker pairs from different-speaker pairs, the "
        "standard approach in speaker verification.\n"
        "- **LibriSpeech** as the audio source for this public demo — a dataset built "
        "specifically for speaker verification research, used here in place of "
        "individually-sourced recordings.\n\n"
        "**How it works, end to end.** Each audio clip goes through the embedding model "
        "once (`extract_embeddings.py`), producing one fingerprint per clip. Comparing "
        "any two clips is then just measuring the angle between their fingerprints "
        "(`compute_similarity.py`) — no re-processing of the raw audio needed. On this "
        "run: 98.2% verification accuracy across 276 pairwise comparisons, with same-speaker "
        "pairs averaging 0.70 cosine similarity against 0.10 for different-speaker pairs — "
        "a clean separation, which is what makes the threshold decision reliable. The "
        "threshold was tuned on these same pairs, so the accuracy is an upper bound."
    )
