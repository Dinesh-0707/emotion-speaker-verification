# Longitudinal Forensic Voice Comparison System

MSc dissertation project: a system for forensic voice comparison — deciding
whether two audio recordings were spoken by the same person, and tracking
how a speaker's voice changes over time. This repo is the working,
demoable version, live at the Streamlit link in the portfolio.

**Result on this run**: 98.2% pairwise verification accuracy across 276
comparisons (36 same-speaker, 240 different-speaker), with a clear
separation between distributions — mean cosine similarity 0.70 for
same-speaker pairs vs. 0.10 for different-speaker pairs. The threshold was
chosen on these same 276 pairs, so treat the accuracy as an upper bound; a
held-out set of speakers would give an unbiased figure.

## What's used
- **SpeechBrain's ECAPA-TDNN** (`speechbrain/spkrec-ecapa-voxceleb`) — a
  pretrained neural network that converts a raw audio clip into a
  192-dimensional speaker embedding, a numeric fingerprint of how someone's
  voice sounds, independent of what they're saying.
- **Cosine similarity** between two embeddings as the comparison metric.
- **Threshold selection** by sweeping for the accuracy-maximizing cut point
  between same-speaker and different-speaker similarity scores — the
  standard approach in speaker verification.
- **LibriSpeech** ([openslr.org/12](https://www.openslr.org/12/)) as the
  audio source — a dataset built specifically for speaker verification
  research.

## How it works, end to end
1. `src/select_clips.py` — picks 6 speakers × 4 clips each from LibriSpeech
   dev-clean, spread across different chapters (LibriSpeech's closest
   analogue to different recording sessions).
2. `src/extract_embeddings.py` — runs each clip through the ECAPA-TDNN model
   once to get its 192-dim embedding. **Offline step only** — needs
   `requirements-extract.txt` (torch, torchaudio, speechbrain).
3. `src/compute_similarity.py` — pairwise cosine similarity across every
   pair of embeddings, labels same/different speaker, sweeps for the best
   verification threshold.
4. `src/app.py` — the Streamlit app. Reads the precomputed CSVs only — no
   torch/speechbrain needed at runtime, which is what keeps this
   deployable for free.

## Run it locally
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/app.py
```

## Reproduce the embeddings from scratch
```bash
pip install -r requirements-extract.txt
curl -o data/dev-clean.tar.gz https://www.openslr.org/resources/12/dev-clean.tar.gz
tar -xzf data/dev-clean.tar.gz -C data/
python src/select_clips.py
python src/extract_embeddings.py
python src/compute_similarity.py
```
