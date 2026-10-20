# Emotional mismatch in forensic speaker comparison: experiments

Companion experiments to the MSc dissertation *A Web-Based Forensic Voice Comparison System
to Compare, Store & Find Emotions* (D. Navaneethan, Aston University). They measure how
emotional state and intensity affect automatic speaker comparison. The tests cover two acted
emotional corpora and three speaker-embedding models, and evaluate an emotion-compensation
method (emotion-NAP).

## Data

| Dataset | Speakers | Files | Emotions | Intensity | Licence |
|---|---|---|---|---|---|
| RAVDESS (Livingstone & Russo, 2018) | 24 (12 F, 12 M) | 1,440 | 8 | normal, strong | CC BY-NC-SA 4.0 |
| CREMA-D (Cao et al., 2014) | 91 (43 F, 48 M) | 7,442 | 6 | low, medium, high (1 sentence only) | ODbL |

```bash
# RAVDESS speech
curl -L -o ravdess.zip "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
unzip ravdess.zip -d ravdess
# CREMA-D: clone with git-lfs, or fetch AudioWAV/*.wav and VideoDemographics.csv from
# https://github.com/CheyneyComputerScience/CREMA-D
```

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
sh run_all.sh .venv/bin/python ravdess/ cremad/
```

The full run takes about 1.5–2 hours on an Apple-silicon laptop. Steps:

| Script | Does |
|---|---|
| `extract.py <dataset> <dir>` | Speaker embeddings (ECAPA, x-vector, WavLM) and emotion-model posteriors |
| `evaluate.py <dataset>` | E1–E5 and E7 for one dataset |
| `nap.py` | E6: emotion compensation, within-dataset CV and cross-corpus |
| `bootstrap.py` | Speaker-level bootstrap 95% CIs for the headline effects |
| `acoustics.py <dataset>` | Per-utterance F0 level/spread, energy, speech duration, spectral centroid |
| `backends.py` | E10: AS-norm score normalisation |
| `analysis.py` | E8 mechanism regression, E8b score shifts, E9 emotion probing, E11 gender |
| `quality_calibration.py --model <m>` | E12: label-free acoustic quality-measure calibration, within and across corpora |

Results are written to `outputs/<dataset>/results`, `outputs/<dataset>/figures` and `outputs/combined/`.

## Experiments

| ID | Question |
|----|----------|
| E1 | Baseline speaker verification with cosine scoring (EER, minDCF, DET) |
| E2 | EER for every emotion pair (heatmap), and same-emotion vs mismatched pairs |
| E3 | Neutral reference vs an emotional probe, for each intensity level |
| E4 | Accuracy of two emotion classifiers |
| E5 | Logistic-regression calibration to LLRs, with speaker-disjoint 4-fold CV: plain, emotion-aware with true labels, and emotion-aware with predicted labels |
| E6 | Emotion-NAP vs centering and WCCN baselines: within-dataset CV, and cross-corpus RAVDESS↔CREMA-D |
| E7 | The mismatch effect in each speaker model |
| E8 | Mechanism: how much of the effect the acoustic differences (F0, energy, duration, centroid) carry; score shifts for target vs non-target trials |
| E9 | How much emotion is linearly or non-linearly decodable from each speaker embedding |
| E10 | AS-norm (top-200 cohort) within and across corpora |
| E11 | Mismatch effect for female and male speakers |
| E12 | Calibration with acoustic quality measures vs emotion labels, with bootstrap CIs on the Cllr gain |

## Models

- Speaker models (none was trained on RAVDESS or CREMA-D):
  - `speechbrain/spkrec-ecapa-voxceleb`: ECAPA-TDNN, the model used in the dissertation's system
  - `speechbrain/spkrec-xvect-voxceleb`: TDNN x-vector
  - `microsoft/wavlm-base-plus-sv`: self-supervised WavLM with an x-vector head
- Emotion models:
  - `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition` is fine-tuned on RAVDESS, so its RAVDESS accuracy is optimistic. It uses a custom mean-pool head that `AutoModelForAudioClassification` silently drops (the classifier ends up random), so `extract.py` loads that head manually.
  - `superb/wav2vec2-base-superb-er` is trained on IEMOCAP with 4 classes and never saw either corpus.

## Notes and caveats

- "Target" means same speaker. RAVDESS scores all C(1440, 2) pairs. CREMA-D scores every target pair plus a uniform random sample of 1M non-target pairs (seed 0).
- Both corpora are acted, studio-quality speech, so absolute EERs are not comparable to casework. The relative effects (mismatch, intensity) are the findings.
- The neutral-vs-neutral cell in RAVDESS has only 144 target pairs.
- E5 and E6 cross-validation use only pairs whose two speakers are in the same fold, with folds balanced by gender. Their EERs are on that subset.
- The NAP dimension for the bootstrap (k = 8) was fixed from the RAVDESS/ECAPA CV curve before the CIs were computed. All k values are reported in `E6_emotion_compensation.csv`.
