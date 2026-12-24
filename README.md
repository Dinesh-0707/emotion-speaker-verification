![Emotion and Speaker Verification: How emotional mismatch and intensity degrade neural speaker verification](docs/assets/banner.svg)

# Emotion and Speaker Verification

**How emotional mismatch and intensity degrade neural speaker verification**

![Python](https://img.shields.io/badge/Python-0D1B2E?style=flat-square&logo=python&logoColor=22D3EE) ![PyTorch](https://img.shields.io/badge/PyTorch-0D1B2E?style=flat-square&logo=pytorch&logoColor=22D3EE) ![ECAPA-TDNN](https://img.shields.io/badge/ECAPA--TDNN-0D1B2E?style=flat-square) ![WavLM](https://img.shields.io/badge/WavLM-0D1B2E?style=flat-square) ![React](https://img.shields.io/badge/React-0D1B2E?style=flat-square&logo=react&logoColor=22D3EE)

**[Try the live demo](https://dinesh-0707.github.io/emotion-speaker-verification/)** · **[Read the paper (PDF)](paper/paper.pdf)** · [Experiments](experiments/README.md)

> **Independent research** building on my MSc dissertation. The paper has not been peer reviewed. It uses acted speech and is not a forensic tool.

| At a glance |  |
|---|---|
| **What it is** | A cross-corpus study of how emotion affects three speaker-embedding models. |
| **Why it matters** | Voice comparisons rarely involve recordings made in the same emotional state. |
| **Skills shown** | Research design, speech modelling, bootstrap evaluation, calibration, reproducible experiments. |
| **What was achieved** | ECAPA-TDNN error rose from 4.9% to 8.8% (RAVDESS) and 9.4% to 13.4% (CREMA-D) under emotion mismatch; the effect was significant for all three models. |

## Project overview

**Paper:** *Emotional Mismatch and Intensity Degrade Neural Speaker Verification: A Cross-Corpus Study with Implications for Forensic Voice Comparison* (D. Navaneethan, 2026). This repository holds the code, results and paper. The browser demo compares two voices with ECAPA-TDNN running locally.

## Research problem

Forensic voice comparison, voice biometrics and telecom fraud detection compare recordings that may differ in emotion. If emotion lowers same-speaker scores, genuine speakers can be wrongly rejected. The study supports decisions about when a comparison score needs caution or recalibration.

## Objectives

- Measure the effect of emotional mismatch and intensity on verification error.
- Test whether it holds across models and corpora.
- Examine which acoustic differences are associated with it.
- Test whether back-ends or calibration reduce it.

## Methodology

ECAPA-TDNN, x-vector and WavLM-SV embeddings are evaluated on two acted corpora, RAVDESS (24 speakers) and CREMA-D (91 speakers), with speaker-level bootstrap confidence intervals, acoustic analysis, score back-ends and calibration. Experiments E1–E12 are described in [experiments/README.md](experiments/README.md).

## Workflow

```mermaid
flowchart TD
  A[RAVDESS and CREMA-D audio] --> B[Speaker embeddings and emotion posteriors]
  B --> C[Verification trials by emotion and intensity]
  C --> D[EER, Cllr and bootstrap intervals]
  D --> E[Mechanism, back-end and calibration experiments]
  E --> F[Results, figures and paper]
```

## Technology stack

| Layer | Implemented with |
|---|---|
| Speaker models | ECAPA-TDNN, x-vector, WavLM-SV |
| Analysis | Python experiment scripts, bootstrap, calibration |
| Demo | React, ONNX Runtime Web, GitHub Pages |
| Paper | LaTeX |

## Key findings and results

| | RAVDESS | CREMA-D |
|---|---|---|
| ECAPA-TDNN EER: same emotion → mismatched emotion | 4.9% → 8.8% | 9.4% → 13.4% |
| Neutral reference vs probe at weakest → strongest intensity | 4.1% → 11.6% | 11.9% → 20.4% |
| Mismatch effect significant (speaker-level bootstrap 95% CI) | 3 of 3 models | 3 of 3 models |
| Share of the effect accounted for by acoustic differences (ECAPA-TDNN) | 35.5% | 24.0% |
| C<sub>llr</sub>: score only → + oracle emotion labels → **+ label-free acoustic quality measures** | 0.292 → 0.275 → **0.247** | 0.444 → 0.432 → **0.432** |
| Emotion-classifier accuracy (RAVDESS-tuned wav2vec2) | 92.3% (its training corpus) | 49.4% (unseen speakers) |

- **Mechanism.** Mismatch mainly lowers *same-speaker* scores, so the dominant risk is
  false rejection. Differences in vocal energy and F0 level are the acoustic differences most
  strongly associated with it.
- **Back-ends.** AS-norm leaves the emotion gap unchanged. Emotion attribute projection and
  WCCN help within a corpus but do not transfer across corpora.
- **Label-free calibration.** Using acoustic differences as quality measures in calibration
  (in the spirit of Mandasari et al., 2013) matches or beats oracle emotion labels and gives
  significant C<sub>llr</sub> gains for every model when calibrated on matched conditions.
- **Pitfall.** Loading `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition` with
  `AutoModelForAudioClassification` silently replaces its classifier head with random
  weights. `experiments/extract.py` loads it correctly.

![EER by intensity, RAVDESS](figures/ravdess/E3_intensity.png)

## Relevance

**Demonstrated (on acted speech):** emotion mismatch measurably raises error, mainly through lower same-speaker scores.

**Potential application:** practitioners could treat emotional mismatch as a reason for caution. The results do not establish performance on natural or forensic recordings.

## Repository structure

```
experiments/        all code; experiments/README.md describes experiments E1–E12
demo/               React + ONNX Runtime Web demo deployed to GitHub Pages (demo/README.md)
dissertation-demo/  the original MSc dissertation demo (formerly the voice-comparison repo)
results/            CSV results per corpus (ravdess/, cremad/) and cross-corpus (combined/)
figures/            diagnostic figures for every experiment
paper/              LaTeX source, bibliography, figure script and compiled PDF
```

## Getting started

```bash
python3 -m venv .venv
.venv/bin/pip install -r experiments/requirements.txt
sh experiments/run_all.sh .venv/bin/python /path/to/ravdess /path/to/cremad
```

See `experiments/README.md` for dataset downloads. The full pipeline takes about two
hours on an Apple-silicon laptop and needs no GPU.

## Data

The datasets are **not** redistributed here, except nine short RAVDESS clips (resampled to
16 kHz) used as demo examples under RAVDESS's CC BY-NC-SA 4.0 licence. Obtain the full data from their original sources and
follow their licences:
[RAVDESS](https://zenodo.org/records/1188976) (CC BY-NC-SA 4.0) and
[CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) (ODbL).

## Limitations

- Both corpora are acted, studio-quality and short; natural emotion may differ.
- Calibration and compensation learned on one corpus transferred poorly to the other.
- Not peer reviewed, and not validated for casework.
- The older [dissertation demo](dissertation-demo/) is kept for reference; its accuracy figure used a threshold chosen on the test pairs.

## Skills demonstrated

- Experimental design and cross-corpus validation.
- Speech embedding models and verification metrics.
- Statistical uncertainty and honest reporting of non-transfer.
- Reproducible research and in-browser model deployment.

## Citation

```bibtex
@misc{navaneethan2026emotional,
  author = {Navaneethan, Dinesh},
  title  = {Emotional Mismatch and Intensity Degrade Neural Speaker Verification:
            A Cross-Corpus Study with Implications for Forensic Voice Comparison},
  year   = {2026}
}
```

GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff).

## Licence

Code is licensed under MIT (see [`LICENSE`](LICENSE)). The paper text and figures are
licensed under CC BY 4.0.

## Author

**Dinesh Navaneethan**<br>
MSc Artificial Intelligence with Business Strategy — Aston University

[Portfolio](https://dinesh-0707.github.io/portfolio/) · [LinkedIn](https://www.linkedin.com/in/dineshnavaneethan/)
