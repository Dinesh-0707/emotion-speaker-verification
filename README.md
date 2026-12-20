# Emotional Mismatch and Intensity Degrade Neural Speaker Verification

Code, results and paper for:

> **Dinesh Navaneethan** (2026). *Emotional Mismatch and Intensity Degrade Neural Speaker
> Verification: A Cross-Corpus Study with Implications for Forensic Voice Comparison.*
> [Paper (PDF)](paper/paper.pdf)

**[Try the live demo](https://dinesh-0707.github.io/emotion-speaker-verification/)**: compare two voices with
ECAPA-TDNN running entirely in your browser, including emotional examples from the study.

Forensic voice comparison, banking voice biometrics and telecom fraud detection all compare
recordings that are rarely made in the same emotional state. This project measures how
emotional mismatch and emotional intensity affect three widely used speaker-embedding
models (ECAPA-TDNN, x-vector and WavLM-SV) on two acted emotional corpora, RAVDESS
(24 speakers) and CREMA-D (91 speakers). It also explains *why* performance drops and
tests what helps.

## Key findings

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

## Repository layout

```
experiments/        all code; experiments/README.md describes experiments E1–E12
demo/               React + ONNX Runtime Web demo deployed to GitHub Pages (demo/README.md)
dissertation-demo/  the original MSc dissertation demo (formerly the voice-comparison repo)
results/            CSV results per corpus (ravdess/, cremad/) and cross-corpus (combined/)
figures/            diagnostic figures for every experiment
paper/              LaTeX source, bibliography, figure script and compiled PDF
```

## Reproduce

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
