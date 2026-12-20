# In-browser speaker verification demo

Live: https://dinesh-0707.github.io/emotion-speaker-verification/

A React app that compares two voice recordings with the SpeechBrain ECAPA-TDNN model
(`speechbrain/spkrec-ecapa-voxceleb`), running entirely in the browser with ONNX Runtime
Web. No audio is uploaded anywhere. Visitors can pick RAVDESS sample clips, upload a file or
record from the microphone.

## How the model was prepared

1. `tools/export_onnx.py` exports ECAPA-TDNN to ONNX **including feature extraction**
   (STFT written as a 1-D convolution, 80 log-mel filterbanks, per-utterance mean
   normalisation). Its embeddings match SpeechBrain's `encode_batch` (cosine 0.9999999).
2. `tools/shrink_weights.py` stores the weights as float16 and casts them back to float32
   at load time, halving the download to 42 MB while computing in float32.
3. `npm run test:model -- <model.onnx> <refdir>` (`tools/check_model.mjs`) checks the
   exported model against SpeechBrain reference embeddings in Node.

In the browser, the example pairs reproduce SpeechBrain's scores to three decimal places.

The decision threshold (0.258) is the equal-error-rate point of raw ECAPA-TDNN cosine
scores on all RAVDESS trials (EER 8.7%), from the study in this repository.

## Run locally

```bash
npm install
npm run dev
```

## Deploy

`sh deploy.sh` builds the site and publishes `dist/` to the `gh-pages` branch, which
GitHub Pages serves.

## Credits

Model: SpeechBrain `spkrec-ecapa-voxceleb` (Apache 2.0). Sample clips: RAVDESS,
Livingstone & Russo (2018), CC BY-NC-SA 4.0, resampled to 16 kHz.
