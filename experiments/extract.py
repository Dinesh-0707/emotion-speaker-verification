"""Step 1: extract speaker embeddings (3 models) and emotion predictions for a dataset.

Usage: python extract.py <ravdess|cremad> <dataset_dir> [--out outputs]
Writes outputs/<dataset>/{metadata.csv, spk_<model>.npy, emotion_<model>.npy, ...}
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import transformers  # noqa: F401  (import before speechbrain; avoids a lazy-import bug on py3.9)
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification, WavLMForXVector
from speechbrain.inference.speaker import EncoderClassifier

from common import LISTERS, load_audio

SPEAKER_MODELS = {
    "ecapa": "speechbrain/spkrec-ecapa-voxceleb",     # ECAPA-TDNN, VoxCeleb 1+2 (the dissertation's model)
    "xvector": "speechbrain/spkrec-xvect-voxceleb",   # TDNN x-vector, VoxCeleb 1+2
    "wavlm": "microsoft/wavlm-base-plus-sv",          # self-supervised WavLM + x-vector head, VoxCeleb1
}
# The first emotion model is fine-tuned ON RAVDESS (likely what a web app would pick from
# Hugging Face), so its RAVDESS accuracy is optimistic. The second never saw RAVDESS or CREMA-D.
EMOTION_MODELS = {
    "w2v2_ravdess_ft": "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition",
    "w2v2_iemocap_superb": "superb/wav2vec2-base-superb-er",
}
LABEL_ALIASES = {"neu": "neutral", "hap": "happy", "ang": "angry", "sad": "sad",
                 "fear": "fearful", "surprise": "surprised", "disgusted": "disgust"}


def device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def progress(tag, i, n):
    if i % 500 == 0:
        print(f"  {tag} {i}/{n}", flush=True)


def extract_speechbrain(meta, out, key, repo):
    enc = EncoderClassifier.from_hparams(source=repo, savedir=str(out.parent / "models" / key),
                                         run_opts={"device": "cpu"})
    embs = []
    for i, f in enumerate(meta.file):
        with torch.no_grad():
            embs.append(enc.encode_batch(load_audio(f).unsqueeze(0)).squeeze().numpy())
        progress(key, i, len(meta))
    return np.stack(embs)


def extract_wavlm(meta, out, key, repo):
    dev = device()
    fe = AutoFeatureExtractor.from_pretrained(repo)
    model = WavLMForXVector.from_pretrained(repo).to(dev).eval()
    embs = []
    for i, f in enumerate(meta.file):
        x = fe(load_audio(f).numpy(), sampling_rate=16000, return_tensors="pt").to(dev)
        with torch.no_grad():
            embs.append(model(**x).embeddings.squeeze().cpu().numpy())
        progress(key, i, len(meta))
    return np.stack(embs)


class MeanPoolHeadClassifier(torch.nn.Module):
    """wav2vec2 + mean pooling + dense/tanh/output head.

    The ehcalabres checkpoint was trained with this custom head (weights named
    classifier.dense / classifier.output). Loading it with AutoModelForAudioClassification
    silently drops those weights and gives a randomly initialised classifier.
    """

    def __init__(self, repo):
        super().__init__()
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import Wav2Vec2Model
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(repo)
        self.config = self.wav2vec2.config
        h = self.config.hidden_size
        self.dense = torch.nn.Linear(h, h)
        self.output = torch.nn.Linear(h, self.config.num_labels)
        sd = load_file(hf_hub_download(repo, "model.safetensors"))
        self.dense.load_state_dict({"weight": sd["classifier.dense.weight"], "bias": sd["classifier.dense.bias"]})
        self.output.load_state_dict({"weight": sd["classifier.output.weight"], "bias": sd["classifier.output.bias"]})

    def forward(self, input_values, **_):
        pooled = self.wav2vec2(input_values).last_hidden_state.mean(dim=1)
        return type("Out", (), {"logits": self.output(torch.tanh(self.dense(pooled)))})


def extract_emotion(meta, out, key, repo):
    dev = device()
    fe = AutoFeatureExtractor.from_pretrained(repo)
    if key == "w2v2_ravdess_ft":
        model = MeanPoolHeadClassifier(repo).to(dev).eval()
    else:
        model = AutoModelForAudioClassification.from_pretrained(repo).to(dev).eval()
    labels = [LABEL_ALIASES.get(l.lower(), l.lower()) for l in
              (model.config.id2label[i] for i in range(model.config.num_labels))]
    probs = []
    for i, f in enumerate(meta.file):
        x = fe(load_audio(f).numpy(), sampling_rate=16000, return_tensors="pt").to(dev)
        with torch.no_grad():
            probs.append(model(**x).logits.softmax(-1).squeeze().cpu().numpy())
        progress(key, i, len(meta))
    np.save(out / f"emotion_{key}.npy", np.stack(probs))
    (out / f"emotion_{key}_labels.json").write_text(json.dumps(labels))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=list(LISTERS))
    ap.add_argument("data_dir")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--speaker-models", default=",".join(SPEAKER_MODELS))
    ap.add_argument("--emotion-models", default=",".join(EMOTION_MODELS))
    args = ap.parse_args()

    out = Path(args.out) / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    meta = LISTERS[args.dataset](args.data_dir)
    print(f"{args.dataset}: {len(meta)} files, {meta.speaker.nunique()} speakers", flush=True)
    meta.to_csv(out / "metadata.csv", index=False)

    for key in filter(None, args.speaker_models.split(",")):
        if (out / f"spk_{key}.npy").exists():
            continue
        fn = extract_wavlm if key == "wavlm" else extract_speechbrain
        np.save(out / f"spk_{key}.npy", fn(meta, out, key, SPEAKER_MODELS[key]))
    for key in filter(None, args.emotion_models.split(",")):
        if not (out / f"emotion_{key}.npy").exists():
            extract_emotion(meta, out, key, EMOTION_MODELS[key])


if __name__ == "__main__":
    main()
