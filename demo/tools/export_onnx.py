"""Export SpeechBrain ECAPA-TDNN (spkrec-ecapa-voxceleb) to ONNX for in-browser use.

The ONNX graph takes a mono 16 kHz waveform [1, T] and returns the 192-dim speaker
embedding [1, 192]. Feature extraction (STFT -> 80 log-mel filterbanks -> per-utterance
mean subtraction) is included in the graph. The STFT is written as a 1-D convolution
with a windowed DFT basis so it exports with standard ONNX operators.

Usage: python export_onnx.py <speechbrain_model_dir> <out.onnx> <test.wav>
"""
import sys

import numpy as np
import soundfile as sf
import torch
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.processing.features import spectral_magnitude


class ConvSTFT(torch.nn.Module):
    def __init__(self, stft):
        super().__init__()
        n_fft, hop = stft.n_fft, stft.hop_length
        win = stft.window.detach().float()
        if win.numel() < n_fft:  # centre-pad the window as torch.stft does
            left = (n_fft - win.numel()) // 2
            win = torch.nn.functional.pad(win, (left, n_fft - win.numel() - left))
        k = torch.arange(n_fft // 2 + 1).float()[:, None]
        n = torch.arange(n_fft).float()[None, :]
        ang = 2 * np.pi * k * n / n_fft
        self.register_buffer("re", (torch.cos(ang) * win)[:, None, :])
        self.register_buffer("im", (-torch.sin(ang) * win)[:, None, :])
        self.n_fft, self.hop = n_fft, hop

    def forward(self, wav):  # [B, T] -> [B, frames, bins, 2]
        x = torch.nn.functional.pad(wav[:, None, :], (self.n_fft // 2, self.n_fft // 2))
        re = torch.nn.functional.conv1d(x, self.re, stride=self.hop)
        im = torch.nn.functional.conv1d(x, self.im, stride=self.hop)
        return torch.stack([re, im], dim=-1).transpose(1, 2)


class EcapaOnnx(torch.nn.Module):
    def __init__(self, enc):
        super().__init__()
        feats = enc.mods.compute_features
        self.stft = ConvSTFT(feats.compute_STFT)
        self.fbanks = feats.compute_fbanks
        self.model = enc.mods.embedding_model

    def forward(self, wav):
        mag = spectral_magnitude(self.stft(wav))
        f = self.fbanks(mag)
        f = f - f.mean(dim=1, keepdim=True)  # sentence-level mean normalisation
        return self.model(f).squeeze(1)


def main(model_dir, out, test_wav):
    enc = EncoderClassifier.from_hparams(source=model_dir, savedir=model_dir, run_opts={"device": "cpu"})
    enc.eval()
    m = EcapaOnnx(enc).eval()
    wav, sr = sf.read(test_wav, dtype="float32")
    assert sr == 16000
    x = torch.from_numpy(wav if wav.ndim == 1 else wav.mean(1))[None]
    with torch.no_grad():
        ref = enc.encode_batch(x).squeeze(1)
        ours = m(x)
        stft_ref = enc.mods.compute_features.compute_STFT(x)
        print("STFT max abs diff:", float((stft_ref - m.stft(x)).abs().max()))
        print("embedding cosine vs SpeechBrain:", float(torch.nn.functional.cosine_similarity(ref, ours)))
    torch.onnx.export(m, (x,), out, input_names=["wav"], output_names=["embedding"],
                      dynamic_axes={"wav": {1: "samples"}}, opset_version=17, dynamo=False)
    print("saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
