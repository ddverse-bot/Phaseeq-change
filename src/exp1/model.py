"""Log-mel front end and a small CNN-BiGRU frame-level detector."""
import numpy as np
import torch
from torch import nn
from common import SR, HOP

N_FFT, N_MELS = 256, 64


def mel_filterbank():
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = inv(np.linspace(mel(50), mel(SR / 2), N_MELS + 2))
    f = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    fb = [np.maximum(0, np.minimum((f - a) / (b - a), (c - f) / (c - b)))
          for a, b, c in zip(pts[:-2], pts[1:-1], pts[2:])]
    return torch.tensor(np.array(fb), dtype=torch.float32)


class Detector(nn.Module):
    """waveform [B, samples] -> logits [B, frames, (wheeze, crackle, inhale)]"""

    def __init__(self, width=32, hidden=128):
        super().__init__()
        self.register_buffer("fb", mel_filterbank())
        self.register_buffer("window", torch.hann_window(N_FFT))
        layers, c_in = [], 1
        for c in (width, width * 2, width * 2):
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.GroupNorm(8, c), nn.ReLU(),
                       nn.MaxPool2d((2, 1))]           # pool frequency only
            c_in = c
        self.cnn = nn.Sequential(*layers)
        self.rnn = nn.GRU(c_in * N_MELS // 8, hidden, 2, batch_first=True,
                          bidirectional=True, dropout=0.2)
        self.head = nn.Linear(2 * hidden, 3)

    def features(self, x):
        s = torch.stft(x, N_FFT, HOP, window=self.window, return_complex=True,
                       pad_mode="constant").abs() ** 2
        m = torch.log(self.fb @ s + 1e-6)
        return (m - m.mean((2,), keepdim=True)) / (m.std((2,), keepdim=True) + 1e-5)

    def forward(self, x):
        h = self.cnn(self.features(x).unsqueeze(1))       # [B, C, F, T]
        h = h.flatten(1, 2).transpose(1, 2)
        return self.head(self.rnn(h)[0])
