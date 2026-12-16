"""Polyphonic pitch front end: a frozen, shift-equivariant salience head on a harmonic CQT.

The head reads a harmonic constant-Q transform (24 bins per octave, ten harmonic channels plus a periodicity channel)
with convolutions along log-frequency only, so a transposition of the input moves the output by the same number of
bins. It outputs one independent sigmoid per pitch bin (a salience field with a peak at every sounding note, 10 ms
frames) and an "any note sounding" voicing. The fields are pooled to the encoder's 25 Hz and stored with the data;
they are the input of the polyphonic relational stream and of the monophonic read-out of the dominant peak.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .synth import midi_to_hz

SR, HOP, BPO = 16000, 160, 24  # sample rate, 10 ms hop, bins per octave
TRAIN_MIDI = (43.0, 79.0)
FLOOR = math.log(1e-4)  # log-magnitude of silence

# Configuration of the released head: harmonic channels 0.5 ... 16, replicate padding, envelope augmentation,
# z-scored input, shift-invariant voicing statistics, periodicity (autocorrelation) channel.
HEAD_CONFIG = dict(fmin_midi=12.0, n_out=192, harmonics=[0.5, 1, 2, 3, 4, 5, 6, 8, 12, 16], padding="replicate", env_p=0.5,
                   filter_scale=0.5, voice_feats="invariant", norm="zscore", acf=True, poly=True)


class ToeplitzLinear(nn.Module):
    """1D convolution along the log-frequency axis (exact shift equivariance away from the edges)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_bins: int = 25, padding_mode: str = "zeros") -> None:
        super().__init__()
        if kernel_bins % 2 == 0:
            raise ValueError("kernel_bins must be odd to preserve exact bin center alignment.")
        self.conv = nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_bins,
                              padding=kernel_bins // 2, padding_mode=padding_mode, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class ACFChannel(nn.Module):
    """Periodicity salience on the same log-frequency axis: normalised (unbiased) autocorrelation of a 4096-sample
    frame, read at lag = SR / f for every bin frequency f."""

    def __init__(self, fmin_midi: float, n_out: int, win: int = 4096):
        super().__init__()
        f = midi_to_hz(fmin_midi) * 2.0 ** (np.arange(n_out) / BPO)
        lag = np.clip(SR / f, 1.0, win // 2 - 2)
        self.register_buffer("lag", torch.tensor(lag, dtype=torch.float32), persistent=False)
        self.register_buffer("valid", torch.tensor(SR / f <= win // 2 - 2), persistent=False)
        self.win = win

    @torch.no_grad()
    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        """wave [B, N] -> [B, 1, F, T] in [-1, 1], frame j centred at j * 10 ms."""
        W = self.win
        x = F.pad(wave, (W // 2, W // 2))
        fr = x.unfold(-1, W, HOP)  # [B, T, W]
        fr = fr - fr.mean(-1, keepdim=True)
        spec = torch.fft.rfft(fr, n=2 * W)
        r = torch.fft.irfft(spec.abs() ** 2, n=2 * W)[..., : W // 2]
        r = r / (W - torch.arange(W // 2, device=r.device)).float()  # unbiased
        r = r / r[..., :1].clamp(min=1e-12)
        lo = self.lag.floor().long()
        frac = self.lag - lo
        s = r[..., lo] * (1 - frac) + r[..., lo + 1] * frac  # [B, T, F]
        s = torch.where(self.valid, s, torch.zeros_like(s))
        return s.clamp(-1, 1).permute(0, 2, 1)[:, None]


class HCQT(nn.Module):
    def __init__(self, fmin_midi: float, n_out: int, harmonics: Sequence[float], filter_scale: float, acf: bool = False):
        super().__init__()
        self.acf = ACFChannel(fmin_midi, n_out) if acf else None
        import librosa

        fmin = midi_to_hz(fmin_midi)
        n_base = int(math.floor(BPO * math.log2(0.48 * SR / fmin)))
        freqs = librosa.cqt_frequencies(n_bins=n_base, fmin=fmin, bins_per_octave=BPO)
        filt, _ = librosa.filters.wavelet(freqs=freqs, sr=SR, filter_scale=filter_scale, norm=1, pad_fft=False)
        w = np.concatenate([filt.real, filt.imag], 0).astype(np.float32)[:, None, :]
        self.register_buffer("w", torch.from_numpy(w), persistent=False)
        self.n_base, self.n_out = n_base, n_out
        self.offsets = [int(round(BPO * math.log2(h))) for h in harmonics]

    @torch.no_grad()
    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        """wave [B, N] -> log-magnitude HCQT [B, H, F, T], frame j centred at j * 10 ms."""
        L = self.w.shape[-1]
        y = F.conv1d(F.pad(wave[:, None], (L // 2, L // 2)), self.w, stride=HOP)
        logmag = torch.log(torch.sqrt(y[:, : self.n_base] ** 2 + y[:, self.n_base:] ** 2 + 1e-12) + 1e-4)
        lo = -min(0, min(self.offsets))
        hi = self.n_out + max(self.offsets)
        full = F.pad(logmag, (0, 0, lo, max(0, hi - self.n_base)), value=FLOOR)  # silence floor outside the range
        h = torch.stack([full[:, lo + o: lo + o + self.n_out] for o in self.offsets], 1)
        if self.acf is not None:
            a = self.acf(wave)
            T = min(h.shape[-1], a.shape[-1])
            h = torch.cat([h[..., :T], a[..., :T]], 1)  # last channel = periodicity (not log-magnitude)
        return h


class SalienceHead(nn.Module):
    """Shift-equivariant pitch logits [B, T, F] and a shift-invariant voicing logit [B, T] from an HCQT [B, H, F, T].

    The last ``n_extra`` input channels (the periodicity channel) are appended after z-scoring the harmonic channels.
    Voicing uses only statistics of the equivariant logits (peak, logsumexp, entropy, peak-to-mean) and the frame's
    peak level, which do not change under a shift."""

    def __init__(self, n_harm: int, padding: str, ch: int = 64, n_extra: int = 0):
        super().__init__()
        self.n_extra = n_extra
        cin = n_harm + n_extra
        self.net = nn.Sequential(ToeplitzLinear(cin, ch, 25, padding), nn.GELU(), ToeplitzLinear(ch, ch, 25, padding), nn.GELU(),
                                 ToeplitzLinear(ch, ch, 25, padding), nn.GELU(), ToeplitzLinear(ch, 1, 13, padding))
        self.voice = nn.Sequential(nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, hcqt: torch.Tensor):
        B, H, Fb, T = hcqt.shape
        x = hcqt.permute(0, 3, 1, 2).reshape(B * T, H, Fb)
        extra = x[:, H - self.n_extra:] if self.n_extra else None
        x = x[:, : H - self.n_extra] if self.n_extra else x
        mu = x.mean((1, 2), keepdim=True)
        sd = x.std((1, 2), keepdim=True).clamp(min=1e-3)
        xn = (x - mu) / sd
        if extra is not None:
            xn = torch.cat([xn, extra * 2.0], 1)
        mu = x.amax((1, 2), keepdim=True)  # level = frame peak (shift-invariant)
        logits = self.net(xn).squeeze(1)
        lp = logits.log_softmax(-1)
        ent = -(lp.exp() * lp).sum(-1, keepdim=True)
        mx = logits.max(-1, keepdim=True).values
        vfeat = torch.cat([mx, torch.logsumexp(logits, -1, keepdim=True), ent, mx - logits.mean(-1, keepdim=True),
                           mu.view(-1, 1)], -1)
        return logits.view(B, T, Fb), self.voice(vfeat).view(B, T)


def build(cfg: Dict, device: str):
    acf = cfg.get("acf", False)
    hcqt = HCQT(cfg["fmin_midi"], cfg["n_out"], cfg["harmonics"], cfg["filter_scale"], acf=acf).to(device)
    head = SalienceHead(len(cfg["harmonics"]), cfg["padding"], n_extra=1 if acf else 0).to(device)
    return hcqt, head


class PolyTracker:
    """Frame salience (10 ms) in [0, 1] per pitch bin, plus 'any note' confidence."""

    def __init__(self, ckpt: str, device: str):
        state = torch.load(ckpt, map_location=device)
        self.cfg = state["config"]
        self.hcqt, self.head = build(self.cfg, device)
        self.head.load_state_dict(state["head"])
        self.head.eval()
        self.device = device

    @torch.no_grad()
    def salience(self, waves: np.ndarray, chunk: int = 64):
        ss, cs = [], []
        for s in range(0, waves.shape[0], chunk):
            x = torch.from_numpy(np.ascontiguousarray(waves[s:s + chunk])).to(self.device)
            logits, v = self.head(self.hcqt(x))
            ss.append(torch.sigmoid(logits).cpu().numpy())
            cs.append(torch.sigmoid(v).cpu().numpy())
        return np.concatenate(ss), np.concatenate(cs)


def pool25(sal10: np.ndarray, conf10: np.ndarray, T: int):
    """10 ms salience [T10, F] and confidence [T10] -> 25 Hz (mean of 4 frames), padded or cut to T frames."""
    need = 4 * T
    if sal10.shape[0] < need:
        sal10 = np.pad(sal10, ((0, need - sal10.shape[0]), (0, 0)))
        conf10 = np.pad(conf10, (0, need - conf10.shape[0]))
    return sal10[:need].reshape(T, 4, -1).mean(1), conf10[:need].reshape(T, 4).mean(1)


def salience_features(poly: PolyTracker, waves: List[np.ndarray], n_tokens) -> dict:
    """Per clip: the 25 Hz salience field (float16 tensor [T, 192]) and the 'any note' voicing [T]."""
    maxlen = max(len(w) for w in waves)
    sal10, conf10 = poly.salience(np.stack([np.pad(w, (0, maxlen - len(w))) for w in waves]))
    out = {"sal": [], "voiced_p": []}
    for j, T in enumerate(n_tokens):
        s25, c25 = pool25(sal10[j], conf10[j], int(T))
        out["sal"].append(torch.from_numpy(s25.astype(np.float16)))
        out["voiced_p"].append(torch.from_numpy((c25 > 0.5).astype(np.float32)))
    return out
