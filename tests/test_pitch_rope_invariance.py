"""Unit tests of the Pitch-RoPE encoder: exact transposition invariance, rests, height/relation separation,
paired value rotation, polyphonic field shift invariance and the third-order chroma bispectrum."""

import math

import torch

from pitch_rope.encoder import (BISPEC_PAIRS, PairedValuePitchRoPEAttention, PitchRoPERelationalEncoder,
                                salience_field_features)

SMALL = dict(d_model=128, d_llm=256, num_layers=3, num_heads=4, time_pairs=4, chroma_helix_pairs=4, interval_pairs=8)


def test_exact_continuous_transposition_invariance():
    torch.manual_seed(42)
    enc = PitchRoPERelationalEncoder(d_in=16, **SMALL).eval()
    z = torch.randn(2, 24, 16)
    log2_f0 = torch.randn(2, 24) * 0.8
    voicing = torch.ones(2, 24)
    delta = 5.37 / 12.0  # non-integer microtonal transposition
    with torch.no_grad():
        rel, height = enc(z, log2_f0=log2_f0, voicing=voicing)
        rel_s, height_s = enc(z, log2_f0=log2_f0 + delta, voicing=voicing)
    assert (rel - rel_s).abs().max().item() < 1e-5
    assert (height - height_s).abs().max().item() > 1e-2, "the height stream must reflect the key shift"


def test_voiced_unvoiced_mixed_invariance():
    """Only voiced frames shift under a transposition; unvoiced frames hold arbitrary detector noise."""
    torch.manual_seed(99)
    enc = PitchRoPERelationalEncoder(d_in=16, **SMALL).eval()
    z = torch.randn(1, 12, 16)
    voicing = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.1, 0.0, 0.9, 1.0, 0.0, 0.95, 0.0, 0.0]])
    voiced = (voicing >= 0.5).float()
    f0_a = torch.tensor([[0.0, -3.2, 0.10, 0.25, 0.0, 1.7, 0.42, 0.50, -1.1, 0.33, 0.0, 0.0]])
    delta = -4.19 / 12.0
    f0_b = f0_a * (1.0 - voiced) + (f0_a + delta) * voiced + (1.0 - voiced) * 0.77
    with torch.no_grad():
        a = enc(z, log2_f0=f0_a, voicing=voicing)[0]
        b = enc(z, log2_f0=f0_b, voicing=voicing)[0]
    assert (a - b).abs().max().item() < 1e-5


def test_height_override_swaps_register_only():
    torch.manual_seed(11)
    enc = PitchRoPERelationalEncoder(d_in=8, d_model=64, d_llm=128, num_layers=2, num_heads=2, time_pairs=4,
                                     chroma_helix_pairs=4, interval_pairs=8).eval()
    z, voicing = torch.randn(1, 10, 8), torch.ones(1, 10)
    low = torch.linspace(-1.0, -0.5, 10).unsqueeze(0)
    high = low + 7.0 / 12.0
    with torch.no_grad():
        rel_low, h_low = enc(z, low, voicing)
        _, h_high = enc(z, high, voicing)
        rel_sw, h_sw = enc(z, low, voicing, height_override_log2_f0=high)
    assert (rel_low - rel_sw).abs().max().item() < 1e-6
    assert (h_high - h_sw).abs().max().item() < 1e-6
    assert (h_low - h_sw).abs().max().item() > 1e-2


def test_paired_value_rotation_survives_constant_input():
    """With constant frame content, the inverse rotation of the output keeps the pitch dependence."""
    torch.manual_seed(7)
    attn = PairedValuePitchRoPEAttention(d_model=64, num_heads=2, time_pairs=0, chroma_helix_pairs=4, interval_pairs=12).eval()
    x = torch.randn(1, 1, 64).expand(1, 16, 64).clone()
    rising, flat = torch.linspace(0.0, 1.0, 16).unsqueeze(0), torch.zeros(1, 16)
    with torch.no_grad():
        diff = (attn(x, rising) - attn(x, flat)).abs().max().item()
    assert diff > 1e-2


def _polyenc(**kw):
    return PitchRoPERelationalEncoder(d_in=16, salience_bins=96, salience_lags=24, time_keep_pairs=2, **SMALL, **kw).eval()


def test_poly_field_shift_invariance():
    """Shifting the whole salience field by k bins leaves the relational tokens unchanged, across rests too."""
    torch.manual_seed(5)
    F_bins, T = 96, 30
    enc = _polyenc()
    sal = torch.zeros(1, T, F_bins)
    for t in range(T):
        notes = torch.randperm(30)[: int(torch.randint(1, 5, (1,)))] + 25
        sal[0, t, notes] = torch.rand(len(notes)) + 0.5
        sal[0, t, 20:60] += 0.02 * torch.rand(40)
    voicing = torch.ones(1, T)
    voicing[0, 10:14] = 0.0
    sal[0, 10:14] = 0.0
    z = torch.randn(1, T, 16)
    f0 = torch.zeros(1, T)
    with torch.no_grad():
        a, _ = enc(z, log2_f0=f0, voicing=voicing, salience=sal)
        b, _ = enc(z, log2_f0=f0, voicing=voicing, salience=torch.roll(sal, shifts=7, dims=-1))
    assert (a - b).abs().max().item() < 1e-4


def _chord_field(frames, F_bins=96, base_bin=48, floor=0.05):
    bins = torch.arange(F_bins).float()
    s = torch.full((1, len(frames), F_bins), floor)
    for t, notes in enumerate(frames):
        for m in notes:
            s[0, t] += 0.95 * torch.exp(-0.5 * ((bins - (base_bin + 2 * m)) / 0.7) ** 2)
    return s.clamp(max=1.0)


def test_bispectrum_separates_mirror_chords_and_stays_shift_invariant():
    torch.manual_seed(11)
    F_bins, T = 96, 24
    phi = (12.0 + torch.arange(F_bins).float() * 0.5 - 69.0) / 12.0
    omegas = torch.tensor([2 * math.pi, 4 * math.pi])
    n = len(BISPEC_PAIRS)
    field = _chord_field([[0, 4, 7]] * 8 + [[0, 3, 6, 10]] * 8 + [[0, 2, 7, 16]] * 8, F_bins)
    v = torch.ones(1, T)
    fa = salience_field_features(field, phi, omegas, v, n_lags=24)[3]
    fb = salience_field_features(torch.flip(field, dims=[-1]), phi, omegas, v, n_lags=24)[3]
    ba, bb = fa[..., -(2 * n + 1):], fb[..., -(2 * n + 1):]
    assert (ba[..., :n] - bb[..., :n]).abs().max().item() < 1e-3, "Re B must be mirror-invariant"
    assert (ba[..., n:2 * n] + bb[..., n:2 * n]).abs().max().item() < 1e-3, "Im B must change sign under a mirror"
    assert (ba[..., -1] + bb[..., -1]).abs().max().item() < 1e-4, "skewness must change sign under a mirror"
    assert ba[..., n:2 * n].abs().max().item() > 0.05

    enc = _polyenc()
    z, f0 = torch.randn(1, T, 16), torch.zeros(1, T)

    def rel(frames, shift=0):
        with torch.no_grad():
            return enc(z, log2_f0=f0, voicing=v, salience=torch.roll(_chord_field(frames, F_bins), shifts=shift, dims=-1))[0]

    for a, b in (([0, 4, 7], [0, 3, 7]), ([0, 4, 7, 10], [0, 3, 6, 10]), ([0, 2, 7], [0, 5, 7])):
        assert (rel([a] * T) - rel([b] * T)).abs().max().item() > 1e-2, f"must separate the mirror {a} / {b}"
    frames = [[0, 4, 7]] * 6 + [[0, 3, 7, 10]] * 6 + [[2]] * 6 + [[0, 5, 7]] * 6
    assert (rel(frames) - rel(frames, shift=7)).abs().max().item() < 1e-4
