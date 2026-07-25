"""The NCCF normalization mechanism, shown on the true period lag versus its octave.

detect_pitch_frequency picks the lag that maximizes the NCCF. The two lags that compete for a
voiced signal are the true period P and its octave 2P. The NCCF score at a lag is the frame/window
inner product divided by a normalizer. The code's normalizer is E1 * E2; the docstring's is
sqrt(E1 * E2). Writing the code score as the docstring score divided by an extra sqrt(E1 * E2)
makes the fault exact: E1 is fixed across lags, so the code score is the docstring score scaled by
1 / sqrt(E2), and the code therefore inflates whichever lag has the lower-energy lagged window.

On a decaying signal the window two periods away (lag 2P) has less energy than the window one
period away (lag P), so the code inflates 2P above P and the pitch drops an octave; the docstring
normalizer keeps P on top. On a constant-energy signal E2(P) == E2(2P), the extra factor is the
same for both lags, and the two normalizers pick the same lag. This module compares the two lags
directly, so the crossover is exact without the rest of the pitch-tracking pipeline.
"""
from __future__ import annotations

import math


def _energy(sig, start, n):
    return sum(sig[start + k] ** 2 for k in range(n))


def _inner(sig, b, m, n):
    return sum(sig[b + k] * sig[b + m + k] for k in range(n))


def scores(sig, b, period, n, square_energy):
    """The NCCF score at the period lag and its octave, under one normalizer."""
    e1 = _energy(sig, b, n)
    out = {}
    for label, m in (("P", period), ("2P", 2 * period)):
        e2 = _energy(sig, b + m, n)
        num = _inner(sig, b, m, n)
        denom = (e1 * e2) if square_energy else math.sqrt(e1 * e2)
        out[label] = num / (1e-12 + denom)
    return out


def picked_pitch(sig, sample_rate, period, square_energy):
    """Pitch from the winning lag among {P, 2P}; ties and near-ties resolve to the shorter lag P."""
    n = period                                    # one full period per frame, so windows are phase-aligned
    b = period * 3
    s = scores(sig, b, period, n, square_energy)
    lag = 2 * period if s["2P"] > s["P"] * (1 + 1e-9) else period
    return sample_rate / lag


def harmonic(sample_rate, f0, dur, envelope):
    out = []
    for i in range(int(sample_rate * dur)):
        t = i / sample_rate
        base = sum(math.sin(2 * math.pi * f0 * k * t) / k for k in (1, 2, 3, 4, 5))
        out.append(base * envelope(t))
    return out


if __name__ == "__main__":
    sr, f0 = 16000, 200.0
    period = round(sr / f0)
    decaying = harmonic(sr, f0, 0.1, lambda t: math.exp(-6 * t))
    constant = harmonic(sr, f0, 0.1, lambda _t: 1.0)
    for name, sig in (("decaying", decaying), ("constant", constant)):
        sq = picked_pitch(sig, sr, period, square_energy=True)
        rt = picked_pitch(sig, sr, period, square_energy=False)
        print(f"{name}: code E1*E2 -> {sq:.1f} Hz, docstring sqrt(E1*E2) -> {rt:.1f} Hz")
