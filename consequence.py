"""The consequence, shown through the real torchaudio detect_pitch_frequency.

A voiced signal at 200 Hz is estimated two ways: with a decaying amplitude envelope (a stand-in for
ordinary non-stationary speech) and with a constant envelope. The public detect_pitch_frequency
returns half the true pitch on the decaying signal and the true pitch on the constant one. The
octave error is silent: no warning, a plausible number. Driving the internal NCCF on the decaying
signal under the two normalizers isolates the fault to the denominator. This module drives the real
library so the numbers are its own output.
"""
from __future__ import annotations

import math

import torch
import torchaudio.functional as F

torch.set_default_dtype(torch.float64)

_SR = 16000
_F0 = 200.0


def _harmonic(envelope, dur=0.5):
    t = torch.arange(int(_SR * dur), dtype=torch.float64) / _SR
    base = sum(torch.sin(2 * math.pi * _F0 * k * t) / k for k in (1, 2, 3, 4, 5))
    return base * envelope(t)


def real_detect_pitch(envelope):
    """Median pitch from the real detect_pitch_frequency over the signal's frames."""
    sig = _harmonic(envelope)
    freq = F.detect_pitch_frequency(sig.unsqueeze(0), _SR)
    return float(freq.squeeze().median())


def decaying_is_octave_down():
    """Non-stationary energy: detect_pitch_frequency returns 100 Hz for a 200 Hz signal."""
    return real_detect_pitch(lambda t: torch.exp(-6 * t))


def constant_is_correct():
    """Constant energy base case: detect_pitch_frequency returns the true 200 Hz."""
    return real_detect_pitch(lambda t: torch.ones_like(t))


def nccf_argmax_both_normalizers():
    """Search the internal NCCF over lags on the decaying signal under both normalizers."""
    sig = _harmonic(lambda t: torch.exp(-6 * t))
    n = int(_SR / (_F0 * 1.6))
    hi = int(math.ceil(_SR / 85))                  # freq_low default
    b = n * 3
    s1 = sig[b:b + n]
    e1 = (s1 ** 2).sum()
    out = {}
    for square in (True, False):
        best, best_lag = torch.tensor(-1e18, dtype=torch.float64), 0
        for m in range(int(_SR / _F0 / 2), hi):
            s2 = sig[b + m:b + m + n]
            if len(s2) < n:
                break
            e2 = (s2 ** 2).sum()
            denom = (e1 * e2) if square else torch.sqrt(e1 * e2)
            val = (s1 * s2).sum() / (1e-12 + denom)
            if val > best:
                best, best_lag = val, m
        out["code_E1E2" if square else "docstring_sqrt"] = _SR / best_lag if best_lag else 0.0
    return out


if __name__ == "__main__":
    print(f"real detect_pitch_frequency (true f0 = 200 Hz):")
    print(f"  decaying envelope : {decaying_is_octave_down():.1f} Hz   <- octave down, silent")
    print(f"  constant control  : {constant_is_correct():.1f} Hz")
    o = nccf_argmax_both_normalizers()
    print("internal NCCF argmax on the decaying signal:")
    print(f"  code E1*E2        : {o['code_E1E2']:.1f} Hz")
    print(f"  docstring sqrt    : {o['docstring_sqrt']:.1f} Hz")
