"""Tests: torchaudio NCCF divides by E1*E2 not sqrt(E1*E2), dropping pitch an octave."""
import math

from nccf import scores, picked_pitch, harmonic
from consequence import (decaying_is_octave_down, constant_is_correct,
                         nccf_argmax_both_normalizers)
from excerpt import (DOCSTRING_NORMALIZES_BY_SQRT_OF_ENERGY_PRODUCT,
                     CODE_DIVIDES_BY_ENERGY_PRODUCT_NOT_ITS_SQRT,
                     FAULT_ONLY_VISIBLE_ON_NON_STATIONARY_ENERGY)

SR, F0 = 16000, 200.0
PERIOD = round(SR / F0)


def test_model_decaying_drops_octave_only_under_square():
    sig = harmonic(SR, F0, 0.1, lambda t: math.exp(-6 * t))
    assert abs(picked_pitch(sig, SR, PERIOD, square_energy=True) - 100.0) < 1.0    # octave down
    assert abs(picked_pitch(sig, SR, PERIOD, square_energy=False) - 200.0) < 1.0   # docstring correct


def test_model_constant_energy_agrees():
    sig = harmonic(SR, F0, 0.1, lambda _t: 1.0)
    assert abs(picked_pitch(sig, SR, PERIOD, square_energy=True) - 200.0) < 1.0
    assert abs(picked_pitch(sig, SR, PERIOD, square_energy=False) - 200.0) < 1.0


def test_model_square_inflates_lower_energy_octave():
    # on the decaying signal the code normalizer scores the octave 2P above the period P
    sig = harmonic(SR, F0, 0.1, lambda t: math.exp(-6 * t))
    b = PERIOD * 3
    sq = scores(sig, b, PERIOD, PERIOD, square_energy=True)
    rt = scores(sig, b, PERIOD, PERIOD, square_energy=False)
    assert sq["2P"] > sq["P"]      # code: octave wins
    assert rt["P"] > rt["2P"]      # docstring: period wins


def test_real_decaying_octave_down():
    assert abs(decaying_is_octave_down() - 100.0) < 1.0


def test_real_constant_control_correct():
    assert abs(constant_is_correct() - 200.0) < 1.0


def test_real_nccf_argmax_isolates_normalizer():
    o = nccf_argmax_both_normalizers()
    assert abs(o["code_E1E2"] - 100.0) < 5.0        # code normalizer: octave down
    assert abs(o["docstring_sqrt"] - 200.0) < 1.0   # docstring normalizer: correct


def test_excerpt_flags():
    assert DOCSTRING_NORMALIZES_BY_SQRT_OF_ENERGY_PRODUCT is True
    assert CODE_DIVIDES_BY_ENERGY_PRODUCT_NOT_ITS_SQRT is True
    assert FAULT_ONLY_VISIBLE_ON_NON_STATIONARY_ENERGY is True


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\nall {len(fns)} tests passed")
