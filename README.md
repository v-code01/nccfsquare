# nccfsquare

torchaudio's `detect_pitch_frequency` finds the pitch by maximizing a normalized cross-correlation
(NCCF) over lags. The NCCF at a lag is the frame/window inner product divided by a normalizer. The
`_compute_nccf` docstring defines that normalizer as the square root of the product of the two
window energies, but the code divides by the product itself, without the square root. The extra
factor over-normalizes every lag by `sqrt(E1 * E2)`, and because the lagged-window energy shrinks
at longer lags on any amplitude-varying signal, the maximizer slides to the octave-below lag. On
ordinary non-stationary speech the estimated pitch is silently half the true value: a 200 Hz signal
with a decaying envelope is reported as 100 Hz.

## The code

`torchaudio`, `src/torchaudio/functional/functional.py`, `_compute_nccf`, 2.11.0 and current `main`
(identical):

```python
# docstring (lines 1019-1024 on main):
#   phi_i(m) = sum_{n} w(n) w(m+n) / sqrt( E(b_i) * E(m+b_i) ),   E(j) = sum_n w^2(n)

# body (lines 1050-1052 on main):
output_frames = (
    (frame * lagged).sum(-1)
    / (EPSILON + torch.linalg.vector_norm(s1, ord=2, dim=-1)).pow(2)
    / (EPSILON + torch.linalg.vector_norm(s2, ord=2, dim=-1)).pow(2)
)
```

`vector_norm(s, ord=2)` is `sqrt(E)`, so `.pow(2)` is `E`, and dividing by both gives `E1 * E2`,
not `sqrt(E1 * E2)`. The two `.pow(2)` are the extra squaring the docstring does not call for. The
code score at lag `m` is the docstring score divided by an extra `sqrt(E1 * E2(m))`; `E1` is fixed
across lags, so the code inflates whichever lag has the lower-energy lagged window. On a decaying
signal that is the longer lag, the octave below.

## What it does

Driving the real `detect_pitch_frequency` on a 200 Hz voiced signal (fp64):

```
real detect_pitch_frequency (true f0 = 200 Hz):
  decaying envelope : 100.0 Hz   <- octave down, silent
  constant control  : 200.0 Hz
internal NCCF argmax on the decaying signal:
  code E1*E2        : 99.4 Hz
  docstring sqrt    : 200.0 Hz
```

The decaying envelope, a stand-in for ordinary non-stationary speech, is reported an octave low with
no warning. The constant-energy control returns the true pitch and isolates the fault: when the
lagged-window energy does not vary with lag the extra factor is the same for every lag and the two
normalizers pick the same maximizer, which is why torchaudio's stationary pure-tone unit tests never
catch it. Searching the internal NCCF over lags under each normalizer confirms the denominator is
the sole cause: the code's `E1 * E2` lands on the octave, the docstring's `sqrt(E1 * E2)` lands on
the true pitch.

## Scope

The trigger is automatic on essentially all real audio: any voiced signal whose amplitude varies
over the analysis window, which is every natural utterance. The consequence is a silent octave error
in the public `detect_pitch_frequency` on default arguments, not a crash. The fix is to divide once
by `sqrt(E1 * E2)`, that is, drop the two `.pow(2)` (or divide by `vector_norm(s1) * vector_norm(s2)`
once), matching the docstring.

## Layout

- `excerpt.py`: the docstring definition and the code denominator quoted with the flags that name
  the fault (BSD-2).
- `nccf.py`: the lag score under both normalizers on the true period and its octave, so the octave
  crossover on a decaying signal and the agreement on a constant one are exact without the rest of
  the pitch tracker.
- `consequence.py`: the real `detect_pitch_frequency` on a decaying and a constant signal, and the
  internal NCCF argmax under both normalizers.
- `test_nccfsquare.py`: the model drops an octave only under the squared normalizer, agrees on
  constant energy, and scores the octave above the period on a decaying signal; the real
  `detect_pitch_frequency` is octave-down on the decaying signal and correct on the control; and the
  real NCCF argmax isolates the normalizer.

## Reproduce

```
python nccf.py
python consequence.py
python test_nccfsquare.py
```

The denominator is quoted from current `main`; the pitches are produced by the real library. The fix
is to normalize by `sqrt(E1 * E2)` as the docstring defines, so the NCCF maximizer is the true
period rather than its octave.
