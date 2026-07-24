"""The NCCF definition and its implementation, quoted from torchaudio, with the naming flags.

torchaudio 2.11.0 and current main are identical here:
`src/torchaudio/functional/functional.py`, `_compute_nccf`, which backs the public
`detect_pitch_frequency`.

The docstring defines the normalized cross-correlation with a square-root of the product of the
two window energies. The code divides by the two energies directly (each vector 2-norm squared),
which is the product without the square root, so it over-normalizes every lag by an extra
`sqrt(E1 * E2)`. Because the lagged-window energy varies with lag on any amplitude-varying signal,
this moves the argmax to a longer lag and the estimated pitch drops an octave.
"""
from __future__ import annotations

# _compute_nccf docstring (BSD-2), the NCCF definition (lines 1019-1024 on main):
#     \phi_i(m) = \frac{\sum_{n=b_i}^{b_i+N-1} w(n) w(m+n)}{\sqrt{E(b_i) E(m+b_i)}}
#     E(j) is the energy \sum_{n=j}^{j+N-1} w^2(n).
DOCSTRING_NORMALIZES_BY_SQRT_OF_ENERGY_PRODUCT = True

# _compute_nccf body (lines 1050-1052 on main): s1 is the fixed frame, s2 the lagged window.
#     output_frames = (
#         (frame * lagged).sum(-1)
#         / (EPSILON + torch.linalg.vector_norm(s1, ord=2, dim=-1)).pow(2)
#         / (EPSILON + torch.linalg.vector_norm(s2, ord=2, dim=-1)).pow(2)
#     )
# vector_norm(s, ord=2) == sqrt(E), so .pow(2) == E; dividing by both gives E1 * E2, not
# sqrt(E1 * E2). The two .pow(2) are the extra squaring the docstring does not call for.
CODE_DIVIDES_BY_ENERGY_PRODUCT_NOT_ITS_SQRT = True

# The two normalizations coincide only when the lagged-window energy E2 does not vary with lag,
# i.e. a stationary (constant-amplitude) signal. Real voiced speech is amplitude-varying, so the
# denominators disagree and the buggy one favours longer, lower-energy lags: the octave below.
FAULT_ONLY_VISIBLE_ON_NON_STATIONARY_ENERGY = True

# Consequence: detect_pitch_frequency returns the octave-down pitch (silently, no warning) on any
# amplitude-varying signal; the fix is to divide once by sqrt(E1 * E2) (drop the two .pow(2)).
OCTAVE_DOWN_PITCH_ON_AMPLITUDE_VARYING_AUDIO = True
