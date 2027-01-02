"""Unit invariance of ordinary full-rank Pulay mixing."""

import numpy as np
import pytest

from QAssemble.utility.Mixing import Mixing


SCALES = [1, 2**20, 2**26, 2**30]


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("reverse", [False, True])
def test_full_rank_pulay_is_invariant_to_common_scale(scale, reverse):
    mixer = Mixing(npulay=5)
    zero = np.zeros(2)
    histories = [np.array([scale, 0.0]), np.array([0.0, 2 * scale])]
    if reverse:
        histories.reverse()
    mixer(1, 0.5, zero, zero)
    mixer(2, 0.5, histories[0], zero)
    result = mixer(3, 0.5, histories[1], zero)

    # The two residuals are orthogonal with squared lengths s² and 4s².
    # Minimizing c² + 4(1-c)² gives c=4/5, then mix=1/2 gives (2/5,1/5).
    np.testing.assert_allclose(
        result / scale, np.array([2 / 5, 1 / 5]), rtol=1e-12, atol=1e-12
    )


def test_first_call_resets_history_and_returns_a_copy():
    mixer = Mixing()
    old = np.array([0.0, 0.0])
    mixer(2, 0.5, np.array([1.0, 0.0]), old)
    mixer(3, 0.5, np.array([0.0, 2.0]), old)
    new = np.array([2.0, 3.0])
    result = mixer(1, 0.5, new, old)
    np.testing.assert_array_equal(result, new)
    assert not np.shares_memory(result, new)
    # The first call following the reset has only one stored residual.
    np.testing.assert_array_equal(mixer(2, 0.5, np.array([4.0, 2.0]), old), [2.0, 1.0])


def test_one_history_uses_linear_mixing():
    mixer = Mixing()
    np.testing.assert_array_equal(
        mixer(2, 0.5, np.array([3.0, 5.0]), np.array([1.0, 1.0])), [2.0, 3.0]
    )


def test_exactly_singular_history_uses_latest_linear_mix():
    mixer = Mixing()
    mixer(2, 0.5, np.array([1.0, 0.0]), np.array([0.0, 0.0]))
    result = mixer(3, 0.5, np.array([3.0, 4.0]), np.array([2.0, 4.0]))
    np.testing.assert_array_equal(result, [2.5, 4.0])


@pytest.mark.parametrize("scale", SCALES)
def test_explicit_linear_mixing_is_unchanged(scale):
    mixer = Mixing(method="linear")
    old = np.array([2.0, -4.0]) * scale
    new = np.array([4.0, 0.0]) * scale
    np.testing.assert_array_equal(mixer(2, 0.5, new, old) / scale, [3.0, -2.0])
