"""Nearest-grid lookup must be invariant under reciprocal lattice shifts."""

import numpy as np
import pytest

from QAssemble import Crystal


@pytest.mark.parametrize("shift", [
    [0, 0, 0],
    [1 - 1e-9, 0, 0],
    [-1 - 1e-9, 1 - 1e-9, 2 - 1e-9],
    [0.01, 0.01, 0.01],
])
def test_mapping_recovers_permuted_periodic_grid(minimal_crystal_input, shift):
    crystal = Crystal(cry={**minimal_crystal_input, "KGrid": [4, 3, 2]})
    permutation = np.random.default_rng(27).permutation(crystal.nk)
    crystal.MappingKpoint(crystal.kpoint[permutation] + shift)
    np.testing.assert_array_equal(crystal.mappingkp, np.argsort(permutation))
