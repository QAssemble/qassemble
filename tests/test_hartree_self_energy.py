"""Hartree self-energy checks against explicit orbital contractions."""

import numpy as np

from QAssemble import Crystal
from QAssemble.FLatStc import SigH


def test_sigh_soc_sums_all_orbital_pairs(minimal_crystal_input, rng):
    norb = 2
    crystal = Crystal(cry={
        **minimal_crystal_input,
        "Basis": [[[0.0, 0.0, 0.0], norb]],
        "SOC": True,
    })
    vshape = (norb**2, norb**2, 1, 1, crystal.nk)
    occshape = (norb, norb, 1)
    v = rng.normal(size=vshape) + 1j * rng.normal(size=vshape)
    occ = rng.normal(size=occshape) + 1j * rng.normal(size=occshape)

    expected = np.empty((norb, norb, 1, crystal.nk), dtype=complex)
    for a, b in np.ndindex(norb, norb):
        expected[a, b, 0, :] = sum(
            v[a + norb * b, c + norb * d, 0, 0, 0] * occ[d, c, 0]
            for c, d in np.ndindex(norb, norb)
        )

    actual = SigH(crystal=crystal, occ=occ, v=v).k
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
