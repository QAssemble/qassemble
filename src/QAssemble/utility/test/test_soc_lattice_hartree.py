from types import SimpleNamespace

import numpy as np
import pytest

from QAssemble.FLatStc import SigH


@pytest.mark.parametrize(("soc", "factor"), [(True, 1), (False, 2)])
def test_lattice_hartree_sums_both_occupied_orbitals(soc, factor):
    pairs = [(0, 0), (1, 0), (0, 1), (1, 1)]
    crystal = SimpleNamespace(
        find=range(2),
        bind=range(len(pairs)),
        ns=1,
        soc=soc,
        kpoint=np.zeros((1, 3)),
        BAtomOrb=lambda index: (0, pairs[index]),
        FIndex=lambda atom_orb: atom_orb[1],
    )
    hartree = SigH.__new__(SigH)
    hartree.crystal = crystal
    hartree.occ = np.diag([0.25, 0.5])[..., None]
    hartree.vbare = np.zeros((4, 4, 1, 1, 1))
    hartree.vbare[np.ix_([0, 3], [0, 3], [0], [0], [0])] = (
        np.array([[4.0, 2.0], [2.0, 6.0]])[..., None, None, None]
    )
    hartree.K2R = lambda value: value

    hartree.Cal()

    # Both occupied diagonal pairs contribute to each Hartree diagonal.
    expected = factor * np.diag([4 * 0.25 + 2 * 0.5, 2 * 0.25 + 6 * 0.5])
    np.testing.assert_array_equal(hartree.k, expected[..., None, None])
