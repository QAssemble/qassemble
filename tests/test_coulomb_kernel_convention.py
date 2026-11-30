"""Baseline for the automatic Coulomb kernels (JTH, Ohno-Yukawa).

Pins the real-space label convention of V_ij(R): the entry stored at lattice
label R must depend only on the minimum-image distance of the bond that the
hopping input uses for the same label, i.e. |tau_j + R - tau_i| (the graphene
fixture in conftest.py writes nearest-neighbour A-B hoppings at
R = (0,0), (-1,0), (0,-1)).  The label checks are independent of a0 and q0.
"""

import itertools

import numpy as np
import pytest

from QAssemble import Crystal
from QAssemble.BLatStc import V

A = 2.46
KGRID = [6, 6, 1]


def _graphene():
    return Crystal(cry={
        "RVec": [[A, 0.0, 0.0], [A / 2, A * np.sqrt(3) / 2, 0.0], [0.0, 0.0, 20.0]],
        "Basis": [[[1 / 3, 1 / 3, 0.0], 1], [[2 / 3, 2 / 3, 0.0], 1]],
        "CorF": "F",
        "NSpin": 1,
        "SOC": False,
        "NElec": 2,
        "KGrid": KGRID,
    })


def _vloc_option(U=8.0):
    return {
        "Parameter": "SlaterKanamori",
        "option": {
            1: {"l": 0, "value": [U, U, 0.0], "orbitals": [0]},
            2: {"l": 0, "value": [U, U, 0.0], "orbitals": [0]},
        },
    }


def _bond_length(crystal, i, j, R):
    """Minimum-image |tau_j + R - tau_i| in the KGrid supercell."""
    d = crystal.basisc[j] + R @ crystal.avec - crystal.basisc[i]
    return min(
        np.linalg.norm(d - np.array(n) @ crystal.svec)
        for n in itertools.product((-1, 0, 1), repeat=3)
    )


def _entries(crystal, v):
    """(bond length, V value) for every off-onsite entry of V.r."""
    norb = v.r.shape[0]
    vr = v.r[:, :, 0, 0, :].reshape((norb, norb, *KGRID), order="F")
    out = []
    for ind, (ix, iy, iz) in enumerate(crystal.rind.astype(int)):
        R = crystal.rvec[ind]
        for i, j in itertools.product(range(norb), range(norb)):
            if i == j and not R.any():
                continue  # onsite U comes from VLoc, not from the kernel
            out.append((_bond_length(crystal, i, j, R), vr[i, j, ix, iy, iz].real))
    return out


@pytest.mark.parametrize("kernel", ["jth", "ohnoyuka"])
def test_kernel_depends_only_on_hopping_bond_length(kernel):
    crystal = _graphene()
    v = V(crystal=crystal, orboption=_vloc_option(), **{kernel: True})
    entries = sorted(_entries(crystal, v))

    shells = {}
    for d, val in entries:
        shells.setdefault(round(d, 6), []).append(val)

    for d, vals in shells.items():
        assert np.ptp(vals) < 1e-10, f"{kernel}: bond {d:.4f} A has values {vals}"

    means = [np.mean(shells[d]) for d in sorted(shells)]
    assert np.all(np.diff(means) < 0), f"{kernel}: V not decreasing with distance"


@pytest.mark.parametrize("kernel", ["jth", "ohnoyuka"])
def test_nearest_neighbour_labels_match_hopping_fixture(kernel):
    crystal = _graphene()
    v = V(crystal=crystal, orboption=_vloc_option(), **{kernel: True})
    vr = v.r[:, :, 0, 0, :].reshape((2, 2, *KGRID), order="F")

    nn = [vr[0, 1, R[0], R[1], 0].real for R in ([0, 0], [-1, 0], [0, -1])]
    assert np.ptp(nn) < 1e-10, f"{kernel}: C3-equivalent A-B bonds differ {nn}"
    assert nn[0] == pytest.approx(vr[0, 1].real.max())


def test_jth_nearest_neighbour_uses_physical_coulomb_prefactor():
    crystal = _graphene()
    U = 8.0
    v = V(crystal=crystal, orboption=_vloc_option(U), jth=True)
    vr = v.r[:, :, 0, 0, :].reshape((2, 2, *KGRID), order="F")

    r = _bond_length(crystal, 0, 1, np.zeros(3))
    C = 14.39964  # e^2 / (4 pi epsilon_0), in eV angstrom
    expected = C / np.sqrt(r**2 + (C / U)**2)
    assert vr[0, 1, 0, 0, 0].real == pytest.approx(expected)


def test_ohno_yukawa_default_matches_explicit_q0():
    crystal = _graphene()
    default = V(crystal=crystal, orboption=_vloc_option(), ohnoyuka=True)
    explicit = V(crystal=crystal, orboption=_vloc_option(), ohnoyuka=True, q0=0.001)

    np.testing.assert_array_equal(default.r, explicit.r)
    np.testing.assert_array_equal(default.k, explicit.k)


@pytest.mark.parametrize("options, q0", [({}, 0.001), ({"q0": 0.1}, 0.1)])
def test_ohno_yukawa_nearest_neighbour_matches_screened_coulomb(options, q0):
    crystal = _graphene()
    U = 8.0
    v = V(crystal=crystal, orboption=_vloc_option(U), ohnoyuka=True, **options)
    vr = v.r[:, :, 0, 0, :].reshape((2, 2, *KGRID), order="F")

    r = _bond_length(crystal, 0, 1, np.zeros(3))
    C = 14.39964  # e^2 / (4 pi epsilon_0), in eV angstrom
    expected = C * np.exp(-q0 * r) / np.sqrt(r**2 + (C / U)**2)
    assert vr[0, 1, 0, 0, 0].real == pytest.approx(expected)
