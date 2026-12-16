from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from QAssemble.BLocDyn import WImp
from QAssemble.utility.Dyson import Dyson


class _DLR:
    def __init__(self):
        self.nu = np.asarray([0.0, 1.0])

    def MatsubaraDLR2UniformGrid(self, value, sign=1):
        assert sign == 1
        return np.asfortranarray(np.asarray(value) + 10.0)

    def BatchBF2T(self, value):
        return 2.0 * np.asarray(value)


def _projector(norb):
    return SimpleNamespace(
        bprojector={"1": np.eye(norb)[None, ...]},
        equiv={"1": np.eye(norb, dtype=int)},
    )


def test_wimp_builds_screened_interaction_from_chi(tmp_path):
    utilde = np.asarray([[[[[2.0, 3.0]]]]], dtype=np.complex128)
    chi = np.asarray([[[[[0.1, -0.2]]]]], dtype=np.complex128)
    obj = WImp(
        crystal=SimpleNamespace(ns=1),
        dlr=_DLR(),
        projector=_projector(1),
        key="1",
        utilde=utilde,
        chi=chi,
        hdf5file=str(tmp_path / "calc.h5"),
        group="edmft",
        iteration=2,
    )

    expected = utilde - utilde * chi * utilde
    np.testing.assert_allclose(obj.f, expected)
    np.testing.assert_allclose(obj.f_uniform, expected + 10.0)
    np.testing.assert_allclose(obj.t, 2.0 * expected)

    obj.Save("wimp")
    with h5py.File(tmp_path / "calc.h5", "r") as handle:
        np.testing.assert_allclose(handle["edmft/WImp/wimp.2.1"][:], expected)
        np.testing.assert_allclose(
            handle["edmft/WImp/wimp.2.1_uniform"][:], expected + 10.0
        )


@pytest.mark.parametrize("ns", [1, 2])
def test_wimp_noncommuting_blocks_and_dyson_identity(ns):
    u_blocks = np.array([
        [[2, 0.4j], [-0.4j, 1.5]],
        [[1.3, 0.3], [0.3, 2.1]],
    ])
    chi_blocks = np.array([
        [[0.10, 0.02], [0.02, 0.16]],
        [[0.12, -0.04j], [0.04j, 0.08]],
    ])
    if ns == 2:
        u_blocks = np.stack([np.kron(u, [[1, 0.2], [0.2, 0.7]]) for u in u_blocks])
        chi_blocks = np.stack([np.kron(chi, [[0.6, 0], [0, 1]]) for chi in chi_blocks])
    assert np.all(np.max(np.abs(u_blocks @ chi_blocks - chi_blocks @ u_blocks), axis=(1, 2)) > 1e-3)

    def local_layout(blocks):
        return np.stack([block.reshape(2, ns, 2, ns).transpose(0, 2, 1, 3) for block in blocks], axis=-1)

    u, chi = local_layout(u_blocks), local_layout(chi_blocks)
    obj = WImp(crystal=SimpleNamespace(ns=ns), dlr=_DLR(), projector=_projector(2), key="1", utilde=u, chi=chi)
    expected = local_layout(u_blocks - u_blocks @ chi_blocks @ u_blocks)
    np.testing.assert_allclose(obj.f, expected, rtol=0, atol=1e-14)

    p_blocks = -np.linalg.solve(np.eye(2 * ns) - chi_blocks @ u_blocks, chi_blocks)
    np.testing.assert_allclose(Dyson.BLocDyn(u, local_layout(p_blocks)), obj.f, rtol=0, atol=1e-12)
