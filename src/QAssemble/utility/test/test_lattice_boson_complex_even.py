from types import SimpleNamespace

import numpy as np
import pytest

from QAssemble.BLatDyn import BLatDyn
from QAssemble.utility.DLR import DLR


@pytest.fixture(scope="module")
def boson_bases():
    config = dict(beta=20.0, cutoff=8.0, eps=1e-14)
    unpaired = DLR(dict(config, symmetry=False))
    paired = DLR(dict(config, symmetry=True))
    assert not unpaired.dB.paired and paired.dB.paired
    return unpaired, paired


def _pole_data(dlr, complex_data):
    poles = np.array([0.13, 0.7])[:, None]
    coeff = np.array([
        [[[2, 1 + 1j], [1 - 1j, 3]], [[3, 2 + 2j], [2 - 2j, 4]]],
        [[[1, 0.25 + 0.25j], [0.25 - 0.25j, 2]], [[4, -0.5 - 0.5j], [-0.5 + 0.5j, 1]]],
    ])  # pole, k, orbital, orbital
    if not complex_data:
        coeff = coeff.real
    tau = dlr.tauB
    kernel_tau = (np.exp(-poles * tau) + np.exp(-poles * (dlr.beta - tau))) / (
        -np.expm1(-poles * dlr.beta)
    )
    # QAssemble's boson convention gives a positive Fourier transform for this kernel.
    kernel_nu = 2 * poles / (dlr.nu**2 + poles**2)
    return {
        grid: np.einsum("pkij,pn->ijkn", coeff, kernel)[:, :, None, None, :, :]
        for grid, kernel in (("tauB", kernel_tau), ("nu", kernel_nu))
    }


@pytest.mark.parametrize("method, source, target", [
    ("T2F", "tauB", "nu"),
    ("F2T", "nu", "tauB"),
])
@pytest.mark.parametrize("complex_data", [True, False], ids=["complex", "real"])
def test_lattice_boson_even_transform(boson_bases, method, source, target, complex_data):
    results = []
    for dlr in boson_bases:
        exact = _pole_data(dlr, complex_data)
        actual = getattr(BLatDyn, method)(SimpleNamespace(dlr=dlr), exact[source])
        expected = exact[target]
        nodes = getattr(dlr, target)
        i = np.unravel_index(np.argmax(np.abs(expected.imag)), expected.shape)
        np.testing.assert_allclose(
            actual, expected, atol=1e-10, rtol=0,
            err_msg=(f"paired={dlr.dB.paired}, X{i} at {target}={nodes[i[-1]]:.12g}: "
                     f"expected {expected[i]:.12g}, got {actual[i]:.12g}"),
        )
        results.append((nodes, actual))

    (unpaired_nodes, unpaired), (paired_nodes, paired) = results
    _, iu, ip = np.intersect1d(unpaired_nodes, paired_nodes, return_indices=True)
    if iu.size:
        np.testing.assert_allclose(unpaired[..., iu], paired[..., ip], atol=1e-10, rtol=0)
