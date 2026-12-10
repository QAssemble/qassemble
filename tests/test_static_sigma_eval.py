from types import SimpleNamespace

import numpy as np

from QAssemble.FLatStc import _sigma_at_lowest_matsubara
from QAssemble.utility.DLR import DLR


def test_lowest_matsubara_preserves_complex_orbital_order():
    beta = 7.3
    dlr = DLR({"beta": beta, "cutoff": 10.0, "eps": 1e-14})
    residue = np.array([[1.0, 0.2 + 0.3j], [0.2 - 0.3j, 0.7]])
    pole = 0.37
    samples = residue[:, :, None, None, None] / (1j * dlr.omega - pole)
    sigmagwc = SimpleNamespace(kf=samples, dlr=dlr)

    actual = _sigma_at_lowest_matsubara(sigmagwc, None, beta)
    expected = (residue / (1j * np.pi / beta - pole))[:, :, None, None]

    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
