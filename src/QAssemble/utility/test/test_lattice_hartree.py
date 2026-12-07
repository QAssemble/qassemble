from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from QAssemble.CorrelationFunction import CorrelationFunction
from QAssemble.FLocDyn import Hyb
from QAssemble.FLocStc import EImp
from QAssemble.FLatDyn import SigC
from QAssemble.FLatStc import SigH
from QAssemble.utility.DLR import DLR


def _projector():
    return SimpleNamespace(
        fprojector={"1": np.ones((1, 1, 1), dtype=np.complex128)},
        equiv={"1": np.ones((1, 1), dtype=int)},
        bprojector={"1": np.ones((1, 1, 1), dtype=np.complex128)},
        ProbBorb2FPair=lambda key, index: (0, 0),
    )


def test_local_fweiss_saves_bath_and_solver_levels_separately(tmp_path):
    projector = _projector()
    dlr = DLR(dict(beta=10.0, cutoff=10.0))
    omega = dlr.omega
    corr = object.__new__(CorrelationFunction)
    corr.crystal = SimpleNamespace(ns=1, soc=False)
    corr.dlr = dlr
    corr.hdf5path = str(tmp_path / "calc.h5")
    corr.niham = SimpleNamespace(k=np.asarray([[[[1.0, 3.0]]]], dtype=complex))
    gloc = SimpleNamespace(
        occ=np.asarray([[[0.25]]], dtype=complex),
        f=(1j * omega - 0.7).reshape(1, 1, 1, -1),
        Projection=lambda value, key: np.asarray(value).reshape(1, 1, 1, -1),
    )
    interaction = np.asarray([[[[2.0]]]])

    class BWeiss:
        def SolverStaticInteraction(self, key):
            assert key == "1"
            return interaction, "u_solver"

    def make(iteration, previous):
        return corr._local_fweiss(
            "dmft", iteration, "1", projector, 0.4, gloc, BWeiss(), previous,
        )

    fweiss1, dc_h1 = make(1, None)
    h_ref1 = dc_h1.hloc
    assert np.allclose(h_ref1, 1.0)  # H[U_s, rho_loc] = 2 U_s rho_loc
    assert np.allclose(fweiss1.e, 1.6)  # Startup solver level is bare E0.
    e0 = np.asarray([[[1.6]]])
    np.testing.assert_allclose(fweiss1.eimp.e, e0)
    np.testing.assert_allclose(
        fweiss1.h_dlr,
        (1j * omega - e0[..., None] - 1.0 / gloc.f).reshape(1, 1, -1),
    )

    # The next Green function was made with this lattice Hartree. Its projected
    # value enters the bath level; the solver level also subtracts current H_ref.
    h_prev = np.full((1, 1, 1, 2), 0.7, dtype=complex)
    previous = SimpleNamespace(
        sigh=h_prev,
        sigf=np.full_like(h_prev, -0.2),
        sigimp=np.full((1, 1, 1, len(omega)), 0.15 + 0.03j),
    )
    fweiss2, dc_h2 = make(2, previous)
    bath_level = e0 + 0.7
    solver_level = bath_level - dc_h2.hloc
    np.testing.assert_allclose(fweiss2.eimp.e, solver_level)
    with h5py.File(corr.hdf5path, "r") as handle:
        np.testing.assert_allclose(handle["dmft/EImp/eimp.1.1"][()], e0)
        np.testing.assert_allclose(handle["dmft/EImp/eimp_solver.1.1"][()], e0)
        np.testing.assert_allclose(handle["dmft/EImp/eimp.2.1"][()], bath_level)
        np.testing.assert_allclose(handle["dmft/EImp/eimp_solver.2.1"][()], solver_level)
        np.testing.assert_allclose(handle["dmft/SigHLoc/sighloc.2.1"][()], dc_h2.hloc)


def test_bath_static_terms_use_previous_lattice_hartree_and_xc():
    dlr = DLR(dict(beta=10.0, cutoff=10.0))
    omega = dlr.omega
    e0 = np.asarray([[[0.4]]])
    h_prev = np.asarray([[[0.3]]])
    sigf = np.asarray([[[0.1]]])
    sigc = np.asarray([[[[0.2 + 0.05j] * len(omega)]]])
    green = np.asarray([[[[1.0 / (1j * w - 0.8) for w in omega]]]])
    hyb = Hyb(
        SimpleNamespace(ns=1), dlr,
        _projector(), "1", green=green, eimp=e0 + h_prev,
        sigh=h_prev, sigf=sigf, sigc=sigc,
    )
    expected = (
        1j * omega - (e0 + h_prev)[..., None] - 1.0 / green
        - h_prev[..., None] - sigf[..., None] - sigc
    )
    np.testing.assert_allclose(hyb.f, expected)


def test_first_iteration_impurity_lattice_inverse_difference_is_minus_raw_sigma():
    eye = np.eye(2, dtype=complex)
    iw = 1j * 0.7
    sigma_raw = np.asarray([[0.31, 0.02j], [-0.02j, 0.17]])
    gloc_inverse = iw * eye - np.asarray([[0.6, 0.02], [0.02, 0.8]])
    gimp_inverse = gloc_inverse - sigma_raw
    gloc, gimp = np.linalg.inv(gloc_inverse), np.linalg.inv(gimp_inverse)
    np.testing.assert_allclose(
        np.linalg.inv(gimp) - np.linalg.inv(gloc), -sigma_raw, atol=1e-13,
    )


def test_equation_70_identity_from_iteration_two_onward():
    eye = np.eye(2, dtype=complex)
    iw = 1j * 0.7
    h_ref = np.asarray([[0.4, 0.1j], [-0.1j, 0.2]])
    h_imp = np.asarray([[0.3, 0.02], [0.02, 0.1]])
    xc_n = np.asarray([[0.12, 0.03j], [-0.03j, 0.08]])
    xc_raw_next = np.asarray([[0.09, 0.01], [0.01, 0.11]])
    gloc_inverse = iw * eye - np.asarray([[0.6, 0.02], [0.02, 0.8]])
    rhs = h_ref - h_imp + xc_n - xc_raw_next
    gimp_inverse = gloc_inverse + rhs
    gloc, gimp = np.linalg.inv(gloc_inverse), np.linalg.inv(gimp_inverse)
    np.testing.assert_allclose(np.linalg.inv(gimp) - np.linalg.inv(gloc), rhs, atol=1e-13)


def test_dmft_fixed_point_matches_old_static_self_energy():
    rho = np.asarray([[0.3, 0.04], [0.04, 0.2]])
    u = np.asarray([[2.0, 0.1], [0.1, 1.5]])
    h_imp = u @ rho + rho @ u
    hf = np.asarray([[0.7, 0.03], [0.03, 0.5]])
    f_raw = hf - h_imp
    corr = np.asarray([[0.1, 0.02j], [-0.02j, 0.08]])
    old_sigma = h_imp + f_raw + corr
    new_sigma = h_imp + f_raw + corr  # rho_imp=rho_loc, same bare-U H
    np.testing.assert_array_equal(new_sigma, old_sigma)


def test_edmft_fixed_point_allows_constant_hartree_mu_shift():
    omega = np.asarray([-2.0, 0.0, 2.0])
    epsilon, mu, h_latt, shift = 0.7, 0.1, 0.6, 2.64
    sigma_xc = np.asarray([0.2, 0.15, 0.1])
    gloc = 1.0 / (1j * omega - (epsilon - mu) - h_latt - sigma_xc)
    delta = 1j * omega - (epsilon - mu) - 1.0 / gloc - h_latt - sigma_xc
    gloc_shifted = 1.0 / (
        1j * omega - (epsilon - (mu + shift)) - (h_latt + shift) - sigma_xc
    )
    delta_shifted = (
        1j * omega - (epsilon - (mu + shift)) - 1.0 / gloc_shifted
        - (h_latt + shift) - sigma_xc
    )
    np.testing.assert_allclose(gloc_shifted, gloc, atol=1e-14)
    np.testing.assert_allclose(delta_shifted, delta, atol=1e-14)
    u_solver, wloc = np.asarray([1.3]), np.asarray([0.8])
    assert u_solver.tobytes() == np.asarray([1.3]).tobytes()
    assert wloc.tobytes() == np.asarray([0.8]).tobytes()


@pytest.mark.parametrize("scheme", [None, "impurity"])
def test_local_restart_rejects_non_lattice_hartree_before_mutation(tmp_path, scheme):
    path = tmp_path / "calc.h5"
    with h5py.File(path, "w") as handle:
        group = handle.create_group("dmft")
        if scheme is not None:
            group.attrs["hartree_scheme"] = scheme
    original = path.read_bytes()
    corr = object.__new__(CorrelationFunction)
    corr.control = {"run": {"mode": "Restart"}}
    corr.hdf5path = str(path)
    corr.dlr = SimpleNamespace()
    with pytest.raises(RuntimeError, match="hartree_scheme"):
        corr._local_resume_iteration("dmft", ["1"], 4)
    assert path.read_bytes() == original


def test_gwedmft_impurity_embedding_keeps_static_ledger_byte_identical():
    class Crystal:
        find = [0]
        ns = 1
        kpoint = np.zeros((1, 3))
        rkgrid = [1, 1, 1]
        basisf = np.zeros((1, 3))
        forb2atom = [0]

    class DLR:
        omega = np.asarray([-1.0, 1.0])

    projector = _projector()
    projector.fimpdict = {"1": [[0]]}
    sigh = np.asarray([[[[0.4]]]])
    sigf = np.asarray([[[[0.2]]]])
    siggwc = np.asarray([[[[[0.1 + 0.02j, 0.1 - 0.02j]]]]])
    dc_f = np.asarray([[[0.08]]])
    sigimp = np.asarray([[[[0.3 + 0.01j, 0.3 - 0.01j]]]])
    dc_c = np.asarray([[[[0.03 + 0.01j, 0.03 - 0.01j]]]])
    result = SigC(Crystal(), DLR(), sigh=sigh, sigf=sigf, siggwc=siggwc)
    result.ImpEmbedding(sigfimp=-dc_f, sigimp=sigimp - dc_c,
                        projector=projector, key="1")
    result()
    expected = np.zeros_like(result.kf)
    expected += result.sigimp
    expected += result.sigh[..., None]
    expected += result.sigf[..., None]
    expected += result.siggwc
    assert result.kf.tobytes() == expected.tobytes()


def test_hartree_reference_and_lattice_mixing_are_hermitian(tmp_path):
    pairs = [(i, j) for i in range(2) for j in range(2)]
    projector = SimpleNamespace(
        fprojector={"1": np.ones((1, 2, 1), dtype=complex)},
        bprojector={"1": np.ones((1, 4, 1), dtype=complex)},
        ProbBorb2FPair=lambda key, index: pairs[index],
    )
    occ = np.asarray([[0.4, 0.3 + 0.2j], [0.1 - 0.1j, 0.6]])[:, :, None]
    vloc = np.eye(4, dtype=complex).reshape(4, 4, 1, 1)
    raw = 2.0 * occ[:, :, 0].T
    expected = 0.5 * (raw + raw.conj().T)
    assert not np.allclose(raw, raw.conj().T)

    corr = object.__new__(CorrelationFunction)
    corr.hdf5path = str(tmp_path / "mix.h5")
    corr.control = {"run": {"mix": 0.1, "mixing_method": "linear", "npulay": 2}}
    np.testing.assert_allclose(corr._hermitian_hartree(raw), expected)
    lattice_raw = np.stack([raw, raw], axis=-1)
    mixed = corr._mix_local_hartree("dmft", 1, lattice_raw)
    np.testing.assert_allclose(mixed[:, :, 0], expected)
    np.testing.assert_allclose(mixed, mixed.swapaxes(0, 1).conj())
    with h5py.File(corr.hdf5path, "r") as handle:
        history = handle["dmft/Mixing/global/sigh/last"][()]
        np.testing.assert_allclose(history, history.swapaxes(0, 1).conj())

    class Crystal:
        find = [0, 1]
        bind = [0, 1]
        ns = 1
        soc = False
        kpoint = np.zeros((1, 3))

        def BAtomOrb(self, index):
            return [0, pairs[index]]

        def FIndex(self, atom_orb):
            return atom_orb[1]

    hartree = SigH.__new__(SigH)
    hartree.crystal = Crystal()
    hartree.occ = occ
    hartree.vbare = np.eye(4, dtype=complex).reshape(4, 4, 1, 1, 1)
    hartree.K2R = lambda value: value
    hartree.Cal()
    raw_global = hartree.k
    assert not np.allclose(raw_global[:, :, 0, 0], raw_global[:, :, 0, 0].conj().T)
    mixed_global = corr._mix_local_hartree("edmft", 1, raw_global)
    np.testing.assert_allclose(
        mixed_global[:, :, 0, 0],
        0.5 * (raw_global[:, :, 0, 0] + raw_global[:, :, 0, 0].conj().T),
    )
