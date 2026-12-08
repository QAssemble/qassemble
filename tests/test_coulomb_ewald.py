"""Regression tests for the Ewald kernel and the n0 Hartree reference."""

import numpy as np
import pytest

from QAssemble import Crystal
from QAssemble.BLatStc import V
from QAssemble.CorrelationFunction import CorrelationFunction
from QAssemble.FLatStc import H, H0, SigF, SigH
from QAssemble.utility.Mixing import Mixing
from test_coulomb_kernel_convention import _graphene, _vloc_option


E2 = 27.2114 * 0.529177  # eV angstrom


def _one_orbital_site_input(lattice, positions, kgrid, coordinates="C"):
    return {
        "RVec": lattice,
        "Basis": [[position, 1] for position in positions],
        "CorF": coordinates,
        "NSpin": 1,
        "NElec": 2,
        "KGrid": kgrid,
    }


def _ewald(crystal, q0=0.1, U=8.0):
    return V(crystal=crystal, orboption=_vloc_option(U), ohnoyuka=True, ewald=True, q0=q0)


@pytest.mark.parametrize("dimension", [2, 3], ids=["2d", "3d"])
def test_t1_short_ranged_ewald_matches_legacy_complex_kernel(dimension):
    if dimension == 2:
        crystal = _graphene()
    else:
        crystal = Crystal(cry=_one_orbital_site_input(
            4.0 * np.eye(3), [[0, 0, 0], [1.0, 0.5, 0.5]], [4, 4, 4],
        ))
    q0 = 5.0  # inverse angstrom
    assert q0 * min(np.linalg.norm(crystal.svec, axis=1)) / 2 > 30
    ewald = _ewald(crystal, q0=q0)
    ewald.OhnoYukawaEwald(headavg=False)
    legacy = V(crystal=crystal, orboption=_vloc_option(), ohnoyuka=True, ewald=False, q0=q0)

    np.testing.assert_allclose(
        ewald.nonlock, legacy.nonlock, rtol=0, atol=1e-10, equal_nan=False,
    )


@pytest.mark.parametrize("q0", [0.1, 0.001])
def test_t2_exact_kernel_is_independent_of_ewald_split_and_cutoff(q0):
    v = _ewald(_graphene(), q0=q0)
    alpha, rcut = 0.45, 32.0  # inverse angstrom, angstrom
    v.OhnoYukawaEwald(alpha=alpha, rcut=rcut, headavg=False)
    reference = v.nonlock.copy()

    for other_alpha, other_rcut in [(0.8, rcut), (alpha, 2 * rcut)]:
        v.OhnoYukawaEwald(alpha=other_alpha, rcut=other_rcut, headavg=False)
        delta = np.abs(v.nonlock - reference)
        assert delta.max() < 1e-6, (
            f"alpha={other_alpha}, rcut={other_rcut}: max error {delta.max():g} eV "
            f"at {np.unravel_index(delta.argmax(), delta.shape)}"
        )


def test_t3_common_k_and_m_are_independent_of_kgrid():
    coarse = _graphene()
    fine = Crystal(cry=_one_orbital_site_input(
        coarse.avec, coarse.basisf, [12, 12, 1], coordinates="F",
    ))
    v_coarse, v_fine = _ewald(coarse), _ewald(fine)

    for label, point in [("K", [2 / 3, 1 / 3, 0]), ("M", [1 / 2, 0, 0])]:
        i, = np.flatnonzero(np.all(np.isclose(coarse.kpoint, point, rtol=0, atol=1e-14), axis=1))
        j, = np.flatnonzero(np.all(np.isclose(fine.kpoint, point, rtol=0, atol=1e-14), axis=1))
        np.testing.assert_allclose(
            v_coarse.nonlock[..., i], v_fine.nonlock[..., j],
            rtol=0, atol=1e-10, equal_nan=False, err_msg=label,
        )


def test_t4_interlayer_hartree_retains_unscreened_sheet_term():
    # dz / L = 1000 makes the finite intralayer lattice term subleading.
    dz, area = 1000.0, 1.0
    differences = []
    for c in (2500.0, 5000.0):
        crystal = Crystal(cry=_one_orbital_site_input(
            np.diag([1.0, 1.0, c]), [[0, 0, 0], [0, 0, dz]], [2, 2, 1],
        ))
        v = _ewald(crystal, q0=1e-8, U=100.0)
        nonlocal_hartree = (v.vhartree - v.vloc.vloc)[:, :, 0, 0]
        differences.append(nonlocal_hartree[0, 1] - nonlocal_hartree[0, 0])

    assert differences[0] == pytest.approx(-2 * np.pi * E2 * dz / area, rel=1e-3)
    assert differences[1] == pytest.approx(differences[0], abs=1e-6, rel=0)


def test_t5_rocksalt_point_charge_madelung_constant():
    r_nn = 2.0
    crystal = Crystal(cry=_one_orbital_site_input(
        r_nn * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
        [[0, 0, 0], [r_nn, 0, 0]], [2, 2, 2],
    ))
    # q0 * r_nn is small even relative to the target Madelung accuracy.
    v = _ewald(crystal, q0=2e-5, U=1e5)
    charges = np.array([1.0, -1.0])
    nonlocal_hartree = (v.vhartree - v.vloc.vloc)[:, :, 0, 0]
    pair_energy = 0.5 * charges @ nonlocal_hartree @ charges

    assert -pair_energy * r_nn / E2 == pytest.approx(1.747565, abs=1e-4, rel=0)


def test_t6_explicit_ewald_off_is_bitwise_identical_to_default():
    options = dict(crystal=_graphene(), orboption=_vloc_option(), ohnoyuka=True)
    default = V(**options)
    disabled = V(**options, ewald=False)

    # The existing kernel-convention tests also pin the default OY behavior.
    for name in ("nonlock", "nonlocr", "k", "r"):
        expected, actual = getattr(default, name), getattr(disabled, name)
        assert (actual.shape, actual.dtype) == (expected.shape, expected.dtype), name
        assert actual.tobytes() == expected.tobytes(), name


@pytest.fixture
def graphene_hf_case(tmp_path):
    graphene = _graphene()
    cry = _one_orbital_site_input(graphene.avec, graphene.basisf, [2, 2, 1], coordinates="F")
    hopping = {((0, 0), (1, 0)): {1.0: [[0, 0, 0], [-1, 0, 0], [0, -1, 0]]}}
    onsite = {0: {(0, 0): -0.25, (1, 0): 0.25}}
    beta = 0.5
    cf = CorrelationFunction(cry=cry, ft={"beta": beta, "cutoff": 20.0, "eps": 1e-10})
    options = dict(
        mix=0.1, hopping=hopping, onsite=onsite, loccoulomb=_vloc_option(),
        ohnoyuka=True, q0=0.1, hdf5file=tmp_path / "hf.h5",
    )
    return cf, options


def test_p2_hf_disabled_matches_pre_p2_hk_bits(graphene_hf_case):
    cf, options = graphene_hf_case
    crystal, beta = cf.crystal, cf.dlr.beta
    hk0 = H0(crystal, hopping=options["hopping"], onsite=options["onsite"]).k
    v = V(crystal=crystal, orboption=options["loccoulomb"], ohnoyuka=True, q0=options["q0"])
    hold = H(crystal, h0=hk0, beta=beta)
    h_mixer, f_mixer = Mixing(), Mixing()
    sigh = sigf = None

    # Replay the pre-P2 branch on this backend to avoid pinning BLAS roundoff.
    for iteration in range(1, 4):
        new_h = SigH(crystal, occ=hold.occ, v=v.k).k
        new_f = SigF(crystal, occr=hold.occr, v=v.r).k
        sigh = h_mixer(iter=iteration, mix=options["mix"], Fnew=new_h, Fold=sigh)
        sigf = f_mixer(iter=iteration, mix=options["mix"], Fnew=new_f, Fold=sigf)
        hold = H(crystal, h0=hk0, beta=beta, sigh=sigh, sigf=sigf)

    cf.HartreeFock(itermax=3, ewald=False, hartreeref=None, **options)

    hk = cf.h.k
    assert (hk.shape, hk.dtype) == (hold.k.shape, hold.k.dtype)
    assert hk.tobytes() == hold.k.tobytes()


def test_p2_hf_rejects_invalid_hartree_reference(graphene_hf_case):
    cf, options = graphene_hf_case
    with pytest.raises(ValueError):
        cf.HartreeFock(itermax=1, hartreeref="bogus", **options)


@pytest.mark.parametrize("asite", [False, True], ids=["unseeded", "seeded"])
def test_t7_first_hartree_step_uses_unseeded_reference(graphene_hf_case, asite):
    cf, options = graphene_hf_case
    crystal, beta = cf.crystal, cf.dlr.beta
    hopping, onsite = options["hopping"], options["onsite"]
    hk0 = H0(crystal, hopping=hopping, onsite=onsite).k
    occ0 = H(crystal, h0=hk0, beta=beta).occ

    cf.HartreeFock(itermax=1, ewald=True, hartreeref="n0", asite=asite, **options)

    v_hartree = cf.v.vhartree[..., None]
    np.testing.assert_array_equal(cf.sigh.v, v_hartree)
    if asite:
        hk_seed = H0(crystal, hopping=hopping, onsite=onsite, asite=True).k
        delta_occ = H(crystal, h0=hk_seed, beta=beta).occ - occ0
        expected = SigH(crystal, occ=delta_occ, v=v_hartree).k
        assert np.max(np.abs(expected)) > 1e-12
    else:
        unreferenced = SigH(crystal, occ=occ0, v=v_hartree).k
        assert np.max(np.abs(unreferenced)) > 1e-12
        expected = 0
    np.testing.assert_allclose(cf.sigh.k, expected, atol=1e-12, rtol=0, equal_nan=False)


def test_ewald_rejects_zero_screening():
    with pytest.raises(ValueError):
        _ewald(_graphene(), q0=0.0)


def _close_pair_ewald(xs, U=6.0, q0=5.0):
    crystal = Crystal(cry=_one_orbital_site_input(
        np.diag([4.0, 4.0, 20.0]), [[x, 0.0, 0.0] for x in xs], [4, 4, 1],
    ))
    options = _vloc_option(U)
    options["option"] = dict.fromkeys(range(1, len(xs) + 1), options["option"][1])
    v = V(crystal=crystal, orboption=options, ohnoyuka=True, ewald=True, q0=q0)
    v.OhnoYukawaEwald(headavg=False)
    return v


def test_ewald_near_coincident_images_are_invariant_to_atom_order():
    xs = np.array([0.0, 4.0 - 1e-12, 4.0])
    order = [0, 2, 1]
    before, after = _close_pair_ewald(xs), _close_pair_ewald(xs[order])
    restore = np.argsort(order)

    # Both calculations must assign the same value to the 0-to-4 Å image bond.
    image, = np.flatnonzero(np.all(before.crystal.rvec == [-1, 0, 0], axis=1))
    np.testing.assert_allclose(
        after.nonlocr[restore[0], restore[2], 0, 0, image], before.nonlocr[0, 2, 0, 0, image],
        rtol=0, atol=1e-10, equal_nan=False, err_msg="x=0 to x=4 Å at R=(-1,0,0)",
    )
    for name in ("nonlocr", "nonlock"):
        np.testing.assert_allclose(
            getattr(after, name)[restore[:, None], restore], getattr(before, name),
            rtol=0, atol=1e-10, equal_nan=False, err_msg=name,
        )


def test_ewald_real_space_is_continuous_at_coincident_distinct_sites():
    U, q0 = 6.0, 5.0
    distances = np.array([1e-12, 1e-9, 1e-6])
    v = _close_pair_ewald([0.0, 0.0, *distances], U=U, q0=q0)
    # The reference is a distinct-site pair, not the excluded onsite self term.
    # Other images in the R=0 bin are at least about 16 Å away and screened out.
    r0 = v.nonlocr[0, 1:, 0, 0, 0]
    actual = r0[1:] - r0[0]
    a = E2 / U
    expected = E2 * (np.exp(-q0 * distances) / np.hypot(distances, a) - 1 / a)

    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10, equal_nan=False)
