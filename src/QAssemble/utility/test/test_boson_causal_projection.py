import warnings
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

from QAssemble.BLatDyn import BLatDyn
from QAssemble.BLocDyn import BLocDyn, BWeiss, Chi, PImp, WLoc
from QAssemble.Crystal import Crystal
from QAssemble.Projector import Projector
from QAssemble.utility.Causal import (
    BosonPoleQPProjector,
    CausalBosonProjector,
    CausalProjector,
    ProjectBosonComponentWithFallback,
)
from QAssemble.utility.DLR import DLR
from QAssemble.utility.Fourier import Fourier


def _boson_dlr():
    # Keep the legacy single-pole QP checks on the asymmetric basis.
    return DLR({"beta": 20.0, "cutoff": 8.0, "eps": 1.0e-12, "symmetry": False})


@pytest.fixture
def kplus_dlr():
    return DLR({"beta": 20.0, "cutoff": 8.0, "eps": 1.0e-12, "symmetry": True})


def _single_band_crystal():
    return Crystal(
        {
            "RVec": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "Basis": [[[0, 0, 0], 1]],
            "NSpin": 1,
            "NElec": 1.0,
            "KGrid": [2, 2, 2],
        }
    )


def _two_orbital_crystal():
    return Crystal(
        {
            "RVec": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "Basis": [[[0, 0, 0], 2]],
            "NSpin": 1,
            "NElec": 2.0,
            "KGrid": [2, 1, 1],
        }
    )


def test_local_projection_disabled_returns_exact_uniform_fit():
    dlr = _boson_dlr()
    local = BLocDyn(_two_orbital_crystal(), dlr, projector=None)
    nu = dlr.MatsubaraBosonUniform()
    static = np.array([[0.5, 0.2j], [-0.2j, 0.3]])[:, :, None, None]
    weights = np.array([[-0.2, 0.1 + 0.05j], [0.1 - 0.05j, -0.3]])[:, :, None, None]
    raw = static[..., None] + weights[..., None] / (1 + nu**2)
    moment, high = local.Moment(raw, grid="uniform", oddzero=True)
    tail = np.concatenate((np.zeros_like(high)[..., None], moment), axis=-1)
    expected = dlr.MatsubaraUniformGrid2DLR(
        raw - high[..., None], omega=nu, sign=1, tail=tail, highzero=True, oddzero=True,
    ) + high[..., None]
    assert np.any(expected[0, 1].imag != 0)

    local.causal_projection = False
    result = local.CausalProjection(raw, grid="uniform", oddzero=True)

    assert result.flags.f_contiguous
    assert result.tobytes() == expected.tobytes()
    assert local._projection_cstatic.tobytes() == high.tobytes()
    assert local._projection_c2.tobytes() == (-moment[..., 1]).tobytes()


def test_local_projection_switch_changes_only_enabled_noncausal_input(kplus_dlr):
    local = BLocDyn(_single_band_crystal(), kplus_dlr, projector=None)
    projector = _boson(kplus_dlr, coefficient_sign=1)
    weights = np.ones(projector.rank)
    weights[projector.rank // 2] = -1.0
    raw = (projector.kernel @ weights).astype(complex).reshape(1, 1, 1, 1, -1)
    options = dict(coefficient_sign=1, oddzero=True, highzero=True)

    enabled = local.CausalProjection(raw, **options)
    local.causal_projection = False
    disabled = local.CausalProjection(raw, **options)

    assert np.max(np.abs(enabled - raw)) > 1e-6
    assert disabled.tobytes() == raw.tobytes()


def _build_local_bosons(directory, **projection_options):
    dlr = DLR({"beta": 20.0, "cutoff": 8.0})
    crystal = _single_band_crystal()
    projector = Projector(
        basisindex=crystal._basis_index, impdict={"1": [[[0, 0]]]},
        equiv={"1": np.ones((1, 1), dtype=int)},
    )
    key = "1"
    args = dict(
        crystal=crystal, dlr=dlr, projector=projector, key=key,
        hdf5file=str(directory / "local_bosons.h5"), group="gwedmft", iteration=1,
        **projection_options,
    )
    bare = np.full((1, 1, 1, 1), 4.0)
    screened = bare[..., None] + 0.05 - 0.4 / (dlr.nu**2 + 0.7**2)
    wloc = WLoc(**args, wlat=screened[..., None, :], vloc=bare, causal=True)
    bweiss = BWeiss(
        **args, vloc=SimpleNamespace(vproj={key: bare}), w=wloc, static_fit=True,
    )
    bweiss.Mixing({"mix": 0.5, "mixing_method": "linear", "npulay": 5})
    nu = dlr.MatsubaraBosonUniform()
    partition = {"occupation-susceptibility-bulla": {"0_0": 0.02 / (nu**2 + 0.9**2)}}
    chi = Chi(**args, partition=partition)
    pimp = PImp(**args, chi=chi, utilde=bweiss.f_to_solver_uniform)
    return chi, pimp, bweiss, wloc


def test_local_boson_calculations_skip_projector_when_disabled(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("disabled local boson created a causal projector")

    monkeypatch.setattr(import_module("QAssemble.BLocDyn"), "CausalBosonProjector", forbidden)
    chi, pimp, bweiss, wloc = _build_local_bosons(tmp_path, causal_projection=False)

    for quantity in (chi, pimp, bweiss, wloc):
        assert np.all(np.isfinite(quantity.f))
        assert np.any(quantity.f != 0)
    for interaction in (bweiss, wloc):
        assert np.all(np.abs(interaction.cstatic) > 1e-4)
        np.testing.assert_array_equal(
            interaction.ct, interaction.F2T(interaction.cf - interaction.cstatic[..., None]),
        )


def _boson_tail_model(freq, coeff):
    freq = np.asarray(freq, dtype=float)
    z = 1j * freq
    out = np.full(freq.shape, coeff[0], dtype=np.complex128)
    mask = ~np.isclose(freq, 0.0)
    out[mask] = (
        coeff[0]
        + coeff[1] / z[mask]
        + coeff[2] / z[mask] ** 2
        + coeff[3] / z[mask] ** 3
    )
    return out


def _boson_matrix_tail_model(freq, coeff):
    freq = np.asarray(freq, dtype=float)
    z = 1j * freq
    out = np.repeat(coeff[0][..., np.newaxis], freq.size, axis=-1)
    mask = ~np.isclose(freq, 0.0)
    out[..., mask] = (
        coeff[0][..., np.newaxis]
        + coeff[1][..., np.newaxis] / z[mask]
        + coeff[2][..., np.newaxis] / z[mask] ** 2
        + coeff[3][..., np.newaxis] / z[mask] ** 3
    )
    return out


def _hermitian_tail_coefficients(norb):
    coeff = np.zeros((4, norb, norb), dtype=np.complex128)
    for imom in range(4):
        diag = np.linspace(0.1 + imom, 0.9 + imom, norb)
        coeff[imom] += np.diag(diag)
    coeff[:, 0, 1] = np.array([0.25 - 0.15j, -0.3 + 0.2j, 0.7 + 0.1j, -0.5j])
    coeff[:, 1, 0] = np.conj(coeff[:, 0, 1])
    return coeff


class _BosonVerifier:
    """Independent kernel/moment construction mirroring causal_boson.

    Built directly from ``eval_dlr_freq`` unit vectors (xi=+1) and
    ``get_dlr_frequencies()`` so it does not share code with the projector
    under test.
    """

    def __init__(self, dlr, *, reflection_symmetry=True):
        self.beta = float(dlr.beta)
        self.dB = dlr.dB
        self.x = np.asarray(dlr.dB.get_dlr_frequencies(), dtype=float)
        self.nodes = self.x / self.beta
        self.nu = np.asarray(dlr.nu, dtype=float)
        self.reflection_symmetry = bool(reflection_symmetry)
        if self.reflection_symmetry:
            self.kernel = 0.5 * (
                self.basis(1j * self.nu) + self.basis(-1j * self.nu)
            )
        else:
            self.kernel = self.basis(1j * self.nu)
        bose = np.tanh(0.5 * self.x)
        if self.reflection_symmetry:
            self.moment_rows = (bose * self.nodes).reshape(1, -1)
        else:
            self.moment_rows = np.vstack([bose, bose * self.nodes])

    def basis(self, z):
        z = np.asarray(z, dtype=np.complex128)
        rank = self.x.size
        basis = np.empty((z.size, rank), dtype=np.complex128)
        for j in range(rank):
            unit = np.zeros((rank, 1, 1), dtype=np.complex128)
            unit[j, 0, 0] = 1.0
            basis[:, j] = self.dB.eval_dlr_freq(unit, z, self.beta, xi=1)[:, 0, 0]
        return basis

    def fit(self, values):
        lhs = np.vstack((self.kernel.real, self.kernel.imag))
        rhs = np.concatenate((np.real(values), np.imag(values)))
        coeff, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
        return np.asarray(coeff, dtype=float)

    def reconstruct(self, coefficients):
        return self.kernel @ np.asarray(coefficients, dtype=float)


def _boson(dlr, *, constraint_tol=1.0e-7, **kwargs):
    return CausalBosonProjector(
        d=dlr.dB,
        beta=dlr.beta,
        fit_omega=dlr.nu,
        constraint_tol=constraint_tol,
        **kwargs,
    )


def _causal_coefficients(verifier):
    return -0.2 * np.exp(-0.1 * verifier.nodes**2) - 0.05


def _causal_tail_coeffs(verifier, coeff):
    """Analytic physical tail ``[c0, c1, c2, c3]`` of a pure
    decaying bosonic channel ``kernel @ coeff``.

    Such channels have ``c0 = 0``.  The tanh-weighted moment rows give the
    projector's internal tail convention, so the physical tail is its negative:
    ``-moment_rows @ coeff`` is ``[c2]`` for the reflection-symmetrized kernel
    (only the even ``1/(inu)^2`` term survives) or ``[c1, c2]`` for the plain
    kernel.  Injecting these via ``tail_coeffs`` bypasses the 5-point lstsq tail
    fit, which on the coarse, sparse DLR grid is an unreliable estimator of the
    higher moments (mirrors the fermion ``_causal_tail_coeffs`` helper)."""
    mom = np.asarray(verifier.moment_rows @ np.asarray(coeff, float), dtype=float)
    if verifier.reflection_symmetry:
        # moment_rows row is [tanh(x/2)*omega] <-> c2; c1 is unconstrained
        c1, c2 = 0.0, -float(mom[0])
    else:
        c1, c2 = -float(mom[0]), -float(mom[1])
    return np.array([0.0, c1, c2, 0.0], dtype=float)


def _bad_coefficients(verifier, alpha_extra=0.2):
    moment_rows = verifier.moment_rows
    nrows = moment_rows.shape[0]
    _, _, vh = np.linalg.svd(moment_rows)
    null_space = vh[nrows:].T
    base = _causal_coefficients(verifier)
    # pick the null direction with the largest single component so a finite
    # step is guaranteed to flip that coefficient positive
    scores = np.max(np.abs(null_space), axis=0)
    direction = null_space[:, int(np.argmax(scores))]
    if direction[np.argmax(np.abs(direction))] < 0.0:
        direction = -direction
    idx = int(np.argmax(direction))
    alpha = abs(base[idx]) / direction[idx] + alpha_extra
    bad = base + alpha * direction
    assert np.max(bad) > 0.0
    np.testing.assert_allclose(moment_rows @ bad, moment_rows @ base, atol=1.0e-10)
    return bad


def test_moment_rows_use_dimensionless_tanh():
    dlr = _boson_dlr()
    x = np.asarray(dlr.dB.get_dlr_frequencies(), dtype=float)
    bose = np.tanh(0.5 * x)
    omega_l = x / dlr.beta

    reflected = _boson(dlr)
    assert reflected.reflection_symmetry is True  # causal_boson default
    assert reflected.moment_rows.shape == (1, x.size)
    np.testing.assert_allclose(reflected.moment_rows[0], bose * omega_l)
    np.testing.assert_allclose(reflected.bose_corr, bose)

    plain = _boson(dlr, reflection_symmetry=False)
    assert plain.moment_rows.shape == (2, x.size)
    np.testing.assert_allclose(plain.moment_rows[0], bose)
    np.testing.assert_allclose(plain.moment_rows[1], bose * omega_l)


@pytest.mark.parametrize("sym", [False, True])
def test_moment_row_matches_even_kernel_tail(sym):
    dlr = DLR({"beta": 20.0, "cutoff": 8.0, "eps": 1.0e-12, "symmetry": sym})
    boson = _boson(dlr)
    nu = 2 * np.pi * 1_000_000 / dlr.beta
    tail = nu**2 * boson._frequency_kernel(np.array([nu]))[0]
    np.testing.assert_allclose(tail, boson.moment_rows[0], rtol=1e-8, atol=0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_kplus_causal_input_is_certified_unchanged(kplus_dlr, monkeypatch, sign):
    boson = _boson(kplus_dlr, coefficient_sign=sign)
    coefficients = sign * np.ones(boson.rank)
    target = boson.kernel @ coefficients
    moments = {"m2": float((boson.moment_rows @ coefficients)[0])}
    monkeypatch.setattr(boson, "_solve_qp", lambda *args: pytest.fail("causal input reached QP"))

    projected = boson.project(target, moments=moments)

    assert boson.last_validation["skip_reason"] == "causal_certificate"
    assert boson.last_validation["valid"] is True
    np.testing.assert_array_equal(projected, target)
    assert projected is not target


@pytest.mark.parametrize("sign", [-1, 1])
def test_kplus_noncausal_input_is_projected(kplus_dlr, sign):
    boson = _boson(kplus_dlr, coefficient_sign=sign)
    coefficients = sign * np.ones(boson.rank)
    coefficients[boson.rank // 2] *= -1
    target = boson.kernel @ coefficients
    moments = {"m2": float((boson.moment_rows @ coefficients)[0])}
    assert sign * moments["m2"] > 0

    projected = boson.project(target, moments=moments)

    validation = boson.last_validation
    assert validation["skipped"] is False
    assert validation["moment_constraint"] == "hard"
    assert validation["valid"] is True
    assert validation["coefficient_violation"] <= boson.constraint_tol
    assert abs(validation["moment_m2_residual"]) <= boson.constraint_tol
    np.testing.assert_array_equal(projected, boson.kernel @ boson.last_coefficients)
    assert not np.allclose(projected, target)


def test_kplus_rejects_reflection_symmetry_false(kplus_dlr):
    with pytest.raises(ValueError, match=r"K\+ basis has no odd \(m1\) sector; use reflection_symmetry=True"):
        _boson(kplus_dlr, reflection_symmetry=False)


def test_reflection_kernel_is_symmetrized():
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr, reflection_symmetry=False)
    nu = np.asarray(dlr.nu, dtype=float)

    reflected = _boson(dlr)
    expected = 0.5 * (verifier.basis(1j * nu) + verifier.basis(-1j * nu))
    np.testing.assert_allclose(reflected.kernel, expected, atol=1.0e-13)

    plain = _boson(dlr, reflection_symmetry=False)
    np.testing.assert_allclose(plain.kernel, verifier.kernel, atol=1.0e-13)


def test_causal_boson_projector_names_and_facade():
    dlr = _boson_dlr()

    direct = _boson(dlr)
    assert isinstance(direct, CausalBosonProjector)
    assert BosonPoleQPProjector is CausalBosonProjector

    facade = CausalProjector(
        statistic="B",
        d=dlr.dB,
        beta=dlr.beta,
        omega=dlr.nu,
        constraint_tol=1.0e-7,
    )
    assert facade.boson_backend == "pole_qp"
    assert isinstance(facade._backend, CausalBosonProjector)

    with pytest.raises(ValueError, match="legacy"):
        CausalProjector(
            statistic="B",
            d=dlr.dB,
            beta=dlr.beta,
            omega=dlr.nu,
            boson_backend="legacy",
        )


@pytest.mark.parametrize("reflection", [True, False])
def test_causal_boson_projects_and_roundtrips(reflection):
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr, reflection_symmetry=reflection)
    bad = _bad_coefficients(verifier)
    target = verifier.reconstruct(bad)
    tail = _causal_tail_coeffs(verifier, bad)  # analytic c0 = 0

    boson = _boson(dlr, reflection_symmetry=reflection)
    assert not boson.check(target, tail_coeffs=tail).causal

    projected = boson.project(target, tail_coeffs=tail)

    assert projected.shape == target.shape
    assert not boson.last_validation["skipped"]
    coeff = boson.last_coefficients
    assert np.max(coeff) <= 1.0e-6
    # the QP equality target is the data tail [c..] of the input, which for a
    # pure decaying channel equals moment_rows @ (its pole weights)
    np.testing.assert_allclose(
        boson.moment_rows @ coeff,
        verifier.moment_rows @ bad,
        atol=1.0e-6,
        rtol=1.0e-6,
    )

    # project -> check roundtrip.  With reflection symmetry the kernel is
    # rank-deficient, so check's least-squares representative of the output
    # need not be the causal coefficient vector project found — the causal
    # certificate is last_coefficients itself (asserted above).  Only the
    # full-rank plain kernel guarantees the check roundtrip.
    if not reflection:
        assert boson.check(projected, tail_coeffs=tail).causal

    relative = np.linalg.norm(projected - target) / np.linalg.norm(target)
    assert np.isfinite(relative)
    assert relative < 0.5


def test_boson_tail_coefficients_are_physical_sign():
    nu = np.array([0.0, 1.0, 2.0, 4.0, 7.0, 11.0])
    coeff = np.array([1.4, -0.6, 2.3, -1.1])
    target = _boson_tail_model(nu, coeff)

    tail = Fourier.BosonTailCoefficients(nu, target, tail_points=5)

    np.testing.assert_allclose(tail, coeff, atol=1.0e-12)


@pytest.mark.parametrize("reflection", [True, False])
def test_causal_boson_preserves_causal_input(reflection):
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr, reflection_symmetry=reflection)
    causal_coeff = _causal_coefficients(verifier)
    target = verifier.reconstruct(causal_coeff)
    tail = _causal_tail_coeffs(verifier, causal_coeff)  # analytic c0 = 0

    boson = _boson(dlr, reflection_symmetry=reflection)
    assert boson.check(target, tail_coeffs=tail).causal

    projected = boson.project(target, tail_coeffs=tail)
    assert boson.last_validation["skip_reason"] == "causal_certificate"
    assert boson.last_validation["valid"] is True
    np.testing.assert_array_equal(projected, target)


def test_causal_projector_boson_facade_projects():
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    causal_coeff = _causal_coefficients(verifier)
    target = verifier.reconstruct(causal_coeff)
    tail = _causal_tail_coeffs(verifier, causal_coeff)

    facade = CausalProjector(
        statistic="B",
        d=dlr.dB,
        beta=dlr.beta,
        omega=dlr.nu,
        constraint_tol=1.0e-7,
    )
    assert facade.check(target, tail_coeffs=tail).causal
    projected = facade.project(target, tail_coeffs=tail)

    assert facade.last_validation["valid"] is True
    np.testing.assert_allclose(projected, target, atol=1.0e-6)


def test_static_contamination_is_split_as_c0():
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    coeff = _causal_coefficients(verifier)
    target = verifier.reconstruct(coeff)
    offset = 0.5 * float(np.max(np.abs(target)))
    contaminated = target + offset

    boson = _boson(dlr)
    tail = _causal_tail_coeffs(verifier, coeff)
    tail[0] = offset

    assert boson.check(contaminated, tail_coeffs=tail).causal
    projected = boson.project(contaminated, tail_coeffs=tail)

    assert boson.last_validation["skip_reason"] == "causal_certificate"
    assert boson.last_validation["valid"] is True
    assert boson.last_validation["c0"] == pytest.approx(offset, abs=1.0e-12)
    np.testing.assert_array_equal(projected, contaminated)


def test_static_only_boson_is_split_as_c0():
    dlr = _boson_dlr()
    offset = 1.25
    target = np.full_like(dlr.nu, offset, dtype=np.complex128)
    tail = np.array([offset, 0.0, 0.0, 0.0], dtype=float)

    boson = _boson(dlr)
    assert boson.check(target, tail_coeffs=tail).causal
    projected = boson.project(target, tail_coeffs=tail)

    assert boson.last_validation["skipped"] is False
    assert boson.last_validation["valid"] is True
    assert boson.last_validation["c0"] == pytest.approx(offset, abs=1.0e-12)
    np.testing.assert_allclose(projected, target, atol=1.0e-6)


def test_clean_target_decays_within_tail_guard():
    # fixture sanity: the guard must not reject legitimate dynamic data
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    target = verifier.reconstruct(_causal_coefficients(verifier))

    nu = np.asarray(dlr.nu, dtype=float)
    tail = np.max(np.abs(target[np.argsort(np.abs(nu))[-2:]]))
    assert tail < 0.1 * np.max(np.abs(target))


def test_boson_loc_lat_moment_matches_physical_tail():
    crystal = _single_band_crystal()
    dlr = _boson_dlr()
    coeff = np.array([0.9, -0.4, 1.2, 0.7])
    values = _boson_tail_model(dlr.nu, coeff)

    local = BLocDyn(crystal, dlr, projector=None)
    local_values = np.zeros((1, 1, 1, 1, len(dlr.nu)), dtype=np.complex128, order="F")
    local_values[0, 0, 0, 0, :] = values
    moment, high = local.Moment(local_values)
    np.testing.assert_allclose(high[0, 0, 0, 0], coeff[0], atol=1.0e-12)
    np.testing.assert_allclose(moment[0, 0, 0, 0, :], coeff[1:], atol=1.0e-12)
    assert moment.shape == (1, 1, 1, 1, 3)
    assert high.shape == (1, 1, 1, 1)

    lattice = BLatDyn(crystal, dlr)
    lat_values = np.zeros(
        (1, 1, 1, 1, crystal.nk, len(dlr.nu)),
        dtype=np.complex128,
        order="F",
    )
    lat_values[0, 0, 0, 0, :, :] = values
    moment_lat, high_lat = lattice.Moment(lat_values)
    np.testing.assert_allclose(high_lat[0, 0, 0, 0, :], coeff[0], atol=1.0e-12)
    np.testing.assert_allclose(
        moment_lat[0, 0, 0, 0, :, :],
        np.tile(coeff[1:], (crystal.nk, 1)),
        atol=1.0e-12,
    )
    assert moment_lat.shape == (1, 1, 1, 1, crystal.nk, 3)
    assert high_lat.shape == (1, 1, 1, 1, crystal.nk)


def test_boson_moment_fits_offdiagonal_matrix_tail():
    crystal = _two_orbital_crystal()
    dlr = _boson_dlr()
    norb = len(crystal.bind)
    coeff = _hermitian_tail_coefficients(norb)
    values = _boson_matrix_tail_model(dlr.nu, coeff)

    local = BLocDyn(crystal, dlr, projector=None)
    local_values = np.zeros(
        (norb, norb, 1, 1, len(dlr.nu)),
        dtype=np.complex128,
        order="F",
    )
    local_values[:, :, 0, 0, :] = values
    moment, high = local.Moment(local_values)
    expected_moment = np.moveaxis(coeff[1:], 0, -1)[:, :, np.newaxis, np.newaxis, :]
    expected_high = coeff[0][:, :, np.newaxis, np.newaxis]
    np.testing.assert_allclose(high, expected_high, atol=1.0e-11)
    np.testing.assert_allclose(moment, expected_moment, atol=1.0e-11)
    assert abs(moment[0, 1, 0, 0, 0]) > 0.0
    np.testing.assert_allclose(moment[:, :, 0, 0, 0], moment[:, :, 0, 0, 0].T.conj())

    lattice = BLatDyn(crystal, dlr)
    lat_values = np.zeros(
        (norb, norb, 1, 1, crystal.nk, len(dlr.nu)),
        dtype=np.complex128,
        order="F",
    )
    lat_values[:, :, 0, 0, :, :] = values[:, :, np.newaxis, :]
    moment_lat, high_lat = lattice.Moment(lat_values)
    np.testing.assert_allclose(
        high_lat,
        np.repeat(expected_high[:, :, :, :, np.newaxis], crystal.nk, axis=4),
        atol=1.0e-11,
    )
    np.testing.assert_allclose(
        moment_lat,
        np.repeat(expected_moment[:, :, :, :, np.newaxis, :], crystal.nk, axis=4),
        atol=1.0e-11,
    )


def test_boson_loc_projects_offdiagonal_lat_preserves_offdiagonal():
    crystal = _two_orbital_crystal()
    dlr = _boson_dlr()
    norb = len(crystal.bind)
    nfreq = len(dlr.nu)
    offdiag = _boson_tail_model(dlr.nu, np.array([0.2, -0.1, 0.3, -0.05]))

    local = BLocDyn(crystal, dlr, projector=None)
    local_values = np.zeros((norb, norb, 1, 1, nfreq), dtype=np.complex128, order="F")
    local_values[0, 0, 0, 0, :] = 1.0
    local_values[1, 1, 0, 0, :] = 0.5
    local_values[0, 1, 0, 0, :] = offdiag
    local_values[1, 0, 0, 0, :] = np.conj(offdiag)

    local_out = local.CausalProjection(local_values)
    assert local_out.shape == local_values.shape
    assert np.isfortran(local_out)
    # Off-diagonal is now projected component-wise (the model is not causal
    # near nu=0, so values there legitimately change); the lower triangle is
    # the conjugate mirror and the constant diagonals are preserved.
    assert not np.allclose(local_out[0, 1, 0, 0, :], local_values[0, 1, 0, 0, :])
    np.testing.assert_allclose(
        local_out[1, 0, 0, 0, :],
        np.conj(local_out[0, 1, 0, 0, :]),
        atol=1.0e-13,
    )
    np.testing.assert_allclose(local_out[0, 0, 0, 0, :], 1.0, atol=1.0e-5)
    np.testing.assert_allclose(local_out[1, 1, 0, 0, :], 0.5, atol=1.0e-5)

    lattice = BLatDyn(crystal, dlr)
    lat_values = np.zeros(
        (norb, norb, 1, 1, crystal.nk, nfreq),
        dtype=np.complex128,
        order="F",
    )
    lat_values[0, 0, 0, 0, :, :] = 1.0
    lat_values[1, 1, 0, 0, :, :] = 0.5
    lat_values[0, 1, 0, 0, :, :] = offdiag
    lat_values[1, 0, 0, 0, :, :] = np.conj(offdiag)

    lat_out = lattice.CausalProjection(lat_values)
    assert lat_out.shape == lat_values.shape
    assert np.isfortran(lat_out)
    np.testing.assert_allclose(lat_out[0, 1, 0, 0, :, :], lat_values[0, 1, 0, 0, :, :])
    np.testing.assert_allclose(lat_out[1, 0, 0, 0, :, :], lat_values[1, 0, 0, 0, :, :])


def test_boson_loc_offdiagonal_roundtrips_real_drops_imaginary_static():
    crystal = _two_orbital_crystal()
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    norb = len(crystal.bind)
    nfreq = len(dlr.nu)

    # Causal matrix model: sign-compatible real pole weights per component plus
    # a Hermitian static matrix with a complex off-diagonal c0.
    base = _causal_coefficients(verifier)
    c0_offdiag = 0.25 - 0.15j
    local_values = np.zeros((norb, norb, 1, 1, nfreq), dtype=np.complex128, order="F")
    local_values[0, 0, 0, 0, :] = verifier.reconstruct(base) + 0.3
    local_values[1, 1, 0, 0, :] = verifier.reconstruct(0.8 * base) + 0.1
    offdiag_dyn = verifier.reconstruct(0.5 * base)
    local_values[0, 1, 0, 0, :] = offdiag_dyn + c0_offdiag
    local_values[1, 0, 0, 0, :] = np.conj(local_values[0, 1, 0, 0, :])

    local = BLocDyn(crystal, dlr, projector=None)
    local_out = local.CausalProjection(local_values)

    # Hermiticity of the output orbital matrix at every frequency.
    np.testing.assert_allclose(
        local_out[1, 0, 0, 0, :],
        np.conj(local_out[0, 1, 0, 0, :]),
        atol=1.0e-13,
    )
    # The X-combination path treats off-diagonals as real-symmetric channels:
    # Im c0 and any dynamic imaginary part are dropped.
    np.testing.assert_allclose(
        np.imag(local_out[0, 1, 0, 0, :]), 0.0, atol=1.0e-10
    )
    # The real part of an already-causal input roundtrips up to the accuracy of
    # the 5-point tail fit on the sparse DLR grid.
    np.testing.assert_allclose(
        np.real(local_out[0, 1, 0, 0, :]),
        offdiag_dyn + np.real(c0_offdiag),
        atol=2.0e-2,
    )


def _pair_tail(local, samples, **fit_options):
    pair = np.zeros((2, 2, 1, 1, samples.size), dtype=complex)
    pair[0, 1, 0, 0] = pair[1, 0, 0, 0] = samples
    moment, high, sigma = local.Moment(pair, return_sigma=True, **fit_options)
    return high[0, 1, 0, 0], np.r_[0.0, moment[0, 1, 0, 0].real], sigma[0, 1, 0, 0]


def test_boson_loc_offdiagonal_x_minus_d_on_uniform_grid():
    crystal = _two_orbital_crystal()
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    norb = len(crystal.bind)
    nu_uniform = np.asarray(dlr.MatsubaraBosonUniform(), dtype=float)
    nfreq = len(nu_uniform)
    base = _causal_coefficients(verifier)
    kernel_uniform = 0.5 * (
        verifier.basis(1j * nu_uniform) + verifier.basis(-1j * nu_uniform)
    )
    dyn0 = kernel_uniform @ base
    dyn1 = kernel_uniform @ (0.8 * base)
    dyn01 = kernel_uniform @ (0.3 * base)

    local_values = np.zeros((norb, norb, 1, 1, nfreq), dtype=np.complex128, order="F")
    local_values[0, 0, 0, 0, :] = dyn0 + 0.3
    local_values[1, 1, 0, 0, :] = dyn1 + 0.1
    local_values[0, 1, 0, 0, :] = dyn01 + 0.05
    local_values[1, 0, 0, 0, :] = np.conj(local_values[0, 1, 0, 0, :])

    local = BLocDyn(crystal, dlr, projector=None)
    out = local.CausalProjection(local_values, grid="uniform")

    raw_moment, raw_high = local.Moment(local_values, grid="uniform")
    raw_tail = np.concatenate((np.zeros_like(raw_high)[..., None], raw_moment), axis=-1)
    # Match the static split and supplied tail used by CausalProjection.
    raw_dlr = dlr.MatsubaraUniformGrid2DLR(
        local_values - raw_high[..., None], omega=nu_uniform, sign=1, tail=raw_tail
    ) + raw_high[..., None]
    d_target = np.trace(raw_dlr[:, :, 0, 0])
    x_target = d_target + (raw_dlr[0, 1, 0, 0] + raw_dlr[1, 0, 0, 0])
    d_fit = dyn0 + 0.3 + (dyn1 + 0.1)
    x_fit = d_fit + (local_values[0, 1, 0, 0] + local_values[1, 0, 0, 0])
    projector = _boson(dlr, constraint_tol=1e-8, raise_on_failure=True)
    c0x, tail_x, sigma_x = _pair_tail(local, x_fit, grid="uniform")
    c0d, tail_d, sigma_d = _pair_tail(local, d_fit, grid="uniform")
    x_projected = ProjectBosonComponentWithFallback(
        projector, x_target - c0x, tail_x, tail_sigma=sigma_x,
    ) + c0x
    d_projected = ProjectBosonComponentWithFallback(
        projector, d_target - c0d, tail_d, tail_sigma=sigma_d,
    ) + c0d

    np.testing.assert_allclose(
        out[0, 1, 0, 0], 0.5 * (x_projected - d_projected).real, atol=2e-6,
    )
    assert local._projection_cstatic[0, 1, 0, 0] == pytest.approx(0.5 * (c0x - c0d).real)
    np.testing.assert_allclose(
        out[1, 0, 0, 0, :], np.conj(out[0, 1, 0, 0, :]), atol=1.0e-13
    )


@pytest.mark.parametrize("grid", ["dlr", "uniform"])
def test_causal_pole_pair_recovers_original_real_offdiagonal(kplus_dlr, grid):
    dlr = kplus_dlr
    local = BLocDyn(_two_orbital_crystal(), dlr, projector=None)
    projector = _boson(dlr)
    weights = np.zeros(projector.rank)
    pole = np.flatnonzero(dlr.dB.get_dlr_frequencies() > 0)[0]
    weights[pole] = -0.1
    nu = dlr.nu if grid == "dlr" else dlr.MatsubaraBosonUniform()
    amplitude = np.array([[1.0, 0.25], [0.25, 0.8]])[:, :, None, None, None]
    raw = amplitude * (projector._frequency_kernel(nu) @ weights)
    expected = 0.25 * (projector.kernel @ weights)

    out = local.CausalProjection(raw, grid=grid, oddzero=True, highzero=True)

    np.testing.assert_allclose(out[0, 1, 0, 0], expected.real, rtol=0, atol=2e-6)
    np.testing.assert_array_equal(out[1, 0, 0, 0], out[0, 1, 0, 0].conj())


def test_boson_uniform_expansion_uses_transposed_conjugate():
    dlr = _boson_dlr()
    nu_uniform = dlr.MatsubaraBosonUniform(Emax=np.max(np.abs(dlr.nu)))
    nu_dlr = np.asarray(dlr.nu, dtype=float)

    poles = np.array([0.7, -0.4])
    weights = np.zeros((2, 2, poles.size), dtype=np.complex128)
    weights[0, 0] = [-0.3, -0.2]
    weights[1, 1] = [-0.25, -0.15]
    weights[0, 1] = [0.1 + 0.05j, -0.08 + 0.02j]
    weights[1, 0] = np.conj(weights[0, 1])

    def model(freq):
        z = 1j * np.asarray(freq, dtype=float)
        out = np.zeros((2, 2, 1, 1, z.size), dtype=np.complex128)
        for il, pole in enumerate(poles):
            out[:, :, 0, 0, :] += weights[:, :, il, np.newaxis] / (z - pole)
        return out

    # Pole model with a Hermitian weight matrix satisfies
    # F_ij(-nu) = conj(F_ji(+nu)) analytically, so expanding the non-negative
    # grid must reproduce the direct evaluation on the signed DLR grid.
    converted = dlr.MatsubaraUniformGrid2DLR(
        model(nu_uniform), omega=nu_uniform, sign=1
    )
    np.testing.assert_allclose(converted, model(nu_dlr), atol=1.0e-8)


@pytest.mark.parametrize("moment_sigma", [None, [1.0e-20, 1.0e-20], [0.1, 5.0]])
def test_boson_infeasible_moment_drops_to_relaxed(monkeypatch, moment_sigma):
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    target = verifier.reconstruct(_causal_coefficients(verifier))
    boson = _boson(dlr)
    # Compare the same QP; disabled moments can otherwise certify this input.
    monkeypatch.setattr(boson, "_causal_certificate", lambda *args: None)
    # This physical c2 maps to m2 > 0, outside the nonpositive-weight cone.
    infeasible_tail = np.array([0.0, 0.0, -0.5, 0.0])
    with pytest.warns(RuntimeWarning, match="hard moment constraint infeasible; dropped") as caught:
        projected = boson.project(
            target, tail_coeffs=infeasible_tail, moment_sigma=moment_sigma
        )
    assert len(caught) == 1
    assert "target m2=" in str(caught[0].message)
    assert "achieved m2=" in str(caught[0].message)
    validation = boson.last_validation
    assert validation["moment_constraint"] == "relaxed"
    assert validation["elastic"] is False
    assert validation["equality_slack"] is None
    assert validation["moment_sigma"] is None
    assert validation["moment_residual_sigma"] is None
    assert validation["valid"] is True
    assert validation["clipped"] is False
    assert validation["coefficient_violation"] <= validation["effective_tol"]
    assert validation["moment_residual"] > validation["effective_tol"]
    direct = boson.project(target, tail_coeffs=infeasible_tail, enforce_moments=False)
    np.testing.assert_allclose(projected, direct, rtol=1.0e-12, atol=1.0e-12)
    assert boson.last_validation["moment_constraint"] == "disabled"


@pytest.mark.parametrize("force_qp", [False, True])
def test_boson_feasible_moment_stays_hard_with_or_without_sigma(monkeypatch, force_qp):
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    boson = _boson(dlr)
    coefficients = -np.ones(boson.rank)
    target = verifier.reconstruct(coefficients)
    tail = _causal_tail_coeffs(verifier, coefficients)
    if force_qp:
        monkeypatch.setattr(boson, "_causal_certificate", lambda *args: None)
    projected = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        for sigma in (None, [1.0e-20, 1.0e-20]):
            projected.append(boson.project(target, tail_coeffs=tail, moment_sigma=sigma))
            validation = boson.last_validation
            assert validation["moment_constraint"] == "hard"
            assert validation["valid"] is True
            assert validation["moment_residual"] <= validation["effective_tol"]
            assert validation["skipped"] is (not force_qp)
    assert not caught
    np.testing.assert_array_equal(projected[0], projected[1])


@pytest.mark.parametrize("hard_candidate", [None, "inaccurate"])
def test_boson_retries_rejected_hard_candidate_without_changing_objective(monkeypatch, hard_candidate):
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    boson = _boson(dlr)
    coefficients = _causal_coefficients(verifier)
    target = verifier.reconstruct(coefficients)
    scale = boson._scale(target)
    calls = []

    def solve(*args):
        calls.append(args)
        if len(calls) == 1:
            return None if hard_candidate is None else np.zeros(boson.rank)
        return coefficients / scale

    monkeypatch.setattr(boson, "_solve_qp", solve)
    with pytest.warns(RuntimeWarning, match="hard moment constraint infeasible; dropped") as caught:
        projected = boson.project(target, tail_coeffs=[0.0, 0.0, -0.5, 0.0])
    assert len(caught) == 1
    assert len(calls) == 2
    assert all(hard is relaxed for hard, relaxed in zip(calls[0][:4], calls[1][:4]))
    assert calls[0][4] is not None and calls[0][5] is not None
    assert calls[1][4:6] == (None, None)
    assert calls[0][6] == calls[1][6]
    np.testing.assert_allclose(projected, target)
    assert boson.last_validation["moment_constraint"] == "relaxed"
    assert boson.last_validation["valid"] is True


@pytest.mark.parametrize("raise_on_failure", [False, True])
def test_boson_relaxed_solver_failure_keeps_raise_or_clipped_fallback(monkeypatch, raise_on_failure):
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    boson = _boson(dlr, raise_on_failure=raise_on_failure)
    target = verifier.reconstruct(_causal_coefficients(verifier))
    calls = []

    def solve(*args):
        calls.append(args)
        return np.zeros(boson.rank) if len(calls) == 1 else None

    monkeypatch.setattr(boson, "_solve_qp", solve)
    if raise_on_failure:
        with pytest.raises(RuntimeError, match="failed for all configured solvers"):
            boson.project(target, tail_coeffs=[0.0, 0.0, -0.5, 0.0])
    else:
        with pytest.warns(RuntimeWarning, match="clipped fallback") as caught:
            projected = boson.project(target, tail_coeffs=[0.0, 0.0, -0.5, 0.0])
        assert len(caught) == 2
        assert boson.last_validation["clipped"] is True
        assert boson.last_validation["moment_constraint"] == "relaxed"
        assert boson.last_validation["valid"] is True
        assert np.all(np.isfinite(projected))
    assert len(calls) == 2
    assert calls[1][4:6] == (None, None)


def test_boson_nondecaying_offset_is_split_and_dropped():
    # BWeiss scenario: the caller's highzero convention pins c0 = 0, but CTQMC
    # noise through the Dyson equation leaves a constant contamination.  The
    # projector must split the non-decaying offset off, warn, and DISCARD it
    # from the output instead of raising the old tail-decay gate.
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    base = _causal_coefficients(verifier)
    clean = verifier.reconstruct(base)
    # the offset must exceed tail_tol (default 0.1) relative to the data
    # magnitude (~13.6 here) for the non-decay detector to fire
    offset = 3.0
    contaminated = clean + offset

    boson = _boson(dlr)
    # honest decaying moments of the clean data, but c0 forced to 0
    m2_internal = float((boson.moment_rows @ base)[0])
    tail = np.array([0.0, 0.0, -m2_internal, 0.0])

    with pytest.warns(RuntimeWarning, match="DISCARDED"):
        out = boson.project(contaminated, tail_coeffs=tail)

    validation = boson.last_validation
    assert validation["tail_ratio"] > boson.tail_tol
    # the dropped offset is reported and matches the injected contamination
    assert abs(validation["c0_dropped"]) == pytest.approx(offset, abs=0.3)
    # the output is purely decaying: with highzero c0 = 0 nothing constant
    # is re-added, so the largest-|nu| values are small versus the maximum
    tail_idx = np.argsort(np.abs(boson.output_omega))[-2:]
    assert np.max(np.abs(out[tail_idx])) < boson.tail_tol * np.max(np.abs(out))
    # and the decaying part still tracks the clean causal data
    relative = np.linalg.norm(out - clean) / np.linalg.norm(clean)
    assert relative < 5.0e-2


def test_boson_loc_spin_offdiagonal_blocks_pass_through():
    dlr = _boson_dlr()
    crystal = Crystal(
        {
            "RVec": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "Basis": [[[0, 0, 0], 1]],
            "NSpin": 2,
            "NElec": 1.0,
            "KGrid": [2, 1, 1],
        }
    )
    nfreq = len(dlr.nu)
    spin_offdiag = _boson_tail_model(dlr.nu, np.array([0.05, 0.02, 0.1, 0.0]))

    local = BLocDyn(crystal, dlr, projector=None)
    values = np.zeros((1, 1, 2, 2, nfreq), dtype=np.complex128, order="F")
    values[0, 0, 0, 0, :] = 1.0
    values[0, 0, 1, 1, :] = 0.5
    values[0, 0, 0, 1, :] = spin_offdiag
    values[0, 0, 1, 0, :] = np.conj(spin_offdiag)

    out = local.CausalProjection(values)
    np.testing.assert_allclose(out[0, 0, 0, 1, :], values[0, 0, 0, 1, :])
    np.testing.assert_allclose(out[0, 0, 1, 0, :], values[0, 0, 1, 0, :])


def test_invalid_tail_tol_is_rejected():
    dlr = _boson_dlr()
    with pytest.raises(ValueError, match="tail_tol"):
        _boson(dlr, tail_tol=0.0)
    with pytest.raises(ValueError, match="tail_tol"):
        _boson(dlr, tail_tol=-1.0)


def test_boson_moment_restricted_fit_recovers_pure_c2():
    crystal = _single_band_crystal()
    dlr = _boson_dlr()
    c2 = 1.7
    values = _boson_tail_model(dlr.nu, np.array([0.0, 0.0, c2, 0.0]))

    local = BLocDyn(crystal, dlr, projector=None)
    local_values = np.zeros((1, 1, 1, 1, len(dlr.nu)), dtype=np.complex128, order="F")
    local_values[0, 0, 0, 0, :] = values
    moment, high = local.Moment(local_values, oddzero=True, highzero=True)

    np.testing.assert_allclose(high[0, 0, 0, 0], 0.0, atol=1.0e-14)
    np.testing.assert_allclose(moment[0, 0, 0, 0, 0], 0.0, atol=1.0e-14)
    np.testing.assert_allclose(moment[0, 0, 0, 0, 1], c2, atol=1.0e-12)
    np.testing.assert_allclose(moment[0, 0, 0, 0, 2], 0.0, atol=1.0e-14)

    # Single flags restrict only their own columns.
    moment_h, high_h = local.Moment(local_values, highzero=True)
    np.testing.assert_allclose(high_h[0, 0, 0, 0], 0.0, atol=1.0e-14)
    np.testing.assert_allclose(moment_h[0, 0, 0, 0, 1], c2, atol=1.0e-10)
    moment_o, high_o = local.Moment(local_values, oddzero=True)
    np.testing.assert_allclose(moment_o[0, 0, 0, 0, 0], 0.0, atol=1.0e-14)
    np.testing.assert_allclose(moment_o[0, 0, 0, 0, 2], 0.0, atol=1.0e-14)
    np.testing.assert_allclose(moment_o[0, 0, 0, 0, 1], c2, atol=1.0e-10)


def test_boson_loc_positive_chi_projection_roundtrips():
    # chi convention: non-negative pole weights (coefficient_sign=+1) and a
    # strictly decaying tail (no constant, no odd moments).
    crystal = _single_band_crystal()
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    pos_coeff = -_causal_coefficients(verifier)
    assert np.all(pos_coeff >= 0.0)
    target = verifier.reconstruct(pos_coeff)

    local = BLocDyn(crystal, dlr, projector=None)
    local_values = np.zeros((1, 1, 1, 1, len(dlr.nu)), dtype=np.complex128, order="F")
    local_values[0, 0, 0, 0, :] = target

    out = local.CausalProjection(
        local_values, coefficient_sign=1, oddzero=True, highzero=True
    )

    np.testing.assert_allclose(out[0, 0, 0, 0, :], target, atol=2.0e-2)
    np.testing.assert_allclose(np.imag(out[0, 0, 0, 0, :]), 0.0, atol=1.0e-10)
    assert np.all(np.real(out[0, 0, 0, 0, :]) > 0.0)


def test_boson_loc_highzero_output_is_strictly_decaying():
    # A large constant fails the projector's tail-decay guard under highzero
    # (fallback returns the input), so contaminate with a noise-level offset
    # that stays below the guard and assert the structural property instead:
    # with highzero the output lies exactly in the decaying pole span, while
    # the default path carries the constant, which the span cannot represent.
    crystal = _single_band_crystal()
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    pos_coeff = -_causal_coefficients(verifier)
    target = verifier.reconstruct(pos_coeff)

    tail_idx = np.argsort(np.abs(np.asarray(dlr.nu, dtype=float)))[-2:]
    scale = float(np.max(np.abs(target)))
    tail_frac = float(np.max(np.abs(target[tail_idx]))) / scale
    offset = (0.08 - tail_frac) * scale
    assert offset > 0.0
    contaminated = target + offset

    local = BLocDyn(crystal, dlr, projector=None)
    local_values = np.zeros((1, 1, 1, 1, len(dlr.nu)), dtype=np.complex128, order="F")
    local_values[0, 0, 0, 0, :] = contaminated

    def pole_residual(values):
        coeff = verifier.fit(values)
        return float(np.linalg.norm(values - verifier.reconstruct(coeff)))

    # Default behavior splits and preserves the constant at the tail; the
    # resulting channel is NOT representable by decaying poles alone.
    kept = local.CausalProjection(local_values, coefficient_sign=1)
    np.testing.assert_allclose(
        np.real(kept[0, 0, 0, 0, tail_idx]), offset, atol=0.1 * offset
    )
    kept_residual = pole_residual(kept[0, 0, 0, 0, :])

    # highzero skips the c0 split entirely: the output is a pure pole sum,
    # hence strictly decaying beyond the grid.
    cleaned = local.CausalProjection(
        local_values, coefficient_sign=1, oddzero=True, highzero=True
    )
    cleaned_residual = pole_residual(cleaned[0, 0, 0, 0, :])
    assert cleaned_residual < 1.0e-6 * np.linalg.norm(cleaned)
    assert kept_residual > 100.0 * max(cleaned_residual, 1.0e-12)


def test_bweiss_like_projection_handles_nondecaying_contamination(monkeypatch):
    # BWeiss.Cal path end-to-end: 5D cf on the uniform grid with
    # oddzero+highzero, coefficient_sign=-1 and constraint_tol="auto".  A
    # non-decaying contamination (CTQMC noise through the Dyson equation)
    # must be split off and DISCARDED with a warning, and every output
    # channel must be a causal decaying pole sum — the raw non-causal data
    # never passes through.
    crystal = _single_band_crystal()
    dlr = _boson_dlr()
    covering = dlr.MatsubaraBosonUniform(Emax=np.max(np.abs(dlr.nu)))
    monkeypatch.setattr(dlr, "MatsubaraBosonUniform", lambda: covering)
    verifier = _BosonVerifier(dlr)
    base = _causal_coefficients(verifier)
    nu_uniform = np.asarray(dlr.MatsubaraBosonUniform(), dtype=float)
    kernel_uniform = 0.5 * (
        verifier.basis(1j * nu_uniform) + verifier.basis(-1j * nu_uniform)
    )
    clean_uniform = kernel_uniform @ base
    offset = 0.2 * float(np.max(np.abs(clean_uniform)))
    contaminated = clean_uniform + offset

    local = BLocDyn(crystal, dlr, projector=None)
    vals = np.zeros((1, 1, 1, 1, len(nu_uniform)), dtype=np.complex128, order="F")
    vals[0, 0, 0, 0, :] = contaminated

    with pytest.warns(RuntimeWarning, match="DISCARDED"):
        out = local.CausalProjection(
            vals,
            grid="uniform",
            coefficient_sign=-1,
            oddzero=True,
            highzero=True,
            constraint_tol="auto",
        )

    assert out.shape == (1, 1, 1, 1, len(dlr.nu))
    assert np.all(np.isfinite(out))
    # highzero: the output is a pure decaying pole sum — the discarded offset
    # never re-enters.  (Sign causality of the weights is covered by the
    # projector unit tests; the reflection-symmetric kernel is rank-deficient
    # across +-omega pairs, so a naive refit cannot resolve weight signs.)
    channel = out[0, 0, 0, 0, :]
    coeff = verifier.fit(channel)
    span_residual = float(
        np.linalg.norm(channel - verifier.reconstruct(coeff))
    )
    assert span_residual < 1.0e-6 * max(float(np.linalg.norm(channel)), 1.0)
    # the contamination is gone from the tail: largest-|nu| values are small
    tail_idx = np.argsort(np.abs(np.asarray(dlr.nu, dtype=float)))[-2:]
    assert np.max(np.abs(channel[tail_idx])) < 0.1 * np.max(np.abs(channel))
    # the projected channel tracks the clean data decisively better than the
    # unprojected contamination would (the strong offset also biases the
    # restricted c2 fit, so exact recovery is not attainable here — the
    # production-accuracy claim is validated on real glob.h5 data instead)
    clean_dlr = verifier.reconstruct(base)
    relative = np.linalg.norm(channel - clean_dlr) / np.linalg.norm(clean_dlr)
    unprojected = np.linalg.norm(
        (clean_dlr + offset) - clean_dlr
    ) / np.linalg.norm(clean_dlr)
    assert relative < 0.6 * unprojected


def test_boson_loc_positive_chi_offdiag_x_path_preserves_input():
    # The off-diagonal component alone has the wrong sign for A_l >= 0, but
    # the X combination has non-negative weight and can be projected directly.
    crystal = _two_orbital_crystal()
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    norb = len(crystal.bind)
    nfreq = len(dlr.nu)
    pos_coeff = -_causal_coefficients(verifier)

    local_values = np.zeros((norb, norb, 1, 1, nfreq), dtype=np.complex128, order="F")
    local_values[0, 0, 0, 0, :] = verifier.reconstruct(pos_coeff)
    local_values[1, 1, 0, 0, :] = verifier.reconstruct(0.8 * pos_coeff)
    # Negative weights give physical c2 > 0, infeasible under A_l >= 0.
    local_values[0, 1, 0, 0, :] = verifier.reconstruct(-0.5 * pos_coeff)
    local_values[1, 0, 0, 0, :] = np.conj(local_values[0, 1, 0, 0, :])

    local = BLocDyn(crystal, dlr, projector=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = local.CausalProjection(
            local_values, coefficient_sign=1, oddzero=True, highzero=True
        )

    runtime_warnings = [
        warn for warn in caught if issubclass(warn.category, RuntimeWarning)
    ]
    assert runtime_warnings == []
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(
        out[1, 0, 0, 0, :], np.conj(out[0, 1, 0, 0, :]), atol=1.0e-13
    )
    np.testing.assert_allclose(
        out[0, 0, 0, 0, :], local_values[0, 0, 0, 0, :], atol=2.0e-2
    )
    np.testing.assert_allclose(
        out[1, 1, 0, 0, :], local_values[1, 1, 0, 0, :], atol=2.0e-2
    )
    np.testing.assert_allclose(
        out[0, 1, 0, 0, :], local_values[0, 1, 0, 0, :], atol=2.0e-2
    )


@pytest.mark.parametrize("failure", ["all", "x_only", "d_only"])
def test_boson_loc_offdiagonal_falls_back_per_pair_channel(monkeypatch, failure):
    crystal = _two_orbital_crystal()
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    nfreq = len(dlr.nu)
    base = _causal_coefficients(verifier)

    values = np.zeros((2, 2, 1, 1, nfreq), dtype=np.complex128, order="F")
    values[0, 0, 0, 0, :] = verifier.reconstruct(base) + 0.2
    values[1, 1, 0, 0, :] = verifier.reconstruct(0.8 * base) + 0.1
    values[0, 1, 0, 0, :] = verifier.reconstruct(0.2 * base) + 0.05
    values[1, 0, 0, 0, :] = np.conj(values[0, 1, 0, 0, :])

    fallback = np.zeros_like(values)
    fallback[0, 0, 0, 0, :] = verifier.reconstruct(0.4 * base) + 0.7
    fallback[1, 1, 0, 0, :] = verifier.reconstruct(0.6 * base) + 0.4
    fallback[0, 1, 0, 0, :] = verifier.reconstruct(0.1 * base) + (0.25 - 0.3j)
    fallback[1, 0, 0, 0, :] = np.conj(fallback[0, 1, 0, 0, :])
    fallback_static = np.array([[0.7, 0.25 - 0.3j], [0.25 + 0.3j, 0.4]])[:, :, None, None]

    fail_calls = {"all": {1, 2, 3, 4}, "x_only": {3}, "d_only": {4}}[failure]
    calls = []

    def fail_selected(self, target, **kwargs):
        calls.append(target.copy())
        if len(calls) in fail_calls:
            raise RuntimeError("forced QP failure")
        return target.copy()

    monkeypatch.setattr(CausalBosonProjector, "project", fail_selected)
    local = BLocDyn(crystal, dlr, projector=None)
    with pytest.warns(RuntimeWarning, match="previous iteration"):
        out = local.CausalProjection(values, fallback_matrix=fallback, fallback_static=fallback_static)

    assert len(calls) == 4
    raw_x = values[:, :, 0, 0].sum(axis=(0, 1))
    raw_d = np.trace(values[:, :, 0, 0])
    x = fallback[:, :, 0, 0].sum(axis=(0, 1)) if 3 in fail_calls else raw_x
    d = np.trace(fallback[:, :, 0, 0]) if 4 in fail_calls else raw_d
    c0x = fallback_static.sum() if 3 in fail_calls else _pair_tail(local, raw_x)[0]
    c0d = np.trace(fallback_static[:, :, 0, 0]) if 4 in fail_calls else _pair_tail(local, raw_d)[0]
    diag = fallback if failure == "all" else values
    np.testing.assert_allclose(out[0, 0, 0, 0], diag[0, 0, 0, 0])
    np.testing.assert_allclose(out[1, 1, 0, 0], diag[1, 1, 0, 0])
    np.testing.assert_allclose(out[0, 1, 0, 0], 0.5 * (x - d).real)
    np.testing.assert_array_equal(out[1, 0, 0, 0], out[0, 1, 0, 0].conj())
    np.testing.assert_allclose(local._projection_cstatic[0, 1, 0, 0], 0.5 * (c0x - c0d).real)
    assert local._projection_cstatic[1, 0, 0, 0] == local._projection_cstatic[0, 1, 0, 0]


def _raise_runtime(*args, **kwargs):
    raise RuntimeError("forced QP failure")


def test_component_fallback_prefers_previous_iteration_channel(monkeypatch):
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    projector = _boson(dlr, raise_on_failure=True)
    monkeypatch.setattr(projector, "project", _raise_runtime)

    target = verifier.reconstruct(_causal_coefficients(verifier))
    previous = verifier.reconstruct(0.5 * _causal_coefficients(verifier))

    with pytest.warns(RuntimeWarning, match="previous iteration"):
        out = ProjectBosonComponentWithFallback(
            projector,
            target,
            np.zeros(4),
            fallback_channel=previous,
        )
    np.testing.assert_allclose(out, previous)
    assert out is not previous


def test_component_fallback_clipped_when_no_previous(monkeypatch):
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    projector = _boson(dlr, raise_on_failure=True)
    monkeypatch.setattr(projector, "project", _raise_runtime)

    # Causal (negative-weight) target: the clipped regularized fit keeps most
    # of the weight, so the clipped fallback is the right answer.
    target = verifier.reconstruct(_causal_coefficients(verifier))
    with pytest.warns(RuntimeWarning, match="clipped fallback"):
        out = ProjectBosonComponentWithFallback(projector, target, np.zeros(4))
    assert np.linalg.norm(out) > 1.0e-3 * np.linalg.norm(target)
    assert not np.allclose(out, target)


def test_component_fallback_degenerate_clipping_returns_unprojected(monkeypatch):
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    projector = _boson(dlr, raise_on_failure=True)
    monkeypatch.setattr(projector, "project", _raise_runtime)

    # Positive-weight target under the A_l <= 0 constraint: clipping removes
    # every coefficient and the clipped output collapses to ~0.  The guard
    # must return the unprojected channel instead of zeros (the dyn.json
    # zero-output regression).
    target = verifier.reconstruct(-_causal_coefficients(verifier))
    with pytest.warns(RuntimeWarning, match="UNPROJECTED"):
        out = ProjectBosonComponentWithFallback(projector, target, np.zeros(4))
    np.testing.assert_allclose(out, target)


def test_causal_projection_uses_fallback_matrix_on_component_failure(monkeypatch):
    crystal = _single_band_crystal()
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    nfreq = len(dlr.nu)

    values = np.zeros((1, 1, 1, 1, nfreq), dtype=np.complex128, order="F")
    values[0, 0, 0, 0, :] = verifier.reconstruct(_causal_coefficients(verifier))
    fallback = np.zeros_like(values)
    fallback[0, 0, 0, 0, :] = verifier.reconstruct(
        0.3 * _causal_coefficients(verifier)
    ) + 0.7

    monkeypatch.setattr(CausalBosonProjector, "project", _raise_runtime)
    local = BLocDyn(crystal, dlr, projector=None)
    with pytest.warns(RuntimeWarning, match="previous iteration"):
        out = local.CausalProjection(values, fallback_matrix=fallback)

    # The c0 subtracted from the fallback channel is re-added afterwards, so
    # the full previous-iteration channel round-trips exactly.
    np.testing.assert_allclose(out, fallback)


def test_causal_projection_ignores_fallback_matrix_on_success():
    crystal = _single_band_crystal()
    dlr = _boson_dlr()
    verifier = _BosonVerifier(dlr)
    nfreq = len(dlr.nu)

    values = np.zeros((1, 1, 1, 1, nfreq), dtype=np.complex128, order="F")
    values[0, 0, 0, 0, :] = verifier.reconstruct(_causal_coefficients(verifier))
    fallback = np.full_like(values, 123.0)

    local = BLocDyn(crystal, dlr, projector=None)
    out = local.CausalProjection(values, fallback_matrix=fallback)

    assert not np.allclose(out, fallback)
    np.testing.assert_allclose(out, values, atol=2.0e-2)


def test_causal_projection_rejects_fallback_matrix_shape_mismatch():
    crystal = _single_band_crystal()
    dlr = _boson_dlr()
    nfreq = len(dlr.nu)

    values = np.zeros((1, 1, 1, 1, nfreq), dtype=np.complex128, order="F")
    bad = np.zeros((1, 1, 1, 1, nfreq + 1), dtype=np.complex128, order="F")

    local = BLocDyn(crystal, dlr, projector=None)
    with pytest.raises(ValueError, match="fallback_matrix shape"):
        local.CausalProjection(values, fallback_matrix=bad)


@pytest.mark.parametrize('sign', [-1, 1])
def test_exact_zero_bypasses_qp_and_resets_diagnostics(monkeypatch, sign):
    dlr = _boson_dlr()
    projector = _boson(dlr, coefficient_sign=sign, output_omega=dlr.nu[::2])
    monkeypatch.setattr(projector, '_solve_qp', lambda *args: pytest.fail('zero reached QP'))
    projector.last_solver = 'stale'
    target = np.zeros(len(dlr.nu), dtype=np.complex128)
    out = projector.project(target, tail_coeffs=np.zeros(4), moment_sigma=np.zeros(2))
    assert out.dtype == np.complex128 and out.shape == dlr.nu[::2].shape
    assert np.all(out == 0) and np.all(projector.last_coefficients == 0)
    assert projector.last_solver is None
    assert projector.last_validation['skip_reason'] == 'zero'
    assert projector.check(target, moments={'m1':0, 'm2':0}).causal
    assert projector.last_validation['skip_reason'] == 'zero'


@pytest.mark.parametrize('kwargs', [
    {'tail_coeffs':[0,0,0]}, {'tail_coeffs':[0,0,0,np.nan]},
    {'moments':{'m1':np.nan}}, {'moments':{'m2':np.inf}},
    {'moment_sigma':[-1,0]}, {'moment_sigma':[np.nan,0]},
    {'moment_sigma':[0,0,0]},
])
def test_zero_still_validates_arguments(kwargs):
    dlr = _boson_dlr()
    projector = _boson(dlr)
    target = np.zeros(len(dlr.nu))
    with pytest.raises(ValueError):
        projector.project(target, **kwargs)
    with pytest.raises(ValueError):
        projector.check(target, **kwargs)


@pytest.mark.parametrize('scale', [0, -1, np.nan, np.inf])
def test_zero_still_validates_scale(scale):
    dlr = _boson_dlr()
    with pytest.raises(ValueError):
        _boson(dlr).project(np.zeros(len(dlr.nu)), scale=scale)


@pytest.mark.parametrize('tail', [[0,0,1,0], [0,1,0,0], [1,0,0,0], [0,0,0,1]])
def test_zero_with_nonzero_supplied_tail_does_not_skip(monkeypatch, tail):
    dlr = _boson_dlr()
    projector = _boson(dlr, tail_tol=2)
    def qp_entered(*args):
        raise RuntimeError('QP entered')
    monkeypatch.setattr(projector, '_solve_qp', qp_entered)
    with pytest.raises(RuntimeError, match='QP entered'):
        projector.project(np.zeros(len(dlr.nu)), tail_coeffs=tail)
    assert not projector.last_validation.get('skipped', False)


def test_tiny_nonzero_is_not_zero(monkeypatch):
    dlr = _boson_dlr()
    projector = _boson(dlr, tail_tol=2)
    target = np.full(len(dlr.nu), 1e-20)
    assert projector._validate_target(target) == 1.0
    def qp_entered(*args):
        raise RuntimeError('QP entered')
    monkeypatch.setattr(projector, '_solve_qp', qp_entered)
    with pytest.raises(RuntimeError, match='QP entered'):
        projector.project(target, tail_coeffs=np.zeros(4))


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('reflection', [False, True])
@pytest.mark.parametrize('amplitude', [1., 1e-20])
def test_certificate_uses_only_lu_and_preserves_input(monkeypatch, sign, reflection, amplitude):
    dlr = _boson_dlr()
    p = _boson(dlr, coefficient_sign=sign, reflection_symmetry=reflection)
    coeff = sign * amplitude * np.ones(p.rank)
    target = p.kernel @ coeff
    moments = {'m1':0., 'm2':float((p.moment_rows @ coeff)[-1])}
    if not reflection:
        moments['m1'] = float((p.moment_rows @ coeff)[0])
    def forbidden(*args, **kwargs):
        pytest.fail('certificate used QP, least squares, or check')
    monkeypatch.setattr(p, '_solve_qp', forbidden)
    monkeypatch.setattr(p, '_fit_coefficients', forbidden)
    monkeypatch.setattr(p, 'check', forbidden)
    out = p.project(target, moments=moments)
    np.testing.assert_array_equal(out, target)
    assert out is not target
    assert p.last_validation['skip_reason'] == 'causal_certificate'
    assert np.all(sign * p.last_coefficients >= 0)
    assert p.last_validation['moment_residual'] <= p.last_validation['effective_tol']


@pytest.mark.parametrize('grid', ['reversed', 'uniform', 'positive'])
def test_certificate_interpolation_and_output_grid(monkeypatch, grid):
    dlr = _boson_dlr()
    source = dlr.nu[::-1] if grid == 'reversed' else dlr.MatsubaraBosonUniformFull(Emax=np.max(np.abs(dlr.nu)))
    if grid == 'positive':
        source = dlr.MatsubaraBosonUniform(Emax=np.max(np.abs(dlr.nu)))
    p = CausalBosonProjector(d=dlr.dB, beta=dlr.beta, fit_omega=source,
                            output_omega=dlr.nu[::2], reflection_symmetry=True)
    coeff = -np.ones(p.rank)
    target = p.kernel @ coeff
    def forbidden(*args):
        pytest.fail('causal interpolation reached QP')
    monkeypatch.setattr(p, '_solve_qp', forbidden)
    out = p.project(target, moments={'m2':float((p.moment_rows @ coeff)[0])})
    assert p.last_validation['skip_reason'] == 'causal_certificate'
    np.testing.assert_array_equal(out, p.output_kernel @ p.last_coefficients)
    np.testing.assert_allclose(out, p.output_kernel @ coeff, rtol=p.fit_tol, atol=0)


@pytest.mark.parametrize('failure', ['sign', 'tiny_sign', 'nonfinite', 'reproduction',
                                    'imaginary', 'moments', 'offset', 'coverage', 'positive_no_symmetry'])
def test_certificate_failure_enters_existing_qp(monkeypatch, failure):
    dlr = _boson_dlr()
    source = dlr.nu
    if failure == 'coverage':
        source = np.sort(source)[1:-1]
    if failure == 'positive_no_symmetry':
        source = dlr.MatsubaraBosonUniform()
    p = CausalBosonProjector(d=dlr.dB, beta=dlr.beta, fit_omega=source,
                            reflection_symmetry=failure != 'positive_no_symmetry')
    coeff = -np.ones(p.rank)
    target = p.kernel @ coeff
    moments = {'m1':0., 'm2':float((p.moment_rows @ coeff)[-1])}
    if failure == 'moments':
        moments['m2'] += 1.
    if failure == 'offset':
        target += 2 * np.max(np.abs(target))
    if failure in ['sign', 'tiny_sign', 'nonfinite', 'reproduction', 'imaginary']:
        bad = coeff.astype(complex)
        if failure == 'sign': bad[0] = 1
        if failure == 'tiny_sign': bad[0] = 1e-30
        if failure == 'nonfinite': bad[0] = np.nan
        if failure == 'reproduction': bad *= 2
        if failure == 'imaginary':
            target = target.astype(complex) * (1 + .1j)
            bad *= 1 + .1j
        monkeypatch.setattr(DLR, '_matsubara_nodes_to_coefficients', lambda *args: bad)
    def qp_entered(*args):
        raise RuntimeError('QP entered')
    monkeypatch.setattr(p, '_solve_qp', qp_entered)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        with pytest.raises(RuntimeError, match='QP entered'):
            p.project(target, moments=moments, moment_sigma=[1e6,1e6])
    assert not p.last_validation.get('skipped', False)


def test_certificate_ignores_only_disabled_moments(monkeypatch):
    dlr = _boson_dlr()
    p = _boson(dlr)
    target = p.kernel @ -np.ones(p.rank)
    monkeypatch.setattr(p, '_solve_qp', lambda *args: pytest.fail('QP called'))
    np.testing.assert_array_equal(p.project(target, moments={'m2':1e6}, enforce_moments=False), target)
    assert p.last_validation['skip_reason'] == 'causal_certificate'


def test_rank_deficient_dlr_certificate_never_falsely_skips():
    dlr = DLR({'beta':20., 'cutoff':8., 'eps':1e-8, 'symmetry':False})
    p = _boson(dlr)
    assert np.linalg.matrix_rank(np.vstack([p.kernel.real, p.kernel.imag])) < p.rank
    coeff = -np.ones(p.rank)
    target = p.kernel @ coeff
    out = p.project(target, moments={'m2':float((p.moment_rows @ coeff)[0])})
    if p.last_validation['skipped']:
        np.testing.assert_array_equal(out, target)
        assert np.all(p.last_coefficients <= 0)
        residual = np.linalg.norm(p.kernel @ p.last_coefficients-target)/np.linalg.norm(target)
        assert residual <= p.fit_tol
        assert p.last_validation['moment_residual'] <= p.last_validation['effective_tol']
    else:
        assert p.last_solver is not None


@pytest.mark.parametrize("grid", ["dlr", "uniform"])
def test_x_and_d_targets_and_tails_use_raw_diagonals(monkeypatch, grid):
    dlr = _boson_dlr()
    local = BLocDyn(_two_orbital_crystal(), dlr, projector=None)
    nu = dlr.nu if grid == "dlr" else dlr.MatsubaraBosonUniform()
    raw = np.zeros((2, 2, 1, 1, len(nu)), dtype=complex)
    raw[0, 0, 0, 0] = 0.4 + 1 / (1 + nu**2)
    raw[1, 1, 0, 0] = 0.2 + 0.8 / (0.5 + nu**2)
    raw[0, 1, 0, 0] = 0.1j + 0.1 / (2 + nu**2)
    raw[1, 0, 0, 0] = raw[0, 1, 0, 0].conj()
    fit_options = dict(grid=grid, oddzero=True, tail_points=5, tail_log_spaced=False)
    scales = (0.7, 1.3, 0.9, 0.6)
    calls = []

    def project(self, target, **kwargs):
        calls.append((target.copy(), kwargs))
        return target * scales[len(calls) - 1]

    monkeypatch.setattr(CausalBosonProjector, "project", project)
    out = local.CausalProjection(raw, **fit_options)

    moment, high = local.Moment(raw, **fit_options)
    raw_dlr = raw
    if grid == "uniform":
        tail = np.concatenate((np.zeros_like(high)[..., None], moment), axis=-1)
        raw_dlr = dlr.MatsubaraUniformGrid2DLR(
            raw - high[..., None], omega=nu, sign=1, oddzero=True, highzero=True, tail=tail,
        ) + high[..., None]

    assert len(calls) == 4
    for index in range(2):
        channel = (index, index, 0, 0)
        c0 = high[channel]
        np.testing.assert_array_equal(out[channel], scales[index] * (raw_dlr[channel] - c0) + c0)

    d_fit = np.trace(raw[:, :, 0, 0])
    cross_fit = raw[0, 1, 0, 0] + raw[1, 0, 0, 0]
    d_target = np.trace(raw_dlr[:, :, 0, 0])
    cross_target = raw_dlr[0, 1, 0, 0] + raw_dlr[1, 0, 0, 0]
    projected = []
    for index, target, fit in ((2, d_target + cross_target, d_fit + cross_fit), (3, d_target, d_fit)):
        c0, tail, sigma = _pair_tail(local, fit, **fit_options)
        recorded_target, kwargs = calls[index]
        np.testing.assert_array_equal(recorded_target, target - c0)
        np.testing.assert_array_equal(kwargs["tail_coeffs"], tail)
        np.testing.assert_array_equal(kwargs["moment_sigma"], sigma[1:3])
        projected.append(scales[index] * (target - c0) + c0)

    np.testing.assert_array_equal(out[0, 1, 0, 0], 0.5 * (projected[0] - projected[1]).real)


@pytest.mark.parametrize('grid', ['dlr', 'uniform'])
@pytest.mark.parametrize('sign', [-1, 1])
def test_one_nonzero_diagonal_preserves_structural_zero_pairs(monkeypatch, grid, sign):
    dlr = _boson_dlr()
    local = BLocDyn(_two_orbital_crystal(), dlr, projector=None)
    nu = dlr.nu if grid == 'dlr' else dlr.MatsubaraBosonUniform()
    raw = np.zeros((2,2,1,1,len(nu)), dtype=complex)
    raw[0,0,0,0] = -sign / (1 + nu**2)
    original_project, original_moment = CausalBosonProjector.project, local.Moment
    projects, fits = [], []
    def project(self, target, **kwargs):
        projects.append(target.copy())
        return original_project(self, target, **kwargs)
    def moment(values, **kwargs):
        fits.append(values.copy())
        return original_moment(values, **kwargs)
    monkeypatch.setattr(CausalBosonProjector, 'project', project)
    monkeypatch.setattr(local, 'Moment', moment)
    out = local.CausalProjection(raw, grid=grid, coefficient_sign=sign, oddzero=True, highzero=True)
    assert len(projects) == 2 and len(fits) == 1
    assert np.all(out[0,1] == 0) and np.all(out[1,0] == 0) and np.all(out[1,1] == 0)
    assert np.any(out[0,0] != 0)


@pytest.mark.parametrize('nonzero', ['raw', 'moment', 'constant'])
def test_structural_zero_guard_requires_all_cross_data_zero(monkeypatch, nonzero):
    dlr = _boson_dlr()
    local = BLocDyn(_two_orbital_crystal(), dlr, projector=None)
    raw = np.zeros((2,2,1,1,len(dlr.nu)), dtype=complex)
    raw[0,0,0,0] = 1/(1+dlr.nu**2)
    if nonzero == 'raw':
        raw[1,0,0,0] = 1e-20/(1+dlr.nu**2)
    original_moment = local.Moment
    fits, calls = [], []
    def moment(values, **kwargs):
        m,h,s = original_moment(values, **kwargs)
        if not fits:
            if nonzero == 'moment': m[1,0,0,0,1] = 1e-20
            if nonzero == 'constant': h[1,0,0,0] = 1e-20
        fits.append(values)
        return m,h,s
    def project(self, target, **kwargs):
        calls.append(target)
        return target.copy()
    monkeypatch.setattr(local, 'Moment', moment)
    monkeypatch.setattr(CausalBosonProjector, 'project', project)
    local.CausalProjection(raw)
    assert len(calls) == 4 and len(fits) == 3


def test_equal_x_and_d_project_to_exact_zero_cross_channel(monkeypatch, kplus_dlr):
    dlr = kplus_dlr
    local = BLocDyn(_two_orbital_crystal(), dlr, projector=None)
    raw = np.zeros((2, 2, 1, 1, len(dlr.nu)), dtype=complex)
    raw[0, 0, 0, 0] = -0.4 / (1.0 + dlr.nu**2)
    raw[1, 1, 0, 0] = -0.7 / (0.5 + dlr.nu**2)
    original_moment = local.Moment
    original_project = CausalBosonProjector.project
    projected = []

    def moment(samples, **kwargs):
        coefficients, high, sigma = original_moment(samples, **kwargs)
        if samples is raw:
            # Force the non-structural path without changing the raw cross channel.
            coefficients[0, 1, 0, 0, 1] = coefficients[1, 0, 0, 0, 1] = 1e-20
        return coefficients, high, sigma

    def project(self, target, **kwargs):
        value = original_project(self, target, **kwargs)
        projected.append(value.copy())
        return value

    monkeypatch.setattr(local, "Moment", moment)
    monkeypatch.setattr(CausalBosonProjector, "project", project)
    out = local.CausalProjection(raw, oddzero=True, highzero=True)

    assert len(projected) == 4
    assert projected[2].tobytes() == projected[3].tobytes()
    np.testing.assert_array_equal(out[0, 1], 0)
    np.testing.assert_array_equal(out[1, 0], 0)
    assert local._projection_cstatic[0, 1, 0, 0] == 0
