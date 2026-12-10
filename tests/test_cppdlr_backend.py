"""Analytic functions independent of either backend's selected nodes."""

import numpy as np
import pytest
from pycppdlr import PairedBoson

from QAssemble.utility.DLR import CppdlrDLR


@pytest.fixture(scope="module", params=[(-1, False), (-1, True), (1, False), (1, True)])
def basis(request):
    xi, symmetry = request.param
    return CppdlrDLR(100, 1e-14, xi, symmetry)


def time_values(u, poles, weights):
    u = np.asarray(u)
    kernel = np.column_stack([
        np.exp(-u * w) / (1 + np.exp(-w)) if w >= 0 else
        np.exp((1 - u) * w) / (1 + np.exp(w)) for w in poles
    ])
    return np.einsum("nx,x...->n...", kernel, weights)


def frequency_values(z, poles, weights, beta, xi, *, evaluation=False):
    if xi == 1:
        nonzero = poles != 0
        kernel = np.zeros((z.size, poles.size), dtype=complex)
        x = poles[nonzero] / beta
        kernel[:, nonzero] = (1 / (z[:, None] + x) if evaluation else
                              -1 / (z[:, None] - x)) * np.tanh(poles[nonzero] / 2)
        kernel[np.ix_(z == 0, ~nonzero)] = beta / 2
    else:
        kernel = 1 / (z[:, None] + poles / beta) if evaluation else -1 / (z[:, None] - poles / beta)
    out = np.einsum("nx,x...->n...", kernel, weights)
    if out.ndim == 3:
        out = out.swapaxes(1, 2)
    return out.conj() if evaluation else out


def expanded_coefficients(basis, coefficients):
    poles = basis.dlrrf
    if not basis.paired:
        return poles, coefficients
    positive = poles > 0
    return (np.r_[poles, -poles[positive]],
            np.concatenate((coefficients, coefficients[positive]), axis=0))


def analytic_data(basis):
    residue = np.array([[1., .2 + .17j], [.2 - .17j, .7]])
    if basis.paired:
        poles = np.array([-37.1, -.913, .913, 37.1])
        weights = -np.array([.7, .3, .3, .7])[:, None, None] * residue.real
    else:
        poles = np.array([-37.1, 11.3, .913])
        weights = -np.array([.7, .3, .6])[:, None, None] * residue
    return poles, weights


def test_analytic_multipole_matrix_transforms_and_evaluation(basis):
    beta = 7.3
    poles, weights = analytic_data(basis)
    tau = time_values(basis.dlrit, poles, weights)
    nodes = basis.get_matsubara_frequencies(beta)
    frequency = frequency_values(nodes, poles, weights, beta, basis.xi)
    # The inverse consumes unswapped matrix axes; only forward/eval transpose.
    coefficients = [basis.dlr_from_tau(tau),
                    basis.dlr_from_matsubara(frequency.swapaxes(1, 2), beta)]
    uniform_tau = np.linspace(0, beta, 97)
    uniform_z = 1j * np.pi / beta * (2 * np.arange(-40, 41) + (basis.xi == -1))
    for c in coefficients:
        np.testing.assert_allclose(basis.tau_from_dlr(c), tau, atol=1e-12, rtol=0)
        np.testing.assert_allclose(basis.matsubara_from_dlr(c, beta), frequency, atol=1e-12, rtol=0)
        np.testing.assert_allclose(basis.eval_dlr_tau(c, uniform_tau, beta),
                                   time_values(uniform_tau / beta, poles, weights), atol=1e-12, rtol=0)
        expected = frequency_values(uniform_z, poles, weights, beta, basis.xi, evaluation=True)
        np.testing.assert_allclose(basis.eval_dlr_freq(c, uniform_z, beta), expected, atol=1e-12, rtol=0)
        if basis.paired:
            np.testing.assert_array_equal(c.imag, 0)
            np.testing.assert_array_equal(basis.matsubara_from_dlr(c, beta).imag, 0)
            values = basis.eval_dlr_tau(c, uniform_tau, beta)
            np.testing.assert_allclose(values, values[::-1], atol=1e-14, rtol=0)


@pytest.mark.parametrize("shape", [(), (3,), (2, 3), (2, 3, 2)])
def test_unit_coefficients_preserve_axes_sign_and_legacy_frequency_conventions(basis, shape):
    beta = 3.7
    count = int(np.prod(shape)) if shape else 1
    amplitude = (1 + np.arange(count).reshape(shape)) / count * (.7 + .2j)
    c = np.zeros((basis.rank, *shape), dtype=complex)
    c[3] = -amplitude
    if basis.paired:
        c = c.real
    poles, expanded = expanded_coefficients(basis, c)
    expected_tau = time_values(basis.dlrit, poles, expanded)
    expected_freq = frequency_values(basis.get_matsubara_frequencies(beta), poles, expanded, beta, basis.xi)
    np.testing.assert_allclose(basis.tau_from_dlr(c), expected_tau, atol=1e-14, rtol=0)
    np.testing.assert_allclose(basis.matsubara_from_dlr(c, beta), expected_freq, atol=1e-14, rtol=0)
    off_axis = np.array([-.3 + .13j, .7 + .2j])
    points = [basis.get_matsubara_frequencies(beta)]
    if basis.paired:
        with pytest.raises(ValueError, match="Matsubara"):
            basis.eval_dlr_freq(c, off_axis, beta)
    else:
        points.append(off_axis)
    for z in points:
        np.testing.assert_allclose(basis.eval_dlr_freq(c, z, beta),
            frequency_values(z, poles, expanded, beta, basis.xi, evaluation=True), atol=1e-14, rtol=0)
    assert np.sum(c).real < 0  # Causal residues retain pydlr's negative coefficient sign.


def test_native_node_order_and_beta_scaling(basis):
    assert np.all(np.diff(basis.dlrit) > 0)
    assert np.all(np.diff(basis.dlrmf) > 0)
    c = -np.eye(basis.rank)[:, :2]
    np.testing.assert_allclose(basis.tau_from_dlr(c),
        basis.basis.coef_to_tau(-c)[basis._tau_order], atol=0, rtol=0)
    np.testing.assert_allclose(basis.matsubara_from_dlr(c, 2),
        2 * basis.matsubara_from_dlr(c, 1), atol=0, rtol=0)
    if basis.paired:
        assert isinstance(basis.basis, PairedBoson)
        assert len(basis.dlrit) in (2*basis.rank-1, 2*basis.rank)
        assert len(basis.dlrmf) == 2*basis.rank-1
        assert np.count_nonzero(basis.dlrmf == 0) == 1
        assert np.all(basis.dlrrf >= 0)


def test_eps_clamp_and_invalid_inputs(basis):
    assert CppdlrDLR(10, 1e-15, basis.xi, basis.symmetrize).eps == 1e-14
    for invalid in (np.zeros(basis.dlrit.size + 1), np.array(0)):
        with pytest.raises(ValueError, match="rows"):
            basis.dlr_from_tau(invalid)
    with pytest.raises(ValueError, match="rows"):
        basis.dlr_from_matsubara(np.zeros(basis.dlrmf.size + 1), 1)
    with pytest.raises(ValueError):
        basis.dlr_from_matsubara(np.zeros(len(basis.dlrmf)), 1, xi=-basis.xi)
    with pytest.raises(ValueError):
        basis.eval_dlr_tau(np.zeros(basis.rank), [-.1], 1)
    with pytest.raises(ValueError):
        basis.eval_dlr_freq(np.zeros(basis.rank), [np.nan], 1)


def test_absolute_tau_right_endpoint_is_preserved(basis):
    c = -np.ones(basis.rank)
    poles, expanded = expanded_coefficients(basis, c)
    np.testing.assert_allclose(basis.eval_dlr_tau(c, [0, 2], 2),
        time_values(np.array([0, 1]), poles, expanded), atol=1e-13, rtol=0)


def test_frequency_outside_native_index_range_uses_complex_kernel(basis):
    c = -np.ones(basis.rank)
    z = 1j * np.pi * (2 * np.array([-2**31, 2**31], dtype=float) + (basis.xi == -1))
    if basis.paired:
        with pytest.raises(ValueError, match="Matsubara"):
            basis.eval_dlr_freq(c, z, 1)
    else:
        np.testing.assert_allclose(basis.eval_dlr_freq(c, z, 1),
            frequency_values(z, basis.dlrrf, c, 1, basis.xi, evaluation=True), atol=1e-22, rtol=1e-14)


def test_node_transforms_delegate_to_native_solvers(basis, monkeypatch):
    import scipy.linalg

    def forbidden(*args, **kwargs):
        raise AssertionError("node transforms must use cppdlr")

    c = -np.eye(basis.rank)[:, 3]
    tau = basis.tau_from_dlr(c)
    freq = basis.matsubara_from_dlr(c, 3.7)
    monkeypatch.setattr(np.linalg, "solve", forbidden)
    monkeypatch.setattr(np.linalg, "lstsq", forbidden)
    monkeypatch.setattr(scipy.linalg, "lu_solve", forbidden)
    np.testing.assert_allclose(basis.tau_from_dlr(basis.dlr_from_tau(tau)), tau, atol=1e-12, rtol=0)
    np.testing.assert_allclose(basis.matsubara_from_dlr(basis.dlr_from_matsubara(freq, 3.7), 3.7),
                               freq, atol=1e-12, rtol=0)


def test_complex_frequency_evaluation_retains_legacy_antilinearity(basis):
    c = -np.ones((basis.rank, 2, 2))
    z = np.array([-.3 + .2j, .7 + .1j])
    if basis.paired:
        with pytest.raises(ValueError, match="Matsubara"):
            basis.eval_dlr_freq(1j*c, z, 2)
        z = basis.get_matsubara_frequencies(2)
    np.testing.assert_allclose(basis.eval_dlr_freq(1j*c, z, 2),
                               -1j*basis.eval_dlr_freq(c, z, 2), atol=1e-14, rtol=0)
    np.testing.assert_allclose(basis.matsubara_from_dlr(1j*c, 2),
                               1j*basis.matsubara_from_dlr(c, 2), atol=1e-14, rtol=0)


def test_paired_boson_preserves_complex_even_samples():
    from QAssemble.utility.DLR import DLR

    beta = 7.3
    poles = np.array([-37.1, -.913, .913, 37.1])
    weights = -np.array([.7, .3, .3, .7])[:, None] * np.exp(1j * np.array([.4, -.7]))
    tau = np.linspace(0, beta, 101)
    z = 2j * np.pi / beta * np.arange(-40, 41)
    results = []
    for symmetric in (True, False):
        dlr = DLR({"beta": beta, "cutoff": 100 / beta, "eps": 1e-14, "symmetry": symmetric})
        d = dlr.dB
        samples = time_values(d.dlrit, poles, weights)
        if symmetric:
            projected = d._project_even(samples.real.astype(np.float32), d.tau_mirror, "tau")
            assert projected.dtype == np.float32
        c = d.dlr_from_tau(samples)
        frequency = d.matsubara_from_dlr(c, beta)
        expected = frequency_values(d.get_matsubara_frequencies(beta), poles, weights, beta, 1)
        assert np.max(np.abs(frequency.imag)) > 0.1
        np.testing.assert_allclose(frequency, expected, atol=1e-10, rtol=0)
        c_back = d.dlr_from_matsubara(frequency, beta)
        np.testing.assert_allclose(d.tau_from_dlr(c_back), samples, atol=1e-10, rtol=0)
        results.append((d.eval_dlr_tau(c_back, tau, beta), d.eval_dlr_freq(c, z, beta)))

        if symmetric:
            omega = dlr.MatsubaraBosonUniformFull(Emax=np.max(np.abs(dlr.nu)))
            ff = frequency_values(1j * omega, poles, weights, beta, 1)
            fitted = dlr.MatsubaraUniform2DLR(ff, omega, sign=1)
            np.testing.assert_allclose(fitted, expected, atol=1e-10, rtol=0)

    for paired, full in zip(*results):
        np.testing.assert_allclose(paired, full, atol=1e-10, rtol=0)


def test_fpathdyn_requires_and_loads_saved_basis_settings(tmp_path, minimal_crystal_input):
    import h5py
    from QAssemble.FPathDyn import FPathDyn
    from QAssemble.Run import Run

    path = tmp_path / "legacy.h5"
    with h5py.File(path, "w") as h5:
        h5.create_group("input/Control")
    with pytest.raises(ValueError, match="missing cppdlr basis settings"):
        FPathDyn(hdf5file=path)

    with h5py.File(path, "r+") as h5:
        run = Run.__new__(Run)
        run.Dict2Hdf5(minimal_crystal_input, h5.create_group("input/Crystal"))
        run.Dict2Hdf5(
            {"beta": 5.0, "MatsubaraCutOff": 8, "DLREps": 5e-11,
             "BosonSymmetry": False, "FermionSymmetry": False},
            h5["input/Control"],
        )
    dlr = FPathDyn(hdf5file=path).dlr
    assert dlr.beta == 5.0 and dlr.cutoff == 8
    assert dlr.eps == 5e-11
    assert not dlr.symmetry and not dlr.fermion_symmetry


def test_run_rejects_legacy_hdf5_with_new_basis_defaults(tmp_path, monkeypatch):
    import h5py
    from conftest import graphene_sections, write_qassemble_input
    from QAssemble.Run import Run

    prefix = tmp_path / "legacy"
    input_path = tmp_path / "qassemble.in"
    sections = graphene_sections(prefix)
    write_qassemble_input(input_path, sections)
    sections["Control"]["name"] = "Control"
    run = Run.__new__(Run)
    with h5py.File(prefix.with_suffix(".h5"), "w") as h5:
        run.Dict2Hdf5(sections, h5.create_group("input"))
    compare = run.CheckInput

    def check_input(d1, d2):
        keys = ("BosonSymmetry", "FermionSymmetry", "DLREps")
        assert tuple(d1["Control"][key] for key in keys) == (False, False, 1e-15)
        assert tuple(d2["Control"][key] for key in keys) == (True, True, 1e-12)
        return compare(d1, d2)

    monkeypatch.setattr(run, "CheckInput", check_input)
    with pytest.raises(SystemExit):
        run.ReadInput(input_path)


def test_symmetric_fermion_nodes_and_hermitian_transform():
    d = CppdlrDLR(100, 1e-14, xi=-1, symmetrize=True)
    assert d.symmetrize and not d.paired
    np.testing.assert_array_equal(2*d.dlrmf + 1, -(2*d.dlrmf[::-1] + 1))
    np.testing.assert_allclose(d.dlrit, 1-d.dlrit[::-1], atol=1e-14, rtol=0)
    np.testing.assert_allclose(d.dlrrf, -d.dlrrf[::-1], atol=1e-14, rtol=0)
    poles, weights = analytic_data(d)
    frequency = frequency_values(d.get_matsubara_frequencies(7.3), poles, weights, 7.3, -1)
    np.testing.assert_allclose(frequency, frequency[::-1].swapaxes(1, 2).conj(),
                               atol=1e-14, rtol=0)
    c = d.dlr_from_matsubara(frequency.swapaxes(1, 2), 7.3)
    tau = d.tau_from_dlr(c)
    np.testing.assert_allclose(tau, tau.swapaxes(1, 2).conj(), atol=1e-12, rtol=0)
    z = np.array([-.3 + .13j, .7 + .2j])
    np.testing.assert_allclose(d.eval_dlr_freq(c, z, 7.3),
        frequency_values(z, d.dlrrf, c, 7.3, -1, evaluation=True), atol=1e-12, rtol=0)


def test_hermitian_fold_keeps_original_positive_samples():
    from QAssemble.utility.DLR import DLR

    x = np.array([-3., -1., 1., 3.])
    values = np.array([10j, 20j, 30j, 40j])[:, None, None]
    folded, actual = DLR._fold_to_nonnegative(x, values)
    np.testing.assert_array_equal(folded, [1., 3.])
    np.testing.assert_array_equal(actual, values[2:])


def test_large_bandwidth_paired_accuracy_and_bounded_coefficients():
    beta = 100.
    d = CppdlrDLR(1e4, 1e-14, xi=1, symmetrize=True)
    poles = np.array([10., 60., 400., 9800.])
    weights = np.array([.5, 1., 2., 5.])

    def tau(u):
        return ((np.exp(-u[:, None]*poles) + np.exp(-(1-u[:, None])*poles))
                / (1+np.exp(-poles))) @ weights

    def frequency(n):
        return (beta * 2*poles*np.tanh(poles/2)
                / ((2*np.pi*n[:, None])**2+poles*poles)) @ weights

    u = np.unique(np.r_[np.linspace(0, 1, 401), np.geomspace(1e-8, .5, 60),
                        1-np.geomspace(1e-8, .5, 60)])
    n = np.unique(np.r_[np.arange(-4000, 4001), np.round(np.geomspace(4000, 3e6, 120)).astype(int)])
    n = np.r_[n, -n[n > 4000]]
    exact_tau, exact_freq = tau(u), frequency(n)
    coefficients = (d.dlr_from_tau(tau(d.dlrit)),
                    d.dlr_from_matsubara(frequency(d.dlrmf), beta))
    for c in coefficients:
        assert np.max(abs(c)) < 10
        actual_tau = d.eval_dlr_tau(c, beta*u, beta)
        actual_freq = d.eval_dlr_freq(c, 2j*np.pi*n/beta, beta)
        assert np.max(abs(actual_tau-exact_tau))/np.max(abs(exact_tau)) < 1e-11
        assert np.max(abs(actual_freq-exact_freq))/np.max(abs(exact_freq)) < 1e-11
