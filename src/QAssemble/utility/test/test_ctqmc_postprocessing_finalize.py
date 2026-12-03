from types import SimpleNamespace

import os
import json
import h5py
import numpy as np
import pytest

from QAssemble.CTQMC import CTQMC
from QAssemble.FLocDyn import FWeiss
from QAssemble.FLocStc import EImp


class _Output:
    def __init__(self, name, events):
        self.name = name
        self.events = events

    def Mixing(self, iter=None, mix=None, method="pulay", npulay=5):
        self.events.append(
            (self.name, "mix", iter, mix, method, npulay)
        )

    def Save(self, name):
        self.events.append((self.name, "save", name))


def _fake_projector():
    return SimpleNamespace(
        fprojector={"1": np.zeros((1, 1, 1), dtype=np.complex128)},
        bprojector={"1": np.zeros((1, 1, 1, 1), dtype=np.complex128)},
        equiv={"1": np.eye(1, dtype=int)},
    )


def test_ctqmc_keeps_run_control_for_impurity_objects(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    projector = _fake_projector()
    fweiss = SimpleNamespace(crystal=SimpleNamespace(), projector=projector, key="1")
    bweiss = SimpleNamespace(projector=projector, key="1")

    ctqmc = CTQMC(
        dlr="dlr",
        fweiss=fweiss,
        bweiss=bweiss,
        key=1,
        control={
            "mix": 0.25,
            "mixing_method": "linear",
            "npulay": 3,
        },
    )

    assert ctqmc.control == {
        "mix": 0.25,
        "mixing_method": "linear",
        "npulay": 3,
    }
    assert not hasattr(ctqmc, "mix_sig")
    assert not hasattr(ctqmc, "mix_p")
    assert os.getcwd() == str(tmp_path / "ctqmc")


def _set_fermionic_bath(ctqmc, value):
    fweiss = object.__new__(FWeiss)
    fweiss.key = ctqmc.key
    fweiss.crystal = ctqmc.crystal
    fweiss.projector = ctqmc.projector
    fweiss.dlr = ctqmc.dlr
    fweiss.e = -0.5 * np.eye(value.shape[0])
    fweiss.eimp = object.__new__(EImp)
    fweiss.eimp.key = ctqmc.key
    fweiss.eimp.crystal = ctqmc.crystal
    fweiss.eimp.projector = ctqmc.projector
    fweiss.h = value
    ctqmc.fweiss = fweiss


def _assert_hyb_json(path, raw):
    with path.open() as stream:
        channel = json.load(stream)["1"]
    np.testing.assert_array_equal(np.asarray(channel["real"]) + 1j * np.asarray(channel["imag"]), raw)


@pytest.mark.parametrize("static_fit", [False, True])
@pytest.mark.parametrize("node_max", [4.0, 22.0])
@pytest.mark.parametrize("cutoffs", [
    {},
    {"GreenCutoff": 2.0, "SusceptibilityCutoff": 3.0},
    {"green_cutoff": 2.0, "susceptibility_cutoff": 3.0},
])
def test_preprocessing_mixes_inputs_before_writing_json(
    monkeypatch, tmp_path, static_fit, node_max, cutoffs
):
    monkeypatch.chdir(tmp_path)
    events = []
    control = {"mix": 0.25, "mixing_method": "linear", "npulay": 3}
    control.update(cutoffs)

    ctqmc = object.__new__(CTQMC)
    ctqmc.key = "1"
    ctqmc.control = control
    ctqmc.crystal = SimpleNamespace(soc=False, ns=1)
    ctqmc.projector = _fake_projector()
    ctqmc.dlr = SimpleNamespace(
        beta=10.0, cutoff=8.0,
        nu=np.asarray([-node_max, 0., node_max]), omega=np.asarray([-node_max, node_max]),
        MatsubaraFermionUniform=lambda: np.asarray([1.0, 3.0, 5.0, 7.0]),
        MatsubaraBosonUniform=lambda: np.asarray([0.0, 2.0]),
    )
    raw_hyb = -1j / ctqmc.dlr.MatsubaraFermionUniform()
    _set_fermionic_bath(ctqmc, raw_hyb[None, None, :])
    ctqmc.bweiss = SimpleNamespace(
        cf=np.asarray([1.0]),
        static_fit=static_fit,
        Save=lambda name: events.append(("bweiss_save", name)),
        vloc=SimpleNamespace(GetUijklComCTQMC=lambda key: np.zeros((1, 1, 1, 1))),
        Mixing=lambda control=None: events.append(("bweiss_mix", control)),
        _write_json_pair=lambda stem, iter, key, payload: events.append(
            ("write", stem, iter, key)
        ),
        _as_dyn_dict=lambda key: {},
    )
    ctqmc.work_dir = str(tmp_path)
    ctqmc.root_dir = str(tmp_path)
    ctqmc.ctqmc_dir = str(tmp_path)
    ctqmc.hdf5file = tmp_path / "test.h5"
    ctqmc.group = "test"

    ctqmc.PreProcessing(iter=2)
    _assert_hyb_json(tmp_path / "impurity_2_1" / "hyb.json", raw_hyb)
    with open(tmp_path / "impurity_2_1" / "params.json") as stream:
        params = json.load(stream)
    partition = params["partition"]
    level = np.asarray(params["hloc"]["one body"]) - params["mu"] * np.eye(2)
    with h5py.File(ctqmc.hdf5file, "r") as handle:
        np.testing.assert_array_equal(handle["test/FWeiss/eimp_solver.2.1"][()], level)
    np.testing.assert_array_equal(level, np.kron(np.eye(2), ctqmc.fweiss.e))
    if cutoffs:
        assert partition["green matsubara cutoff"] == 2.0
        assert partition["susceptibility cutoff"] == 3.0
    else:
        assert partition["green matsubara cutoff"] == 0.08
        assert partition["susceptibility cutoff"] == 0.16
    spacing = 2*np.pi/ctqmc.dlr.beta
    n_tail = int(partition["susceptibility tail"]/spacing)
    assert (n_tail-1)*spacing >= np.max(np.abs(ctqmc.dlr.nu))
    assert partition["susceptibility tail"] >= 2*ctqmc.dlr.cutoff
    if node_max == 4.0:
        assert partition["susceptibility tail"] == 2*ctqmc.dlr.cutoff

    assert events == [
        ("bweiss_mix", control),
        ("bweiss_save", "bweiss"),
        ("write", "dyn", 2, "1"),
    ]


@pytest.mark.parametrize("control,expected", [
    ({}, 0.08), ({"GreenCutoff": 2.0}, 2.0), ({"green_cutoff": 3.0}, 3.0),
])
def test_sigma_smoothing_uses_green_cutoff(control, expected):
    ctqmc = object.__new__(CTQMC)
    ctqmc.control = control
    omega = np.asarray([1.0, 3.0, 5.0])
    sigma = np.full((1, 1, 1, 3), -0.1j)
    ctqmc.dlr = SimpleNamespace(
        beta=10.0, cutoff=8.0, MatsubaraFermionUniform=lambda: omega
    )
    calls = []

    def broadener(grid, data, width, temperature, cutoff):
        calls.append((grid, data, width, temperature, cutoff))
        return data

    ctqmc.fweiss = SimpleNamespace(GaussianLinearBroad=broadener)
    assert ctqmc._smooth_sigma_grid(sigma) is sigma
    assert len(calls) == 1
    grid, data, width, temperature, cutoff = calls[0]
    np.testing.assert_array_equal(grid, omega)
    assert data is sigma
    assert (width, temperature, cutoff) == (0.05, 0.1, expected)


def test_preprocessing_static_bath_skips_bweiss_mixing(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    events = []
    control = {"mix": 0.25, "mixing_method": "linear", "npulay": 3}

    ctqmc = object.__new__(CTQMC)
    ctqmc.key = "1"
    ctqmc.control = control
    ctqmc.crystal = SimpleNamespace(soc=False, ns=1)
    ctqmc.projector = _fake_projector()
    ctqmc.dlr = SimpleNamespace(
        beta=10.0, cutoff=8.0,
        nu=np.asarray([-22., 0., 22.]), omega=np.asarray([-15., 15.]),
        MatsubaraFermionUniform=lambda: np.asarray([1.0, 3.0, 5.0, 7.0]),
        MatsubaraBosonUniform=lambda: np.asarray([0.0, 2.0]),
    )
    raw_hyb = -1j / ctqmc.dlr.MatsubaraFermionUniform()
    _set_fermionic_bath(ctqmc, raw_hyb[None, None, :])
    ctqmc.bweiss = SimpleNamespace(
        cf=None,
        vloc=SimpleNamespace(GetUijklComCTQMC=lambda key: np.zeros((1, 1, 1, 1))),
        Mixing=lambda control=None: events.append(("bweiss_mix", control)),
        _write_json_pair=lambda stem, iter, key, payload: events.append(
            ("write", stem, iter, key)
        ),
        _as_dyn_dict=lambda key: {},
    )
    ctqmc.work_dir = str(tmp_path)
    ctqmc.root_dir = str(tmp_path)
    ctqmc.ctqmc_dir = str(tmp_path)
    ctqmc.hdf5file = tmp_path / "test.h5"
    ctqmc.group = "test"

    ctqmc.PreProcessing(iter=1)

    _assert_hyb_json(tmp_path / "impurity_1_1" / "hyb.json", raw_hyb)
    assert events == []


@pytest.mark.parametrize(
    "control,iteration,expected_seed",
    [
        ({"method": "gw+edmft", "GWEDMFTConsistentSeed": True}, 1, True),
        ({"method": "gw+edmft", "GWEDMFTConsistentSeed": False}, 1, False),
        ({"method": "gw+edmft", "GWEDMFTConsistentSeed": True}, 2, False),
        ({"method": "edmft", "GWEDMFTConsistentSeed": True}, 1, False),
    ],
)
def test_ctqmc_pimp_seed_is_only_used_for_opted_in_first_gwedmft_iteration(
    tmp_path, control, iteration, expected_seed
):
    ctqmc = object.__new__(CTQMC)
    seed = np.ones((1, 1, 1, 1, 2), dtype=np.complex128)
    calls = []
    saves = []
    ctqmc.key = "1"
    ctqmc.control = control
    ctqmc.bweiss = SimpleNamespace(
        p=seed,
        dlr=SimpleNamespace(nu=np.asarray([0.0, 2.0])),
    )
    ctqmc.pimp = SimpleNamespace(
        f=np.zeros_like(seed),
        dlr=SimpleNamespace(nu=np.asarray([0.0, 2.0])),
        Mixing=lambda **kwargs: calls.append(kwargs),
        Save=lambda *args, **kwargs: saves.append((args, kwargs)),
    )

    ctqmc._mix_pimp(iteration)

    assert calls == ([{"seed": seed}] if expected_seed else [{}])
    if expected_seed:
        assert saves == [(("pimp.0.1",), {"obj": seed, "scf": False})]
    else:
        assert saves == []


def test_hybridization_tail_guard_rejects_nondecaying_constant():
    omega = np.arange(1.0, 33.0, 2.0)
    iw = 1j * omega
    ctqmc = object.__new__(CTQMC)
    ctqmc.key = "1"
    ctqmc.dlr = SimpleNamespace(MatsubaraFermionUniform=lambda: omega)
    bath = (0.7 / iw + 0.2 / iw**2).reshape(1, 1, 1, -1)

    ctqmc._validate_hybridization_tail(1, bath)

    with pytest.raises(RuntimeError, match="non-decaying high-frequency constant"):
        ctqmc._validate_hybridization_tail(1, bath - 3.7)


@pytest.fixture
def hyb_guard_case(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    ctqmc = object.__new__(CTQMC)
    ctqmc.key = "1"
    ctqmc.crystal = SimpleNamespace(soc=False, ns=1)
    # Both orbitals share the diagonal class. Positive off-diagonal Im is allowed.
    equiv = np.array([[1, 2, 0], [2, 1, 0], [0, 0, 3]])
    ctqmc.projector = SimpleNamespace(
        fprojector={"1": np.zeros((3, 3, 1))}, equiv={"1": equiv},
    )
    omega = np.arange(1.0, 17.0, 2.0)
    ctqmc.dlr = SimpleNamespace(
        beta=10.0, cutoff=8.0, omega=omega, nu=np.r_[0.0, omega],
        MatsubaraFermionUniform=lambda: omega,
    )
    ctqmc.bweiss = SimpleNamespace(
        cf=None, vloc=SimpleNamespace(GetUijklComCTQMC=lambda key: np.zeros((6, 6, 6, 6))),
    )
    ctqmc.control = {}
    ctqmc.ctqmc_dir = str(tmp_path)
    ctqmc.hdf5file = tmp_path / "test.h5"
    ctqmc.group = "test"
    coefficients = np.array([0, -1, 0.25, -0.5])
    raw = coefficients[equiv, None] * 1j / omega
    _set_fermionic_bath(ctqmc, raw.copy())
    return ctqmc, raw


def _assert_guard_input(ctqmc, iteration, expected, *, status, broken="", source=""):
    with open(f"impurity_{iteration}_1/hyb.json") as stream:
        payload = json.load(stream)
    equiv = ctqmc.projector.equiv["1"]
    assert payload.keys() == {"1", "2", "3"}
    for label, channel in payload.items():
        values = np.asarray(channel["real"]) + 1j * np.asarray(channel["imag"])
        for expected_channel in expected[equiv == int(label)]:
            np.testing.assert_array_equal(values, expected_channel)
    with h5py.File(ctqmc.hdf5file, "r") as handle:
        np.testing.assert_array_equal(
            handle[f"test/FWeiss/hyb_input.{iteration}.1"][()], expected[:, :, None, :]
        )
        attrs = handle[f"test/HybGuard/1/metrics.{iteration}"].attrs
        assert attrs["status"] == status
        assert attrs["broken"] == broken
        assert attrs["fallback_source"] == source


def test_hyb_guard_accepts_and_records_solver_input(hyb_guard_case):
    ctqmc, raw = hyb_guard_case
    ctqmc.fweiss.h[0, 2, :] = 7.0  # A class absent from the solver matrix.
    ctqmc.PreProcessing(1)
    _assert_guard_input(ctqmc, 1, raw, status="accepted")


@pytest.mark.parametrize("history", ["h5", "legacy", "invalid_h5"])
def test_hyb_guard_replaces_the_entire_class_from_previous_input(hyb_guard_case, history):
    ctqmc, raw = hyb_guard_case
    ctqmc.PreProcessing(1)
    if history == "legacy":
        with h5py.File(ctqmc.hdf5file, "a") as handle:
            del handle["test/FWeiss/hyb_input.1.1"]
    elif history == "invalid_h5":
        with h5py.File(ctqmc.hdf5file, "a") as handle:
            handle["test/FWeiss/hyb_input.1.1"][0, 0, 0, 0] = 1j
    else:
        os.remove("impurity_1_1/hyb.json")

    ctqmc.fweiss.h = 2 * raw
    ctqmc.fweiss.h[0, 0, -1] = 0.01j
    ctqmc.fweiss.h[1, 0, -1] = np.nan
    ctqmc.PreProcessing(2)
    equiv = ctqmc.projector.equiv["1"]
    expected = 2 * raw
    expected[(equiv == 1) | (equiv == 2)] = raw[(equiv == 1) | (equiv == 2)]
    source = "hyb_input" if history == "h5" else "hyb.json"
    _assert_guard_input(ctqmc, 2, expected, status="fallback", broken="1/0,2/0", source=source)


@pytest.mark.parametrize("history", ["missing", "wrong_beta"])
def test_hyb_guard_requires_valid_previous_input_after_first_iteration(hyb_guard_case, history):
    ctqmc, raw = hyb_guard_case
    if history == "wrong_beta":
        os.makedirs("impurity_1_1")
        payload = ctqmc.fweiss._as_hyb_dict(ctqmc.key)
        payload["1"]["beta"] *= 2
        with open("impurity_1_1/hyb.json", "w") as stream:
            json.dump(payload, stream)
    ctqmc.fweiss.h = -raw
    with pytest.raises(RuntimeError, match="no valid previous solver hybridization"):
        ctqmc.PreProcessing(2)
    assert not os.path.exists("impurity_2_1/hyb.json")
    with h5py.File(ctqmc.hdf5file, "r") as handle:
        assert "test/FWeiss/hyb_input.2.1" not in handle
        assert handle["test/HybGuard/1/metrics.2"].attrs["status"] == "failed"


def test_hyb_guard_rejects_zero_diagonal_bath_after_first_iteration_fallback(hyb_guard_case):
    ctqmc, raw = hyb_guard_case
    ctqmc.fweiss.h = -raw
    with pytest.raises(RuntimeError, match="all diagonal hybridization channels are zero"):
        ctqmc.PreProcessing(1)
    assert not os.path.exists("impurity_1_1/params.json")
    with h5py.File(ctqmc.hdf5file, "r") as handle:
        assert "test/FWeiss/hyb_input.1.1" not in handle
        attrs = handle["test/HybGuard/1/metrics.1"].attrs
        assert attrs["status"] == "failed"
        assert attrs["fallback_source"] == "zero"


def test_hyb_guard_can_reuse_zero_class_when_other_diagonal_bath_is_live(hyb_guard_case):
    ctqmc, raw = hyb_guard_case
    broken_class = ctqmc.projector.equiv["1"] == 1
    ctqmc.fweiss.h[broken_class] *= -1
    expected = raw.copy()
    expected[broken_class] = 0
    ctqmc.PreProcessing(1)
    _assert_guard_input(ctqmc, 1, expected, status="fallback", broken="1/0", source="zero")
    ctqmc.PreProcessing(2)
    _assert_guard_input(ctqmc, 2, expected, status="fallback", broken="1/0", source="hyb_input")


def test_run_ctqmc_propagates_solver_exit_code(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QAssemble", str(tmp_path))
    monkeypatch.setattr(
        "QAssemble.CTQMC.subprocess.call", lambda *args, **kwargs: 7
    )
    ctqmc = object.__new__(CTQMC)
    ctqmc.control = {}

    with pytest.raises(SystemExit) as exc_info:
        ctqmc.RunCTQMC()

    assert exc_info.value.code == 7


@pytest.mark.parametrize(
    ("control", "expected"),
    [({}, (64, 64)), ({"CTQMCMPIRanks": 32, "MeasureMPIRanks": 16}, (32, 16))],
)
def test_solver_commands_use_independent_mpi_ranks(
    monkeypatch, tmp_path, caplog, control, expected
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QAssemble", str(tmp_path))
    commands = []

    def fake_call(command, **kwargs):
        commands.append(command)
        return 0

    monkeypatch.setattr("QAssemble.CTQMC.subprocess.call", fake_call)
    ctqmc = object.__new__(CTQMC)
    ctqmc.control = control
    with caplog.at_level("INFO", logger="QAssemble"):
        ctqmc.RunCTQMC()
        ctqmc.RunMeasure()

    assert commands == [
        f"mpirun -np {expected[0]} {tmp_path}/CTQMC/bin/CTQMC params",
        f"mpirun -np {expected[1]} {tmp_path}/CTQMC/bin/EVALSIM params",
    ]
    assert f"Running CTQMC with {expected[0]} MPI ranks" in caplog.text
    assert f"Running EVALSIM with {expected[1]} MPI ranks" in caplog.text


def test_ctqmc_finalize_only_saves_outputs():
    events = []
    ctqmc = object.__new__(CTQMC)
    ctqmc.bweiss = SimpleNamespace(cf=np.asarray([1.0]))
    ctqmc.gimp = _Output("gimp", events)
    ctqmc.sighimp = _Output("sighimp", events)
    ctqmc.sigfimp = _Output("sigfimp", events)
    ctqmc.sigimp = _Output("sigimp", events)
    ctqmc.chi = _Output("chi", events)
    ctqmc.pimp = _Output("pimp", events)
    ctqmc.wimp = _Output("wimp", events)

    ctqmc._finalize_outputs(iter=4)

    assert events == [
        ("gimp", "save", "gimp"),
        ("sighimp", "save", "sighimp"),
        ("sigfimp", "save", "sigfimp"),
        ("sigimp", "save", "sigimp"),
        ("chi", "save", "chi"),
        ("pimp", "save", "pimp"),
        ("wimp", "save", "wimp"),
    ]


def test_ctqmc_finalize_saves_only_present_static_outputs():
    events = []
    ctqmc = object.__new__(CTQMC)
    ctqmc.bweiss = SimpleNamespace(cf=None)
    ctqmc.gimp = _Output("gimp", events)
    ctqmc.sighimp = _Output("sighimp", events)
    ctqmc.sigfimp = _Output("sigfimp", events)
    ctqmc.sigimp = _Output("sigimp", events)
    ctqmc.chi = None
    ctqmc.pimp = None
    ctqmc.wimp = None

    ctqmc._finalize_outputs(iter=4)

    assert events == [
        ("gimp", "save", "gimp"),
        ("sighimp", "save", "sighimp"),
        ("sigfimp", "save", "sigfimp"),
        ("sigimp", "save", "sigimp"),
    ]


def test_ctqmc_finalize_skips_missing_optional_bosonic_outputs():
    events = []
    ctqmc = object.__new__(CTQMC)
    ctqmc.bweiss = SimpleNamespace(cf=None)
    ctqmc.gimp = _Output("gimp", events)
    ctqmc.sighimp = _Output("sighimp", events)
    ctqmc.sigfimp = _Output("sigfimp", events)
    ctqmc.sigimp = _Output("sigimp", events)
    ctqmc.chi = None
    ctqmc.pimp = None
    ctqmc.wimp = None

    ctqmc._finalize_outputs(iter=2)

    assert events == [
        ("gimp", "save", "gimp"),
        ("sighimp", "save", "sighimp"),
        ("sigfimp", "save", "sigfimp"),
        ("sigimp", "save", "sigimp"),
    ]
