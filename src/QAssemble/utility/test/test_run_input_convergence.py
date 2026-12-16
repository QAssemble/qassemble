import math
import textwrap

import h5py
import pytest

from QAssemble.Run import Run


_MIX_ATTRS = ("mix_sigma", "mix_p", "mix_u")


def _write_minimal_input(path, control_extra, *, method="dmft"):
    path.write_text(
        textwrap.dedent(
            f"""
            Crystal = {{
                'RVec': [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                'Basis': [[[0, 0, 0], 1]],
                'KGrid': [1, 1, 1],
                'NElec': 1.0,
            }}

            Hamiltonian = {{
                'OneBody': {{
                    'Hopping': {{}},
                    'Onsite': {{}},
                }},
                'TwoBody': {{
                    'Local': {{
                        'Parameter': 'SlaterKanamori',
                    }},
                }},
            }}

            Control = {{
                'Method': {method!r},
                'Prefix': 'calc',
                'beta': 100,
                {control_extra}
            }}

            Impurity = {{}}
            """
        )
    )


@pytest.mark.parametrize("extra,expected", [("", True), ("'BosonSymmetry': False,", False),
                                           ("'BosonSymmetry': True,", True)])
def test_input_boson_symmetry(monkeypatch, tmp_path, extra, expected):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", extra)
    runner = object.__new__(Run)
    runner.ReadInput()
    assert runner.control["ft"]["symmetry"] is expected


@pytest.mark.parametrize("extra, expected", [
    ("", True),
    ("'BosonCausalProjection': 'False',", False),
    ("'BosonCausalProjection': False,", False),
])
def test_input_boson_causal_projection(monkeypatch, tmp_path, extra, expected):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", extra, method="gw+edmft")
    runner = object.__new__(Run)
    runner.ReadInput()
    assert runner.control["run"]["BosonCausalProjection"] is expected
    assert runner.control["run"]["boson_causal_projection"] is expected


@pytest.mark.parametrize("method", ["edmft", "gw+edmft"])
def test_restart_boson_causal_projection_uses_checkpoint_policy(monkeypatch, tmp_path, method):
    monkeypatch.chdir(tmp_path)
    ini = tmp_path / "input.ini"
    runner = object.__new__(Run)
    _write_minimal_input(ini, "'BosonCausalProjection': True,", method=method)
    runner.ReadInput()

    _write_minimal_input(ini, "'Mode': 'Restart', 'BosonCausalProjection': 'True',", method=method)
    runner.ReadInput()

    assert runner.control["run"]["BosonCausalProjection"] is True


@pytest.mark.parametrize("extra,expected", [
    ("", False),
    ("'ChiEquivAverage': True,", True),
    ("'ChiEquivAverage': False,", False),
    ("'ChiEquivAverage': 'true',", True),
    ("'ChiEquivAverage': 'false',", False),
])
def test_input_chi_equiv_average(monkeypatch, tmp_path, extra, expected):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", extra)
    runner = object.__new__(Run)
    runner.ReadInput()
    assert runner.control["run"]["ChiEquivAverage"] is expected
    assert runner.control["run"]["chi_equiv_average"] is expected


@pytest.mark.parametrize("extra,expected", [
    ("", False),
    ("'UOffZero': True,", True),
    ("'UOffZero': False,", False),
    ("'UOffZero': 'true',", True),
    ("'UOffZero': 'false',", False),
])
def test_input_u_off_zero(monkeypatch, tmp_path, extra, expected):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", extra)
    runner = object.__new__(Run)
    runner.ReadInput()
    assert runner.control["run"]["UOffZero"] is expected
    assert runner.control["run"]["u_off_zero"] is expected


@pytest.mark.parametrize("value,rejected", [(None, False), (False, False), ("false", False),
                                            (True, True), ("true", True)])
def test_removed_bweiss_projection_option(monkeypatch, tmp_path, value, rejected):
    monkeypatch.chdir(tmp_path)
    extra = "'MixingMethod': 'linear',"
    if value is not None:
        extra += f" 'BWeissProjectFirst': {value!r},"
    _write_minimal_input(tmp_path / "input.ini", extra, method="gw+edmft")
    runner = object.__new__(Run)
    if rejected:
        with pytest.raises(ValueError, match="BWeissProjectFirst was removed.*new Prefix"):
            runner.ReadInput()
        assert not (tmp_path / "calc.h5").exists()
    else:
        runner.ReadInput()
        assert (tmp_path / "calc.h5").is_file()


@pytest.mark.parametrize("extra,expected", [
    ("", False),
    ("'GWEDMFTConsistentSeed': True,", True),
    ("'GWEDMFTConsistentSeed': False,", False),
    ("'GWEDMFTConsistentSeed': 'true',", True),
    ("'GWEDMFTConsistentSeed': 'false',", False),
])
def test_input_gwedmft_consistent_seed(monkeypatch, tmp_path, extra, expected):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", extra)
    runner = object.__new__(Run)
    runner.ReadInput()
    assert runner.control["run"]["GWEDMFTConsistentSeed"] is expected
    assert runner.control["run"]["gwedmft_consistent_seed"] is expected


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ("", (64, 64)),
        ("'CTQMCMPIRanks': 32, 'MeasureMPIRanks': 16,", (32, 16)),
    ],
)
def test_input_mpi_ranks(monkeypatch, tmp_path, extra, expected):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", extra)
    runner = object.__new__(Run)
    runner.ReadInput()
    assert (
        runner.control["run"]["CTQMCMPIRanks"],
        runner.control["run"]["MeasureMPIRanks"],
    ) == expected


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
@pytest.mark.parametrize("key", ["CTQMCMPIRanks", "MeasureMPIRanks"])
def test_input_mpi_ranks_reject_nonpositive_or_noninteger(
    monkeypatch, tmp_path, key, value
):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", f"'{key}': {value!r},")
    with pytest.raises(ValueError, match=key):
        object.__new__(Run).ReadInput()


@pytest.mark.parametrize("original", ["", "'CTQMCMPIRanks': 16, 'MeasureMPIRanks': 8,"])
def test_restart_allows_changed_mpi_ranks(monkeypatch, tmp_path, original):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", original)
    object.__new__(Run).ReadInput()

    _write_minimal_input(
        tmp_path / "input.ini", "'CTQMCMPIRanks': 32, 'MeasureMPIRanks': 16,"
    )
    runner = object.__new__(Run)
    runner.ReadInput()
    assert runner.control["run"]["CTQMCMPIRanks"] == 32
    assert runner.control["run"]["MeasureMPIRanks"] == 16


def test_input_tolerance_g_expands_to_gloc_tolerances(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", "'ToleranceG': 1.0e-6,")

    runner = object.__new__(Run)
    runner.ReadInput()

    assert runner.control["run"]["tol_dGLoc_abs"] == 1.0e-6
    assert runner.control["run"]["tol_dGLoc_rel"] == 1.0e-6
    assert runner.control["run"]["tol_GLoc_GImp_abs"] == 1.0e-6
    assert "tol_dWLoc_abs" not in runner.control["run"]
    assert "tol_dmu_abs" not in runner.control["run"]


def test_input_tolerence_g_spelling_is_supported(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", "'TolerenceG': 1.0e-6,")

    runner = object.__new__(Run)
    runner.ReadInput()

    assert runner.control["run"]["tol_dGLoc_abs"] == 1.0e-6
    assert runner.control["run"]["tol_dGLoc_rel"] == 1.0e-6
    assert runner.control["run"]["tol_GLoc_GImp_abs"] == 1.0e-6


def test_input_tolerance_w_expands_to_wloc_tolerances(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", "'ToleranceW': 2.0e-6,")

    runner = object.__new__(Run)
    runner.ReadInput()

    assert runner.control["run"]["tol_dWLoc_abs"] == 2.0e-6
    assert runner.control["run"]["tol_dWLoc_rel"] == 2.0e-6
    assert "tol_dGLoc_abs" not in runner.control["run"]
    assert "tol_GLoc_GImp_abs" not in runner.control["run"]


def test_input_tolerance_shortcuts_do_not_override_explicit_tol(
    monkeypatch,
    tmp_path,
):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(
        tmp_path / "input.ini",
        "'ToleranceG': 1.0e-6,\n"
        "                'ToleranceW': 2.0e-6,\n"
        "                'tol_dGLoc_abs': 3.0e-6,\n"
        "                'tol_dWLoc_abs': 4.0e-6,",
    )

    runner = object.__new__(Run)
    runner.ReadInput()

    assert runner.control["run"]["tol_dGLoc_abs"] == 3.0e-6
    assert runner.control["run"]["tol_dGLoc_rel"] == 1.0e-6
    assert runner.control["run"]["tol_GLoc_GImp_abs"] == 1.0e-6
    assert runner.control["run"]["tol_dWLoc_abs"] == 4.0e-6
    assert runner.control["run"]["tol_dWLoc_rel"] == 2.0e-6


def test_input_mixing_controls(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(
        tmp_path / "input.ini",
        "'Mix': 0.1,\n"
        "                'MixingMethod': 'linear',\n"
        "                'NPulay': 7,",
    )

    runner = object.__new__(Run)
    runner.ReadInput()

    assert runner.control["run"]["mix"] == 0.1
    assert "mix_sig" not in runner.control["run"]
    assert runner.control["run"]["mix_sigma"] == 0.1
    assert runner.control["run"]["mix_p"] == 0.1
    assert runner.control["run"]["mix_u"] == runner.control["run"]["mix_p"]
    assert runner.control["run"]["MixingMethod"] == "linear"
    assert runner.control["run"]["NPulay"] == 7
    assert runner.control["run"]["mixing_method"] == "linear"
    assert runner.control["run"]["npulay"] == 7


@pytest.mark.parametrize("control_extra, expected", [
    ("", (0.1, 0.1, 0.1, 0.1)),
    ("'Mix': 0.3,", (0.3, 0.1, 0.1, 0.1)),
    ("'MixP': 0.4,", (0.1, 0.1, 0.4, 0.4)),
    ("'Mix': 0.5, 'MixSigma': 0.2, 'MixP': 0.4, 'MixU': 1.0,", (0.5, 0.2, 0.4, 1.0)),
    ("'MixSigma': '0.3', 'MixP': '0.3', 'MixU': '0.3',", (0.1, 0.3, 0.3, 0.3)),
], ids=["defaults", "lattice-only", "u-follows-p", "overrides", "numeric-strings"])
def test_input_split_mixing_ratios(monkeypatch, tmp_path, control_extra, expected):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", control_extra)
    runner = object.__new__(Run)

    runner.ReadInput()

    run = runner.control["run"]
    assert tuple(run[key] for key in ("mix", *_MIX_ATTRS)) == expected
    with h5py.File(tmp_path / "calc.h5", "r") as handle:
        assert tuple(handle["input"].attrs[key] for key in _MIX_ATTRS) == expected[1:]


@pytest.mark.parametrize("key", ["MixSigma", "MixP", "MixU"])
@pytest.mark.parametrize("value", ["abc", 0, 1.5, -0.1, None])
def test_input_split_mixing_rejects_invalid_ratios(monkeypatch, tmp_path, key, value):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", f"'{key}': {value!r},")

    with pytest.raises(ValueError, match=key):
        object.__new__(Run).ReadInput()

    assert not (tmp_path / "calc.h5").exists()


@pytest.fixture
def mixing_input(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    ini = tmp_path / "input.ini"
    checkpoint = tmp_path / "calc.h5"

    def create(method, extra):
        runner = object.__new__(Run)
        _write_minimal_input(ini, extra, method=method)
        runner.ReadInput()
        return runner, ini, checkpoint

    return create


@pytest.mark.parametrize("mode", ["Auto", "Restart", "FromScratch"])
@pytest.mark.parametrize(
    "saved_value, enabled",
    [(True, True), ("true", True), (False, False), ("false", False), (None, False)],
    ids=["true", "string-true", "false", "string-false", "missing"],
)
def test_restart_rejects_removed_bweiss_projection_policy(mixing_input, mode, saved_value, enabled):
    method = "gw+edmft"
    rates = "'Mix': 0.3, 'MixP': 0.3,"
    runner, ini, checkpoint = mixing_input(method, rates)
    with h5py.File(checkpoint, "a") as handle:
        handle.create_group("gwedmft")
        if saved_value is not None:
            handle["input/Control"]["BWeissProjectFirst"] = saved_value
    original = checkpoint.read_bytes()
    _write_minimal_input(ini, rates + f" 'Mode': {mode!r},", method=method)

    if enabled and mode in ("Auto", "Restart"):
        with pytest.raises(RuntimeError, match="created with BWeissProjectFirst=True.*new Prefix"):
            runner.ReadInput()
    else:
        runner.ReadInput()
        assert runner.control["run"]["mode"] == mode
    assert checkpoint.read_bytes() == original


@pytest.fixture
def legacy_mixing_input(mixing_input):
    def create(method, extra):
        runner, ini, checkpoint = mixing_input(method, extra)
        with h5py.File(checkpoint, "a") as handle:
            for key in _MIX_ATTRS:
                del handle["input"].attrs[key]
        return runner, ini, checkpoint

    return create


_LEGACY_PDC_SEED_ERROR = "was written before P_DC started from the raw first iteration"
_LEGACY_LATTICE_MIX_ERROR = "mixed the lattice GW polarization with Mix while P_DC used MixP"


@pytest.mark.parametrize("mode", ["Auto", "Restart"])
@pytest.mark.parametrize(
    "saved_policy, saved_bweiss, mix, saved_mix_p, requested_mix_p, error",
    [
        ("mix_p", "pdc", 0.5, 0.5, 0.5, None),
        ("mix_p", "pdc", 0.5, 0.375, 0.375, None),
        ("mix_p", "bare", 0.5, 0.5, 0.5, None),
        ("mix_p", "bare", 0.5, 0.375, 0.375, None),
        ("mix_p", "wloc", 0.5, 0.5, 0.5, None),
        ("mix_p", "wloc", 0.5, 0.375, 0.375, None),
        pytest.param(
            None, "pdc", 0.3, 0.3, 0.1,
            r"Checkpoint mixing ratios differ.*MixP: saved=0\.3, requested=0\.1",
            id="saved-mix-mismatch",
        ),
        pytest.param(None, "bare", 0.5, 0.5, 0.5, _LEGACY_PDC_SEED_ERROR, id="legacy-bare-equal"),
        pytest.param(None, "bare", 0.5, 0.375, 0.375, _LEGACY_PDC_SEED_ERROR, id="legacy-bare-split"),
        pytest.param(None, "wloc", 0.5, 0.5, 0.5, _LEGACY_PDC_SEED_ERROR, id="legacy-wloc-equal"),
        pytest.param(None, "wloc", 0.5, 0.375, 0.375, _LEGACY_PDC_SEED_ERROR, id="legacy-wloc-split"),
        pytest.param(None, "pdc", 0.5, 0.375, 0.375, _LEGACY_LATTICE_MIX_ERROR, id="legacy-pdc-split"),
        (None, "pdc", 0.5, 0.5, 0.5, None),
        pytest.param(None, "pdc", "0.1", 0.1, 0.1, None, id="legacy-string-mix"),
    ],
)
def test_gwedmft_restart_checks_lattice_pol_mixing_policy(
    mixing_input, mode, saved_policy, saved_bweiss, mix, saved_mix_p, requested_mix_p, error,
):
    method = "gw+edmft"
    options = f"'Mix': {mix!r}, 'GWEDMFTInitialBWeiss': {saved_bweiss!r},"
    runner, ini, checkpoint = mixing_input(method, options + f" 'MixP': {saved_mix_p},")
    with h5py.File(checkpoint, "a") as handle:
        group = handle.create_group("gwedmft")
        group.attrs["gwedmft_initial_bweiss"] = saved_bweiss
        if saved_policy is not None:
            group.attrs["gwedmft_lattice_pol_mix"] = saved_policy
    original = checkpoint.read_bytes()
    _write_minimal_input(ini, options + f" 'MixP': {requested_mix_p}, 'Mode': {mode!r},", method=method)

    if error is not None:
        with pytest.raises(RuntimeError, match=error):
            runner.ReadInput()
    else:
        runner.ReadInput()
        assert runner.control["run"]["mix_p"] == requested_mix_p

    assert checkpoint.read_bytes() == original


@pytest.mark.parametrize("method", ["dmft", "edmft", "gw+edmft"])
@pytest.mark.parametrize("mode", ["Auto", "Restart"])
def test_legacy_restart_requires_matching_lattice_mix_and_backfills_attrs(legacy_mixing_input, method, mode):
    runner, ini, checkpoint = legacy_mixing_input(method, "'Mix': 0.3,")
    original = checkpoint.read_bytes()
    restart = f"'Mix': 0.3, 'Mode': {mode!r},"
    _write_minimal_input(ini, restart, method=method)

    with pytest.raises(RuntimeError, match="Checkpoint mixing ratios differ"):
        runner.ReadInput()
    assert checkpoint.read_bytes() == original

    _write_minimal_input(ini, restart + " 'MixSigma': 0.3, 'MixP': 0.3, 'MixU': 0.3,", method=method)
    runner.ReadInput()

    with h5py.File(checkpoint, "r") as handle:
        assert tuple(handle["input"].attrs[key] for key in _MIX_ATTRS) == (0.3, 0.3, 0.3)


def test_restart_compares_effective_mix_u_not_input_representation(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    ini = tmp_path / "input.ini"
    checkpoint = tmp_path / "calc.h5"
    rates = "'Mix': 0.4, 'MixSigma': 0.2, 'MixP': 0.4,"
    _write_minimal_input(ini, rates + " 'MixU': 0.1,", method="gw+edmft")
    runner = object.__new__(Run)
    runner.ReadInput()
    original = checkpoint.read_bytes()

    restart = rates + " 'Mode': 'Restart',"
    _write_minimal_input(ini, restart + " 'MixU': 0.10000000000000002,", method="gw+edmft")
    with pytest.raises(RuntimeError, match="MixU: saved=0.1, requested=0.10000000000000002"):
        runner.ReadInput()
    assert checkpoint.read_bytes() == original

    _write_minimal_input(ini, restart + " 'MixU': '0.1',", method="gw+edmft")
    runner.ReadInput()
    assert runner.control["run"]["mix_u"] == 0.1
    assert checkpoint.read_bytes() == original


@pytest.mark.parametrize("method, mode", [("hf", "Restart"), ("gw", "Auto")])
def test_hf_gw_resume_does_not_validate_or_backfill_split_mix(legacy_mixing_input, method, mode):
    runner, ini, checkpoint = legacy_mixing_input(method, "'Mix': 0.3,")
    original = checkpoint.read_bytes()
    _write_minimal_input(ini, f"'Mix': 0.3, 'Mode': {mode!r},", method=method)

    runner.ReadInput()

    assert checkpoint.read_bytes() == original


def test_legacy_restart_does_not_backfill_attrs_if_other_input_changed(legacy_mixing_input):
    runner, ini, checkpoint = legacy_mixing_input("dmft", "'NPulay': 7,")
    original = checkpoint.read_bytes()
    _write_minimal_input(ini, "'Mode': 'Restart', 'NPulay': 8,")

    with pytest.raises(SystemExit):
        runner.ReadInput()

    assert checkpoint.read_bytes() == original


def test_input_min_scf_defaults_to_five_for_pulay(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", "")

    runner = object.__new__(Run)
    runner.ReadInput()

    assert runner.control["run"]["MinSCF"] == 5
    assert runner.control["run"]["min_iter"] == 5
    assert runner.control["run"]["NPulay"] == 5
    assert runner.control["run"]["npulay"] == 5


def test_input_min_scf_defaults_to_one_for_non_pulay(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(
        tmp_path / "input.ini",
        "'MixingMethod': 'linear',",
    )

    runner = object.__new__(Run)
    runner.ReadInput()

    assert runner.control["run"]["MinSCF"] == 1
    assert runner.control["run"]["min_iter"] == 1
    assert runner.control["run"]["NPulay"] == 1
    assert runner.control["run"]["npulay"] == 1


def test_input_min_scf_uses_explicit_value(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", "'MinSCF': 4,")

    runner = object.__new__(Run)
    runner.ReadInput()

    assert runner.control["run"]["MinSCF"] == 4
    assert runner.control["run"]["min_iter"] == 4
    assert runner.control["run"]["NPulay"] == 4
    assert runner.control["run"]["npulay"] == 4


def test_input_ignores_obsolete_sigimp_smoothing_options(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(
        tmp_path / "input.ini",
        "'SigImpSmoothing': True, 'SigImpSmoothingWidth': 0.3,",
    )
    runner = object.__new__(Run)
    runner.ReadInput()
    assert not {
        "SigImpSmoothing", "sigimp_smoothing",
        "SigImpSmoothingWidth", "sigimp_smoothing_width",
    }.intersection(runner.control["run"])


@pytest.mark.parametrize("shortcut,name", [("ToleranceG", "G"), ("TolerenceG", "G"), ("ToleranceW", "W")])
def test_gwedmft_tolerance_shortcut_uses_lattice_name(monkeypatch, tmp_path, shortcut, name):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", f"'Method': 'gw+edmft', '{shortcut}': 1e-6,")
    runner = object.__new__(Run)
    runner.ReadInput()
    assert runner.control["run"][f"tol_d{name}_abs"] == 1e-6
    assert runner.control["run"][f"tol_d{name}_rel"] == 1e-6
    for key in ("tol_dGLoc_abs", "tol_dWLoc_abs", "tol_GLoc_GImp_abs"):
        assert key not in runner.control["run"]


@pytest.mark.parametrize("name", ["G", "W"])
@pytest.mark.parametrize("kind", ["abs", "rel"])
def test_gwedmft_explicit_lattice_tolerance_overrides_shortcuts(monkeypatch, tmp_path, caplog, name, kind):
    monkeypatch.chdir(tmp_path)
    key = f"tol_d{name}_{kind}"
    _write_minimal_input(tmp_path / "input.ini",
                         f"'Method': 'gw+edmft', 'ToleranceG': 1e-6, 'ToleranceW': 2e-6, '{key}': 3e-6,")
    runner = object.__new__(Run)
    runner.ReadInput()
    assert runner.control["run"][key] == 3e-6
    other_kind = "rel" if kind == "abs" else "abs"
    assert runner.control["run"][f"tol_d{name}_{other_kind}"] == (1e-6 if name == "G" else 2e-6)
    assert f"'{key}' is deprecated" not in caplog.text


@pytest.mark.parametrize("method", ["dmft", "edmft"])
def test_local_methods_keep_legacy_g_tolerance_warning(monkeypatch, tmp_path, caplog, method):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini",
                         f"'Method': '{method}', 'ToleranceG': 1e-6, 'tol_dG_abs': 3e-6,")
    runner = object.__new__(Run)
    runner.ReadInput()
    assert runner.control["run"]["tol_dGLoc_abs"] == 1e-6
    assert "'tol_dG_abs' is deprecated" in caplog.text


@pytest.mark.parametrize("extra,expected", [("", True), ("'FermionSymmetry': False,", False),
                                           ("'FermionSymmetry': True,", True)])
def test_input_fermion_symmetry(monkeypatch, tmp_path, extra, expected):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", extra)
    runner = object.__new__(Run)
    runner.ReadInput()
    assert runner.control["ft"]["fermion_symmetry"] is expected


@pytest.mark.parametrize("extra,expected", [("", 1e-12), ("'DLREps': 1e-14,", 1e-14)])
def test_input_dlr_eps(monkeypatch, tmp_path, extra, expected):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", extra)
    runner = object.__new__(Run)
    runner.ReadInput()
    assert runner.control["ft"]["eps"] == expected


@pytest.mark.parametrize("extra,expected", [
    ("", (0.5, 1.0)),
    ("'MatsubaraCutOff': 100,", (1.0, 2.0)),
    ("'GreenCutoff': 4.0, 'SusceptibilityCutoff': 7.0,", (4.0, 7.0)),
    ("'GreenCutoff': 5.0,", (5.0, 1.0)),
    ("'SusceptibilityCutoff': 9.0,", (0.5, 9.0)),
])
def test_input_ctqmc_cutoffs(monkeypatch, tmp_path, extra, expected):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", extra)
    runner = object.__new__(Run)
    runner.ReadInput()
    for name, alias, value in zip(
        ("GreenCutoff", "SusceptibilityCutoff"),
        ("green_cutoff", "susceptibility_cutoff"), expected,
    ):
        assert runner.control["run"][name] == value
        assert runner.control["run"][alias] == value


@pytest.mark.parametrize("name,factor", [("GreenCutoff", 1), ("SusceptibilityCutoff", 2)])
@pytest.mark.parametrize("boundary", ["minimum", "maximum"])
def test_input_ctqmc_cutoff_inclusive_bounds(monkeypatch, tmp_path, name, factor, boundary):
    monkeypatch.chdir(tmp_path)
    value = factor * math.pi / 100 if boundary == "minimum" else 50.0
    _write_minimal_input(tmp_path / "input.ini", f"'{name}': {value!r},")
    runner = object.__new__(Run)
    runner.ReadInput()
    assert runner.control["run"][name] == value


@pytest.mark.parametrize("name", ["GreenCutoff", "SusceptibilityCutoff"])
@pytest.mark.parametrize("value", ["0", "-1", "0.01", "51", "float('nan')",
                                   "float('inf')", "-float('inf')", "'invalid'"])
def test_input_ctqmc_cutoff_rejects_invalid(monkeypatch, tmp_path, name, value):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", f"'{name}': {value},")
    with pytest.raises(ValueError, match=rf"{name}=.*finite.*\[.*MatsubaraCutOff=50"):
        object.__new__(Run).ReadInput()


@pytest.mark.parametrize("extra,name", [
    ("", "GreenCutoff"), ("'GreenCutoff': 0.1,", "SusceptibilityCutoff"),
])
def test_input_ctqmc_cutoff_validates_defaults(monkeypatch, tmp_path, extra, name):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", f"'MatsubaraCutOff': 1, {extra}")
    with pytest.raises(ValueError, match=name):
        object.__new__(Run).ReadInput()
