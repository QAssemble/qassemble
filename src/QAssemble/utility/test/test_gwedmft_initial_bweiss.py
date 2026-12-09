"""First-iteration GW+EDMFT bath and polarization checkpoint contracts."""

from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from QAssemble.BLocDyn import BLocDyn, BWeiss, PImp
from QAssemble.CTQMC import CTQMC
from QAssemble.Run import Run
from QAssemble.utility.DLR import DLR

from test_correlation_function_edmft import (
    _edmft_correlation_object,
    _install_fake_edmft_stack,
)
from test_run_input_convergence import _write_minimal_input


OPTION = "GWEDMFTInitialBWeiss"
ATTR = "gwedmft_initial_bweiss"
ALPHA = 0.375
KEY = "1"


@pytest.mark.parametrize("extra, expected", [
    ("", "pdc"),
    (f"'{OPTION}': 'PdC',", "pdc"),
    (f"'{OPTION}': 'bArE',", "bare"),
    (f"'{OPTION}': 'WLOC',", "wloc"),
])
def test_initial_bweiss_input_normalizes_choices(monkeypatch, tmp_path, extra, expected):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", extra, method="gw+edmft")
    runner = object.__new__(Run)

    runner.ReadInput()

    assert runner.control["run"][OPTION] == expected


@pytest.mark.parametrize("invalid", ["w_local", None])
def test_initial_bweiss_input_rejects_invalid_value(monkeypatch, tmp_path, invalid):
    monkeypatch.chdir(tmp_path)
    _write_minimal_input(tmp_path / "input.ini", f"'{OPTION}': {invalid!r},", method="gw+edmft")

    with pytest.raises(ValueError, match=OPTION):
        object.__new__(Run).ReadInput()

    assert not (tmp_path / "calc.h5").exists()


@pytest.mark.parametrize("mode", ["Auto", "Restart"])
def test_cli_resume_checks_normalized_choice_before_writing(monkeypatch, tmp_path, mode):
    monkeypatch.chdir(tmp_path)
    input_path = tmp_path / "input.ini"
    _write_minimal_input(input_path, f"'{OPTION}': 'bArE',", method="gw+edmft")
    runner = object.__new__(Run)
    runner.ReadInput()
    checkpoint = tmp_path / "calc.h5"
    with h5py.File(checkpoint, "a") as file:
        file.create_group("gwedmft").attrs[ATTR] = "bare"
    original = checkpoint.read_bytes()

    _write_minimal_input(input_path, f"'Mode': {mode!r}, '{OPTION}': 'wloc',", method="gw+edmft")
    with pytest.raises(RuntimeError, match=OPTION):
        Run()
    assert checkpoint.read_bytes() == original

    _write_minimal_input(input_path, f"'Mode': {mode!r}, '{OPTION}': 'BARE',", method="gw+edmft")
    runner.ReadInput()
    assert runner.control["run"][OPTION] == "bare"
    assert checkpoint.read_bytes() == original


@pytest.fixture
def first_iteration(monkeypatch, tmp_path):
    dlr = DLR(dict(beta=10.0, cutoff=8.0))
    pole = (1.0 / (1.0 + dlr.nu**2)).astype(complex).reshape(1, 1, 1, 1, -1)
    wloc, pdc_raw, pimp_raw = 1.0 - pole / 8, -pole / 32, -pole / 4 - pole**2 / 8

    def run(choice, consistent_seed):
        directory = tmp_path / str(choice)
        directory.mkdir()
        with monkeypatch.context() as patch:
            stack = _install_fake_edmft_stack(patch)
            corr = _edmft_correlation_object(stack.cf_mod, directory)
            corr.dlr = dlr
            control = corr.control["run"]
            control.update(method="gw+edmft", mix=ALPHA, GWEDMFTConsistentSeed=consistent_seed)
            if choice is not None:
                control[OPTION] = choice

            wloc_init = stack.WLoc.__init__
            gwloc_call = stack.GWLoc.__call__
            impurity_call = stack.ImpurityAction.__call__
            built_baths = []
            seed_bubble = SimpleNamespace(kf=np.asarray([55.0]), Save=lambda name: None)

            def make_wloc(obj, **kwargs):
                wloc_init(obj, **kwargs)
                obj.f = wloc.copy()

            def local_gw(obj):
                result = gwloc_call(obj)
                gloc = obj.kwargs["gloc"]
                pol = BLocDyn(corr.crystal, dlr, gloc.projector)
                pol.hdf5file, pol.group, pol.key = corr.hdf5path, "gwedmft", KEY
                pol.f = pdc_raw.copy()
                result.pol = pol
                return result

            def make_bath(**kwargs):
                bath = BWeiss(**kwargs)
                built_baths.append((bath, bath.f.copy()))
                return bath

            def impurity(obj):
                result = impurity_call(obj)
                ctqmc = object.__new__(CTQMC)
                ctqmc.key, ctqmc.control = KEY, control
                ctqmc.bweiss = obj.kwargs["bweiss"]
                ctqmc.pimp = PImp(
                    corr.crystal, dlr, ctqmc.bweiss.projector, KEY,
                    control=control, hdf5file=corr.hdf5path, group="gwedmft", iteration=1,
                )
                ctqmc._mix_pimp(1)
                ctqmc.pimp.Save("pimp")
                result.pimp = ctqmc.pimp
                return result

            patch.setattr(stack.WLoc, "__init__", make_wloc)
            patch.setattr(stack.GWLoc, "__call__", local_gw)
            patch.setattr(stack.cf_mod, "BWeiss", make_bath)
            patch.setattr(stack.cf_mod, "P", lambda **kwargs: seed_bubble)
            patch.setattr(PImp, "Cal", lambda obj: setattr(obj, "f", pimp_raw.copy()))
            patch.setattr(stack.ImpurityAction, "__call__", impurity)

            corr.GWEDMFT()

            (bath, bath_before_projection), = built_baths
            with h5py.File(corr.hdf5path, "r") as file:
                group = file["gwedmft"]
                assert group.attrs[ATTR] == (choice or "pdc")
                pimp = group[f"PImp/pimp.1.{KEY}"][()]
                seed_path = f"PImp/pimp.0.{KEY}"
                seed = group[seed_path][()] if seed_path in group else None
                pdc = group[f"Mixing/{KEY}/pdc/last.1"][()]
                saved_bath = group[f"BWeiss/bweiss.1.{KEY}"][()]
            np.testing.assert_array_equal(bath.f, saved_bath)
            np.testing.assert_array_equal(stack.PolC.instances[1].embedded[0][0], pimp)
            np.testing.assert_array_equal(stack.PolC.instances[1].dc[0].f, pdc)
            assert (stack.PolC.instances[0].gw is seed_bubble) == consistent_seed
        return SimpleNamespace(
            bath=bath, bath_before_projection=bath_before_projection,
            pimp=pimp, pdc=pdc, seed=seed,
        )

    return run, wloc, pdc_raw, pimp_raw


@pytest.mark.parametrize("consistent_seed", [False, True])
def test_default_bath_matches_pdc_and_previous_equations(first_iteration, consistent_seed):
    run, wloc, pdc_raw, pimp_raw = first_iteration
    implicit = run(None, consistent_seed)
    explicit = run("pdc", consistent_seed)

    np.testing.assert_allclose(implicit.bath_before_projection, wloc / (1 + wloc * pdc_raw),
                               rtol=1e-14, atol=0)
    for name in ("pimp", "pdc", "bath_before_projection"):
        np.testing.assert_array_equal(getattr(implicit, name), getattr(explicit, name))
    np.testing.assert_array_equal(implicit.bath.f, explicit.bath.f)
    np.testing.assert_array_equal(implicit.pdc, pdc_raw)
    if consistent_seed:
        np.testing.assert_array_equal(implicit.seed, pdc_raw)
        np.testing.assert_array_equal(explicit.seed, pdc_raw)
        np.testing.assert_array_equal(implicit.pimp, ALPHA * pimp_raw + (1 - ALPHA) * pdc_raw)
    else:
        assert implicit.seed is explicit.seed is None
        np.testing.assert_array_equal(implicit.pimp, pimp_raw)


@pytest.mark.parametrize("choice", ["bare", "wloc"])
@pytest.mark.parametrize("consistent_seed", [False, True])
def test_non_pdc_bath_and_first_mixing(first_iteration, choice, consistent_seed):
    run, wloc, pdc_raw, pimp_raw = first_iteration
    selected = run(choice, consistent_seed)
    reference = run("pdc", True)
    bath = selected.bath

    assert bath.p is None
    assert np.isnan(bath.denominator_smin)
    if choice == "bare":
        bare = np.broadcast_to(bath.vloc.vproj[KEY][..., None], wloc.shape)
        np.testing.assert_array_equal(selected.bath_before_projection, bare)
        np.testing.assert_array_equal(bath.f, bare)
        np.testing.assert_array_equal(bath.cf, np.zeros_like(bare))
        dyn = np.asarray(bath._as_dyn_dict(KEY)["1"])
        assert dyn.size == len(bath.dlr.MatsubaraBosonUniform())
        np.testing.assert_array_equal(dyn, np.zeros_like(dyn))
    else:
        # Selection precedes the common mixing and causal projection step.
        np.testing.assert_array_equal(selected.bath_before_projection, wloc)

    np.testing.assert_array_equal(selected.seed, np.zeros_like(pimp_raw))
    np.testing.assert_array_equal(selected.pimp, ALPHA * pimp_raw)
    np.testing.assert_array_equal(selected.pdc, ALPHA * pdc_raw)
    delta = selected.pimp - selected.pdc
    np.testing.assert_allclose(delta, ALPHA * (pimp_raw - pdc_raw), rtol=1e-14, atol=0)
    np.testing.assert_allclose(delta, reference.pimp - reference.pdc, rtol=1e-14, atol=0)


@pytest.mark.parametrize("mode", ["Auto", "Restart"])
@pytest.mark.parametrize("saved_choice", [None, "pdc", "bare"], ids=["legacy", "pdc", "bare"])
def test_initial_bweiss_checkpoint_mismatch_preserves_file(monkeypatch, tmp_path, mode, saved_choice):
    stack = _install_fake_edmft_stack(monkeypatch)
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path)
    corr.control["run"].update({"mode": mode, OPTION: "wloc"})
    checkpoint = Path(corr.hdf5path)
    with h5py.File(checkpoint, "w") as file:
        group = file.create_group("gwedmft")
        group.attrs["static_convention"] = 4
        if saved_choice is not None:
            group.attrs[ATTR] = saved_choice
        group.create_dataset("sentinel", data=[42.0])
        stack.cf_mod.IO.WriteBasisFingerprint(file, "gwedmft", corr.dlr)
    original = checkpoint.read_bytes()

    with pytest.raises(RuntimeError, match=f"{OPTION}|{ATTR}"):
        corr.GWEDMFT()

    assert checkpoint.read_bytes() == original
    assert not stack.ImpurityAction.instances
