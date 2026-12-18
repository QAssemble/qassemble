import importlib
import json
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from QAssemble.Run import Run
from QAssemble.utility.HDF5 import IO
from QAssemble.utility.Mixing import Mixing


def _input(path, method, nscf, mode, mixing):
    path.write_text(dedent(f"""\
        Crystal = {{'RVec': [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                   'Basis': [[[0, 0, 0], 1]], 'KGrid': [3, 1, 1], 'NElec': 1.0}}
        Hamiltonian = {{'OneBody': {{'Hopping': {{((0, 0), (0, 0)): {{0.2: [[1, 0, 0]]}}}},
                                     'Onsite': {{}}}},
                        'TwoBody': {{'Local': {{'Parameter': 'SlaterKanamori',
                                               'option': {{(0, 0): {{'U': 1.0}}}}}},
                                    'NonLocal': {{((0, 0), (0, 0)): {{0.08: [[1, 0, 0]]}}}}}}}}
        Control = {{'Method': {method!r}, 'Mode': {mode!r}, 'Prefix': 'calc',
                   'NSCF': {nscf}, 'beta': 20., 'MatsubaraCutOff': 6.,
                   'GreenCutoff': 1., 'SusceptibilityCutoff': 1.,
                   'Mix': 0.3, 'MixingMethod': {mixing!r}, 'NPulay': 2, 'MinSCF': 1}}
        Impurity = {{'impdict': {{'1': [[[0, 0]]]}}, 'equiv': {{'1': [[1]]}}}}
        """))


@pytest.fixture
def solver(monkeypatch):
    cf = importlib.import_module("QAssemble.CorrelationFunction")
    state = SimpleNamespace(calls=[], stop_at=None, previous_pimp_cache=[])

    def impurity_action(*, fweiss, bweiss, hdf5file, group, iteration, key, control,
                        bweiss_prepared=False):
        def solve():
            state.calls.append(iteration)
            dlr = fweiss.dlr
            hyb = fweiss.hyb
            if group == "edmft" and not bweiss_prepared:
                bweiss.Mixing(control=control)
                bweiss.Save("bweiss")

            def mix(name, value):
                return IO.MixComponent(
                    hdf5file, group, key, name, value, iter=iteration,
                    mix=control["mix"], method=control["mixing_method"],
                    npulay=control["npulay"], mixer=Mixing(),
                )

            # The torn call changes the solver response before it dies.
            amplitude = 0.01 * (iteration + 10 * (state.stop_at == iteration))
            sigh = np.full(hyb.shape[:-1], 0.1 * iteration)
            sigf = mix("sigfimp", np.full(hyb.shape[:-1], -0.013 * iteration))
            sigc = mix("sigimp", np.broadcast_to(amplitude / (1j * dlr.omega - 1.2), hyb.shape))
            gimp = np.broadcast_to(1 / (1j * dlr.omega + fweiss.mu - 0.1), hyb.shape)
            obsdir = Path(hdf5file).parent / "ctqmc" / f"impurity_{iteration}_{key}"
            obsdir.mkdir(parents=True, exist_ok=True)
            (obsdir / "params.obs.json").write_text(json.dumps({"partition": {
                "scalar": {"N": [0.3, 0.7]}, "sign": 0.875, "expansion histogram": [1, 2, 1],
            }}))
            result = SimpleNamespace(
                gimp=SimpleNamespace(f=gimp, occ=np.ones((1, 1, 1))),
                sighimp=SimpleNamespace(h=sigh),
                sigfimp=SimpleNamespace(s=sigf), sigimp=SimpleNamespace(f=sigc),
                diagnostics={"nimp": 1., "sign": 0.875, "histo_m1": 1., "histo_m2": 0.5},
            )
            datasets = {
                "GImp/gimp": gimp, "SigHImp/sighimp": sigh,
                "SigFImp/sigfimp": sigf, "SigCImp/sigimp": sigc,
            }
            if group == "edmft":
                cache_name = f"pimp_brd_prev.{key}"
                raw_pimp = -amplitude / (1 + dlr.nu**2).reshape(1, 1, 1, 1, -1)
                with h5py.File(hdf5file, "a") as handle:
                    cache = handle.get(f"{group}/PImp/{cache_name}")
                    state.previous_pimp_cache.append(None if cache is None else cache[()])
                    IO.CreateDataset(handle.require_group(f"{group}/PImp"), cache_name, raw_pimp)
                pimp = mix("pimp", raw_pimp)
                chi = -raw_pimp
                wimp = bweiss.Dyson(bweiss.f_to_solver, pimp)
                datasets.update({"Chi/chi": chi, "PImp/pimp": pimp, "WImp/wimp": wimp})
                result.chi = SimpleNamespace(f=chi)
                result.pimp = SimpleNamespace(f=pimp)
                result.wimp = SimpleNamespace(f=wimp)
            with h5py.File(hdf5file, "a") as handle:
                for path, value in datasets.items():
                    subgroup, stem = path.split("/")
                    IO.CreateDataset(handle.require_group(f"{group}/{subgroup}"),
                                     f"{stem}.{iteration}.{key}", value)
            if state.stop_at == iteration:
                raise RuntimeError("deterministic torn solver call")
            return result

        return solve

    monkeypatch.setattr(cf, "ImpurityAction", impurity_action)

    def build(path, method, nscf, mode="FromScratch", mixing="linear"):
        path.mkdir(exist_ok=True)
        monkeypatch.chdir(path)
        _input(path / "input.ini", method, nscf, mode, mixing)
        run = object.__new__(Run)
        run.ReadInput()
        return cf.CorrelationFunction(run.control)

    state.build = build
    return state


def _stems(method):
    stems = ["G/gkf", "G/mu", "Hyb/hyb", "BWeiss/bweiss",
             "EImp/eimp", "EImp/eimp_solver", "SigHLoc/sighloc",
             "SigHImp/sighimp", "SigFImp/sigfimp", "SigCImp/sigimp"]
    if method == "edmft":
        stems += ["W/wkf", "PImp/pimp", "Chi/chi", "WImp/wimp"]
    return stems


def _same_iterations(expected, actual, method, iterations):
    with h5py.File(expected / "calc.h5", "r") as left, h5py.File(actual / "calc.h5", "r") as right:
        for iteration in iterations:
            static_stems = ["SigH/sigh_mixed.k"]
            if method == "edmft":
                static_stems.append("SigF/sigf_mixed.k")
            for stem in static_stems:
                path = f"{method}/{stem}.{iteration}"
                assert left[path][()].tobytes() == right[path][()].tobytes(), path
            for stem in _stems(method):
                key_suffix = "" if stem.startswith(("G/", "W/")) else ".1"
                path = f"{method}/{stem}.{iteration}{key_suffix}"
                a, b = left[path], right[path]
                assert (a.shape, a.dtype) == (b.shape, b.dtype), path
                assert a[()].tobytes() == b[()].tobytes(), path


def _run(corr, method):
    getattr(corr, method.upper())()


@pytest.mark.parametrize("method", ["dmft", "edmft"])
@pytest.mark.parametrize(("mixing", "mode"), [("linear", "Restart"), ("pulay", "Auto")])
def test_split_matches_continuous(solver, tmp_path, method, mixing, mode):
    full, split = tmp_path / "full", tmp_path / "split"
    _run(solver.build(full, method, 4, mixing=mixing), method)
    _run(solver.build(split, method, 2, mixing=mixing), method)
    assert IO.LastCompleteIteration(split / "calc.h5", method, ["1"], 4) == 2

    solver.calls.clear()
    _run(solver.build(split, method, 4, mode, mixing), method)
    assert solver.calls == [3, 4]
    _same_iterations(full, split, method, range(1, 5))
    with h5py.File(full / "calc.h5", "r") as left, h5py.File(split / "calc.h5", "r") as right:
        assert left[method].attrs["hartree_scheme"] == "lattice"
        assert right[method].attrs["hartree_scheme"] == "lattice"
        if method == "edmft":
            path = "edmft/BWeiss/bweiss.3.1_to_solver"
            assert np.ptp(left[path][()].real) > 1.e-8
            assert left[path][()].tobytes() == right[path][()].tobytes()
        if mixing == "pulay":
            assert f"{method}/Mixing/1/sighimp" not in right
            assert f"{method}/Mixing/1/sigfimp" in right
            assert right[f"{method}/Mixing/1/sigimp"].attrs["num_history"] == 2
            assert f"{method}/Mixing/global/sigh" in right
            if method == "edmft":
                assert "edmft/Mixing/global/sigf" in right
    rows = [json.loads(line) for line in (split / "convergence.jsonl").read_text().splitlines()]
    reference = [json.loads(line) for line in (full / "convergence.jsonl").read_text().splitlines()]
    assert [row["iter"] for row in rows] == [1, 2, 3]
    assert rows == reference


@pytest.mark.parametrize("method", ["dmft", "edmft"])
def test_from_scratch_does_not_resume_existing_checkpoint(solver, tmp_path, method):
    full, reset = tmp_path / "full", tmp_path / "reset"
    _run(solver.build(full, method, 2), method)
    _run(solver.build(reset, method, 2), method)
    with h5py.File(reset / "calc.h5", "a") as handle:
        handle[f"{method}/G/gkf.1"][...] = 100.
        handle[f"{method}/Mixing/1/sigimp/last"][...] = 100.

    solver.calls.clear()
    _run(solver.build(reset, method, 2), method)
    assert solver.calls == [1, 2]
    _same_iterations(full, reset, method, [1, 2])


@pytest.mark.parametrize("method", ["dmft", "edmft"])
def test_torn_from_scratch_ignores_previous_generation(solver, tmp_path, method):
    _run(solver.build(tmp_path, method, 3), method)
    solver.stop_at = 2
    with pytest.raises(RuntimeError, match="deterministic torn solver call"):
        _run(solver.build(tmp_path, method, 3), method)
    path = tmp_path / "calc.h5"
    with h5py.File(path, "r") as handle:
        assert f"{method}/G/gkf.3" in handle
        assert handle[method].attrs["last_complete_iteration"] == 1
    assert IO.LastCompleteIteration(path, method, ["1"], 3) == 1
    solver.stop_at = None
    solver.calls.clear()
    _run(solver.build(tmp_path, method, 3, "Restart"), method)
    assert solver.calls == [2, 3]


@pytest.mark.parametrize("method", ["dmft", "edmft"])
def test_torn_step_resumes_with_previous_mixing_and_bath(solver, tmp_path, method):
    full, torn = tmp_path / "full", tmp_path / "torn"
    _run(solver.build(full, method, 4), method)
    reference_cache = solver.previous_pimp_cache.copy()
    solver.previous_pimp_cache.clear()
    solver.stop_at = 3
    with pytest.raises(RuntimeError, match="deterministic torn solver call"):
        _run(solver.build(torn, method, 4), method)
    path = torn / "calc.h5"
    with h5py.File(path, "a") as handle:
        assert handle[f"{method}/Mixing/1/sigimp"].attrs["last_iter"] == 3
        # Imitate an interrupted terminal write just after saving G.
        handle[f"{method}/G/gkf.3"] = handle[f"{method}/G/gkf.2"][()]
        if method == "edmft":
            handle[f"{method}/G/mu.3"] = handle[f"{method}/G/mu.2"][()]
    assert IO.LastCompleteIteration(path, method, ["1"], 4) == 2

    solver.stop_at = None
    solver.calls.clear()
    solver.previous_pimp_cache.clear()
    _run(solver.build(torn, method, 4, "Restart"), method)
    assert solver.calls == [3, 4]
    _same_iterations(full, torn, method, [3, 4])
    if method == "edmft":
        np.testing.assert_array_equal(solver.previous_pimp_cache[0], reference_cache[2])


@pytest.mark.parametrize("method", ["dmft", "edmft"])
@pytest.mark.parametrize(("mode", "fingerprint"), [("Auto", "missing"), ("Restart", "changed")])
def test_restart_rejects_missing_or_wrong_dlr_basis(solver, tmp_path, method, mode, fingerprint):
    _run(solver.build(tmp_path, method, 1), method)
    path = tmp_path / "calc.h5"
    with h5py.File(path, "a") as handle:
        assert "basis_fingerprint" in handle[method].attrs
        if fingerprint == "changed":
            handle[method].attrs["basis_fingerprint"] = "{}"
        else:
            del handle[method].attrs["basis_fingerprint"]
    original = path.read_bytes()

    solver.calls.clear()
    with pytest.raises(RuntimeError, match="DLR basis fingerprint"):
        _run(solver.build(tmp_path, method, 2, mode), method)
    assert solver.calls == []
    assert path.read_bytes() == original


@pytest.mark.parametrize("method", ["dmft", "edmft"])
@pytest.mark.parametrize("mode", ["Auto", "Restart"])
@pytest.mark.parametrize("scheme", ["missing", "impurity"])
def test_restart_rejects_missing_or_wrong_hartree_scheme_before_mutation(
    solver, tmp_path, method, mode, scheme,
):
    _run(solver.build(tmp_path, method, 1), method)
    path = tmp_path / "calc.h5"
    with h5py.File(path, "a") as handle:
        if scheme == "missing":
            del handle[method].attrs["hartree_scheme"]
        else:
            handle[method].attrs["hartree_scheme"] = "impurity"
    original = path.read_bytes()
    solver.calls.clear()

    with pytest.raises(RuntimeError, match="hartree_scheme"):
        _run(solver.build(tmp_path, method, 2, mode), method)

    assert solver.calls == []
    assert path.read_bytes() == original


@pytest.mark.parametrize("method", ["dmft", "edmft", "gw+edmft", "hf"])
@pytest.mark.parametrize("mode", ["FromScratch", "Restart", "Auto"])
def test_nscf_extension_is_scoped_to_local_and_gwedmft_resume(method, mode):
    run = object.__new__(Run)
    saved = {"Control": {"Method": method, "Mode": "FromScratch", "NSCF": 4, "Mix": 0.3}}

    def current(nscf, mix=0.3):
        return {"Control": {"Method": method, "Mode": mode, "NSCF": nscf, "Mix": mix}}

    allowed = method in {"dmft", "edmft", "gw+edmft"} and mode in {"Restart", "Auto"}
    assert run.CheckInput(saved, current(5)) is allowed
    assert not run.CheckInput(saved, current(3))
    assert run.CheckInput(saved, current(4))
    assert not run.CheckInput(saved, current(5, mix=0.5))
