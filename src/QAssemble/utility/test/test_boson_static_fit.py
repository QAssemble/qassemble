"""Full last-five tail convention and instantaneous bosonic terms."""
from importlib import import_module
from types import SimpleNamespace
import h5py
import numpy as np
import pytest
from QAssemble.BLocDyn import BLocDyn, BWeiss, WLoc
from QAssemble.utility.DLR import DLR


def full_static_reference(values, nu, tail_points=5):
    # FullGWEDMFT/bin/causal_boson.py:fit_boson_static_tail (0e9b72d).
    arr = np.asarray(values, dtype=np.complex128)
    nonzero = np.flatnonzero(np.abs(nu)>0)
    if nonzero.size < 2:
        return complex(arr[-1]), 0.0
    idx = nonzero[-min(int(tail_points), nonzero.size):]
    x = 1.0 / nu[idx]**2
    coeff, *_ = np.linalg.lstsq(np.column_stack((np.ones_like(x), x)), arr[idx], rcond=None)
    return complex(coeff[0]), float(np.real(coeff[1]))


def fixtures():
    dlr=DLR(dict(beta=20.,cutoff=8.))
    crystal=SimpleNamespace(ns=1)
    projector=SimpleNamespace(bprojector={"1":np.ones((1,1,1))},equiv={"1":np.ones((1,1),int)},
                              blocal2pair={"1":[{0:(0,0)}]},ProbFPair2Borb=lambda *args:0,
                              DensityBorbs=lambda key:[0])
    return dlr,crystal,projector


@pytest.fixture
def forbid_boson_qp(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("CausalBosonProjector was constructed with BosonCausalProjection disabled")

    monkeypatch.setattr(import_module("QAssemble.BLocDyn"), "CausalBosonProjector", forbidden)


@pytest.mark.parametrize("project_first", [False, True], ids=["mix-then-fit", "fit-then-mix"])
def test_bweiss_static_fit_without_qp_preserves_two_iterations(tmp_path, forbid_boson_qp, project_first):
    dlr, crystal, projector = fixtures()
    v = np.full((1, 1, 1, 1), 4.0)
    vloc = SimpleNamespace(vproj={"1": v})
    path = str(tmp_path / "static_bath.h5")
    control = dict(BWeissProjectFirst=project_first, mix=0.5, mixing_method="linear", npulay=5)
    previous_cf = previous_static = None

    for iteration in (1, 2):
        correlated = iteration * (0.02 - 0.1 / (dlr.nu**2 + 0.6**2))
        bath = BWeiss(
            crystal, dlr, projector, "1", vloc=vloc, w=v[..., None] + correlated,
            hdf5file=path, group="gwedmft", iteration=iteration,
            static_fit=True, causal_projection=False,
        )
        fit_input = bath.cf.copy()
        if not project_first and previous_cf is not None:
            fit_input = 0.5 * (fit_input + previous_cf)

        bath.Mixing(control)

        np.testing.assert_array_equal(bath.raw_uniform, dlr.MatsubaraDLR2UniformGrid(fit_input, sign=1))
        for value in (bath.cf, bath.cstatic, bath.c2_mixed):
            assert np.all(np.isfinite(value))
        expected_static = bath._projection_cstatic
        if project_first and previous_static is not None:
            expected_static = 0.5 * (expected_static + previous_static)
        np.testing.assert_array_equal(bath.cstatic, expected_static)
        if not project_first:
            # The fit changes the raw mixed array, so storing it would fail the history checks.
            assert bath.projection_delta_abs > 0
            np.testing.assert_array_equal(bath.c2_mixed, bath._projection_c2)

        with h5py.File(path, "r") as handle:
            mixing = handle["gwedmft/Mixing/1/bweiss"]
            assert mixing.attrs["last_iter"] == iteration
            np.testing.assert_array_equal(mixing["last"][()], bath.cf)
            np.testing.assert_array_equal(mixing[f"last.{iteration}"][()], bath.cf)
            cache = handle["gwedmft/BWeiss"]
            np.testing.assert_array_equal(cache["bweiss_brd_prev.1"][()], bath.cf)
            np.testing.assert_array_equal(cache["bweiss_cstatic_brd_prev.1"][()], bath.cstatic)
        previous_cf, previous_static = bath.cf.copy(), bath.cstatic.copy()


def test_edmft_bweiss_without_static_fit_or_qp_rebuilds_bath(tmp_path, forbid_boson_qp):
    dlr, crystal, projector = fixtures()
    v = np.full((1, 1, 1, 1), 4.0)
    correlated = 0.04 - 0.1 / (dlr.nu**2 + 0.6**2)
    bath = BWeiss(
        crystal, dlr, projector, "1", vloc=SimpleNamespace(vproj={"1": v}),
        w=v[..., None] + correlated, hdf5file=str(tmp_path / "edmft.h5"),
        group="edmft", iteration=1, static_fit=False, causal_projection=False,
    )
    raw_cf = bath.cf.copy()
    assert bath.cstatic is None
    np.testing.assert_array_equal(bath._ProjectBath(raw_cf), raw_cf)
    np.testing.assert_array_equal(bath._projection_cstatic, np.zeros_like(v))

    bath.Mixing(dict(mix=0.5, mixing_method="linear", npulay=5))

    assert bath.cstatic is None
    assert bath.projection_delta_abs == 0.0
    np.testing.assert_array_equal(bath.cf, raw_cf)
    np.testing.assert_array_equal(bath.ct, bath.F2T(raw_cf))
    np.testing.assert_array_equal(bath.t, bath.F2T(raw_cf + v[..., None]))
    np.testing.assert_array_equal(bath.cf_uniform, dlr.MatsubaraDLR2UniformGrid(raw_cf, sign=1))
    assert np.all(np.isfinite(bath.f_to_solver_uniform))


def test_wloc_causal_mode_without_qp_subtracts_fitted_static(tmp_path, forbid_boson_qp):
    dlr, crystal, projector = fixtures()
    v = np.full((1, 1, 1, 1), 4.0)
    correlated = 0.05 - 0.7 / (dlr.nu**2 + 0.6**2)
    wloc = WLoc(
        crystal, dlr, projector, "1", wlat=(v[..., None] + correlated)[..., None, :], vloc=v,
        hdf5file=str(tmp_path / "wloc.h5"), group="gwedmft", iteration=1,
        causal=True, causal_projection=False,
    )

    np.testing.assert_array_equal(wloc.cstatic, wloc._projection_cstatic)
    assert np.all(np.abs(wloc.cstatic) > 1e-3)
    assert np.all(np.isfinite(wloc.ct))
    np.testing.assert_array_equal(wloc.ct, wloc.F2T(wloc.cf - wloc.cstatic[..., None]))


def test_bweiss_bare_start_has_zero_dynamic_interaction_after_mixing(tmp_path):
    dlr, crystal, projector = fixtures()
    v = np.full((1, 1, 1, 1), 4.0)
    w = SimpleNamespace(f=np.repeat(v[..., None], len(dlr.nu), axis=4))
    bath = BWeiss(
        crystal, dlr, projector, '1', vloc=SimpleNamespace(vproj={'1': v}),
        w=w, p=None, static_fit=True, hdf5file=str(tmp_path / 'bare.h5'),
        group='gwedmft', iteration=1,
    )
    bath.Mixing(dict(mix=.5, mixing_method='linear', npulay=5))

    assert np.all(np.isfinite(bath.cf_uniform))
    np.testing.assert_allclose(bath.cf_uniform, 0.0, atol=1e-12)
    np.testing.assert_allclose(bath._as_dyn_dict('1')['1'], 0.0, atol=1e-12)
    np.testing.assert_allclose(bath.f_to_solver_uniform, 4.0, atol=1e-12)


@pytest.mark.parametrize("static", [0.,0.05])
def test_static_tail_matches_full_reference(static):
    dlr,crystal,projector=fixtures()
    local=BLocDyn(crystal,dlr,projector)
    nu=dlr.MatsubaraBosonUniform()
    values=static-0.7/(nu**2+0.6**2)
    moment,high=local.Moment(values[None,None,None,None,:],grid="uniform",oddzero=True,
                              highzero=False,tail_points=5,tail_log_spaced=False)
    c0,c2=full_static_reference(values,nu)
    np.testing.assert_allclose(high[0,0,0,0],c0,atol=1e-10)
    np.testing.assert_allclose(-moment[0,0,0,0,1],c2,atol=1e-10)
    np.testing.assert_array_equal(moment[..., [0,2]],0)


def test_wloc_static_does_not_contaminate_tau_and_saves_diagnostics(tmp_path):
    dlr,crystal,projector=fixtures()
    v=np.ones((1,1,1,1))*4.
    pole=(-0.7/(dlr.nu**2+0.6**2))[None,None,None,None,:]
    path=str(tmp_path/'static.h5')
    objects=[]
    for index,constant in enumerate((0.,0.05)):
        w=WLoc(crystal,dlr,projector,'1',wlat=(v[...,None]+pole+constant)[...,None,:],
               vloc=v,causal=True,hdf5file=path,group=f'case{index}',iteration=1)
        w.Save('wloc')
        objects.append(w)
    np.testing.assert_allclose(objects[0].ct,objects[1].ct,atol=1e-6,rtol=1e-6)
    np.testing.assert_allclose(objects[1].cstatic-objects[0].cstatic,0.05,atol=1e-10)
    with h5py.File(path,'r') as handle:
        for suffix in ('raw_uniform','cstatic','c2','projection_delta_abs','projection_delta_rel'):
            assert 'wloc.1.1_'+suffix in handle['case1/WLoc']
        np.testing.assert_allclose(handle['case1/WLoc/wloc_cstatic_brd_prev.1'][()],objects[1].cstatic)


def test_bweiss_pure_static_survives_solver_grid_without_tau_term(tmp_path):
    dlr,crystal,projector=fixtures()
    v=np.ones((1,1,1,1))*4.
    w=np.broadcast_to((v+0.05)[...,None],(1,1,1,1,len(dlr.nu))).copy()
    bath=BWeiss(crystal,dlr,projector,'1',vloc=SimpleNamespace(vproj={'1':v}),w=w,
                 p=np.zeros_like(w),static_fit=True,hdf5file=str(tmp_path/'bath.h5'),group='gwedmft',iteration=1)
    bath.Mixing(dict(mix=.5,mixing_method='linear',npulay=5))
    np.testing.assert_allclose(bath.cstatic,0.05,atol=1e-10)
    np.testing.assert_allclose(bath.ct,0.,atol=1e-8)
    np.testing.assert_allclose(bath.cf_to_solver_uniform,0.05,atol=1e-10)
    np.testing.assert_allclose(bath.f_to_solver_uniform,4.05,atol=1e-10)
    bath.Save('bweiss')
    with h5py.File(bath.hdf5file,'r') as handle:
        assert 'bweiss.1.1_cstatic' in handle['gwedmft/BWeiss']


@pytest.mark.parametrize('static_fit', [False, True])
@pytest.mark.parametrize('with_p', [False, True])
def test_bweiss_cal_does_not_project(monkeypatch, tmp_path, static_fit, with_p):
    dlr, crystal, projector = fixtures()
    v = np.ones((1, 1, 1, 1)) * 4.0
    pole = (-0.7 / (dlr.nu**2 + 0.6**2))[None, None, None, None, :]
    w = v[..., None] + pole + 0.05
    p = np.full_like(w, -0.01) if with_p else None
    bath = BWeiss(crystal, dlr, projector, '1',
                  vloc=SimpleNamespace(vproj={'1': v}), p=p,
                  static_fit=static_fit, hdf5file=str(tmp_path / 'bath.h5'),
                  group='gwedmft', iteration=2)
    bath.w = w
    previous_cf = np.full_like(w, -0.2)
    previous_static = np.full_like(v, 0.03)
    bath.WriteBrdPrev('bweiss', previous_cf)
    bath.WriteBrdPrev('bweiss_cstatic', previous_static)

    def unexpected_projection(*args, **kwargs):
        pytest.fail('Cal must leave projection and cache updates to Mixing')

    monkeypatch.setattr(bath, 'CausalProjection', unexpected_projection)
    monkeypatch.setattr(bath, '_StaticFitProjection', unexpected_projection)
    monkeypatch.setattr(bath, 'WriteBrdPrev', unexpected_projection)
    raw_f = w if p is None else bath.Dyson(w, -p)
    bath.Cal()
    np.testing.assert_allclose(bath.f, raw_f)
    np.testing.assert_allclose(bath.cf, raw_f - v[..., None])
    np.testing.assert_allclose(bath.cf_raw, bath.cf)
    assert not np.shares_memory(bath.cf_raw, bath.cf)
    np.testing.assert_allclose(bath.cf_uniform,
                               dlr.MatsubaraDLR2UniformGrid(bath.cf, sign=1))
    np.testing.assert_array_equal(bath.ReadBrdPrev('bweiss', w.shape), previous_cf)
    np.testing.assert_array_equal(bath.ReadBrdPrev('bweiss_cstatic', v.shape),
                                  previous_static)
    assert np.isnan(bath.projection_delta_abs)
    assert np.isnan(bath.projection_delta_rel)
    if static_fit:
        np.testing.assert_array_equal(bath.cstatic, np.zeros_like(v))
    bath.Save('bweiss')
    with h5py.File(bath.hdf5file, 'r') as handle:
        group = handle['gwedmft/BWeiss']
        np.testing.assert_allclose(group['bweiss.2.1_correlated'][()], bath.cf)
        np.testing.assert_allclose(group['bweiss.2.1_correlated_raw'][()], bath.cf_raw)
        assert group['bweiss.2.1_correlated_raw'].attrs['stage'] == 'before mixing'
        assert np.isnan(group['bweiss.2.1_projection_delta_rel'][()])
        np.testing.assert_allclose(group['bweiss.2.1_c2_raw'][()], bath.c2_raw)
        assert 'bweiss.2.1_c2_mixed' not in group


@pytest.mark.parametrize('static_fit', [False, True])
def test_bweiss_mix_project_save_roundtrip(monkeypatch, tmp_path, static_fit):
    dlr, crystal, projector = fixtures()
    v = np.ones((1, 1, 1, 1)) * 4.0
    path = str(tmp_path / 'bath.h5')
    calls = []
    project = BWeiss.CausalProjection

    def record_projection(self, value, **kwargs):
        calls.append((np.array(value, copy=True), kwargs))
        return project(self, value, **kwargs)

    monkeypatch.setattr(BWeiss, 'CausalProjection', record_projection)
    previous_cf = previous_static = None
    for iteration in (1, 2):
        pole = (-0.1 * iteration / (dlr.nu**2 + 0.6**2))[None, None, None, None, :]
        bath = BWeiss(crystal, dlr, projector, '1',
                      vloc=SimpleNamespace(vproj={'1': v}), w=v[..., None] + pole,
                      static_fit=static_fit, hdf5file=path, group='gwedmft',
                      iteration=iteration)
        assert len(calls) == iteration - 1
        raw_cf = bath.cf.copy()
        if static_fit:
            raw_src = dlr.MatsubaraDLR2UniformGrid(raw_cf, sign=1)
            moment_kw = dict(grid='uniform', highzero=False, tail_points=5,
                             tail_log_spaced=False)
        else:
            raw_src, moment_kw = raw_cf, dict(grid='dlr', highzero=True)
        expected_c2_raw = -bath.Moment(raw_src, oddzero=True, **moment_kw)[0][..., 1]
        np.testing.assert_allclose(bath.c2_raw, expected_c2_raw)
        bath.Save('bweiss')
        mixed_cf = raw_cf if iteration == 1 else 0.5 * (raw_cf + previous_cf)
        bath.Mixing(dict(mix=.5, mixing_method='linear', npulay=5))
        assert len(calls) == iteration
        projected_input, kwargs = calls[-1]
        assert 'enforce_moments' not in kwargs
        expected_input = (dlr.MatsubaraDLR2UniformGrid(mixed_cf, sign=1)
                          if static_fit else mixed_cf)
        np.testing.assert_allclose(projected_input, expected_input)
        expected_c2_mixed = -bath.Moment(expected_input, oddzero=True, **moment_kw)[0][..., 1]
        np.testing.assert_allclose(bath.c2_mixed, expected_c2_mixed)
        if iteration == 1:
            assert kwargs['fallback_matrix'] is None
        else:
            np.testing.assert_allclose(kwargs['fallback_matrix'], previous_cf)
            if static_fit:
                np.testing.assert_allclose(kwargs['fallback_static'], previous_static)
        np.testing.assert_allclose(bath.projection_delta_abs,
                                   np.max(np.abs(bath.cf - mixed_cf)))
        np.testing.assert_allclose(bath.projection_delta_rel,
                                   np.linalg.norm(bath.cf - mixed_cf)
                                   / max(np.linalg.norm(mixed_cf), np.finfo(float).eps))
        bath.Save('bweiss')
        with h5py.File(path, 'r') as handle:
            group = handle['gwedmft/BWeiss']
            name = f'bweiss.{iteration}.1'
            np.testing.assert_allclose(group[name][()], bath.f)
            np.testing.assert_allclose(group[name + '_correlated'][()], bath.cf)
            np.testing.assert_allclose(group[name + '_correlated_raw'][()], raw_cf)
            assert group[name + '_correlated_raw'].attrs['stage'] == 'before mixing'
            np.testing.assert_allclose(group[name + '_to_solver'][()], bath.f_to_solver)
            np.testing.assert_allclose(group[name + '_correlated_uniform'][()],
                                       bath.cf_uniform)
            np.testing.assert_allclose(group['bweiss_brd_prev.1'][()], bath.cf)
            np.testing.assert_allclose(group[name + '_c2_raw'][()], bath.c2_raw)
            np.testing.assert_allclose(group[name + '_c2_mixed'][()], bath.c2_mixed)
            for stage in ('raw', 'mixed'):
                assert group[name + '_c2_' + stage].attrs['grid'] == ('uniform' if static_fit else 'dlr')
            if static_fit:
                np.testing.assert_allclose(group[name + '_raw_uniform'][()], expected_input)
                assert group[name + '_raw_uniform'].attrs['stage'] == 'after mixing, before projection'
            np.testing.assert_allclose(handle['gwedmft/Mixing/1/bweiss/last'][()], bath.cf)
        previous_cf = bath.cf.copy()
        if static_fit:
            previous_static = bath.cstatic.copy()


@pytest.mark.parametrize('static_fit', [False, True])
@pytest.mark.parametrize('mix_u', [None, 0.25], ids=['legacy-control', 'mix-u'])
def test_bweiss_project_then_mix_roundtrip(monkeypatch, tmp_path, static_fit, mix_u):
    dlr, crystal, projector = fixtures()
    v = np.full((1, 1, 1, 1), 4.0)
    path = str(tmp_path / 'project_first.h5')
    control = dict(BWeissProjectFirst=True, mix=0.5, mixing_method='linear', npulay=5)
    if mix_u is not None:
        control['mix_u'] = mix_u
    alpha = 0.5 if mix_u is None else mix_u
    calls = []
    project = BWeiss.CausalProjection

    def record_projection(self, value, **kwargs):
        projected = project(self, value, **kwargs)
        calls.append((value.copy(), projected.copy(), self._projection_cstatic.copy(), kwargs))
        return projected

    def projection_grid(value):
        return dlr.MatsubaraDLR2UniformGrid(value, sign=1) if static_fit else value

    monkeypatch.setattr(BWeiss, 'CausalProjection', record_projection)
    previous_cf = previous_static = None
    for iteration, amplitude in enumerate((-0.1, 0.2), start=1):
        # The second raw bath has a moment incompatible with the pole sign.
        pole = (amplitude / (dlr.nu**2 + 0.6**2))[None, None, None, None, :]
        w = v[..., None] + pole + (0.02 * iteration if static_fit else 0.0)
        bath = BWeiss(crystal, dlr, projector, '1',
                      vloc=SimpleNamespace(vproj={'1': v}), w=w,
                      static_fit=static_fit, hdf5file=path, group='gwedmft',
                      iteration=iteration)
        raw_cf = bath.cf.copy()
        if iteration == 1:
            bath.Mixing(control)
        else:
            with pytest.warns(RuntimeWarning, match='hard moment constraint infeasible; dropped'):
                bath.Mixing(control)
        assert len(calls) == iteration
        projection_input, projected, projected_static, kwargs = calls[-1]
        np.testing.assert_array_equal(projection_input, projection_grid(raw_cf))
        if iteration == 1:
            assert kwargs['fallback_matrix'] is None
        else:
            np.testing.assert_array_equal(kwargs['fallback_matrix'], previous_cf)
            if static_fit:
                np.testing.assert_array_equal(kwargs['fallback_static'], previous_static)
        expected_cf = projected if iteration == 1 else alpha * projected + (1 - alpha) * previous_cf
        if static_fit:
            expected_static = (projected_static if iteration == 1
                               else alpha * projected_static + (1 - alpha) * previous_static)
            np.testing.assert_array_equal(bath.cstatic, expected_static)
            np.testing.assert_allclose(bath.ct, bath.F2T(expected_cf - expected_static[..., None]))
        np.testing.assert_array_equal(bath.cf, expected_cf)
        np.testing.assert_allclose(bath.f_to_solver, expected_cf + v[..., None])
        np.testing.assert_allclose(bath._as_dyn_dict('1')['1'], bath.cf_uniform.ravel().real)
        np.testing.assert_allclose(bath.projection_delta_abs, np.max(np.abs(projected - raw_cf)))
        np.testing.assert_allclose(bath.projection_delta_rel,
                                   np.linalg.norm(projected - raw_cf)
                                   / max(np.linalg.norm(raw_cf), np.finfo(float).eps))
        grid = 'uniform' if static_fit else 'dlr'
        moment_kw = dict(grid=grid, highzero=not static_fit)
        if static_fit:
            moment_kw.update(tail_points=5, tail_log_spaced=False)
        expected_c2 = -bath.Moment(projection_grid(expected_cf), oddzero=True, **moment_kw)[0][..., 1]
        np.testing.assert_allclose(bath.c2_mixed, expected_c2, atol=1e-10)

        bath.Save('bweiss')
        with h5py.File(path, 'r') as handle:
            group = handle['gwedmft/BWeiss']
            name = f'bweiss.{iteration}.1'
            assert group[name].attrs['projection_order'] == 'project_then_mix'
            np.testing.assert_array_equal(group[name + '_correlated'][()], expected_cf)
            np.testing.assert_array_equal(group[name + '_correlated_raw'][()], raw_cf)
            np.testing.assert_array_equal(group[name + '_to_solver'][()], bath.f_to_solver)
            np.testing.assert_array_equal(group['bweiss_brd_prev.1'][()], expected_cf)
            np.testing.assert_array_equal(handle['gwedmft/Mixing/1/bweiss/last'][()], expected_cf)
            assert group[name + '_c2_mixed'].attrs['stage'] == 'after projection and mixing'
            assert group[name + '_c2_mixed'].attrs['grid'] == grid
            np.testing.assert_allclose(group[name + '_c2_mixed'][()], expected_c2, atol=1e-10)
            if static_fit:
                assert group[name + '_raw_uniform'].attrs['stage'] == 'before projection and mixing'
                np.testing.assert_array_equal(group[name + '_raw_uniform'][()], projection_input)
                np.testing.assert_array_equal(group[name + '_cstatic'][()], expected_static)
                np.testing.assert_array_equal(group['bweiss_cstatic_brd_prev.1'][()], expected_static)
        previous_cf, previous_static = bath.cf, bath.cstatic


def test_bweiss_project_then_mix_rejects_stale_projection_cache(tmp_path):
    dlr, crystal, projector = fixtures()
    v = np.full((1, 1, 1, 1), 4.0)
    pole = (-0.1 / (dlr.nu**2 + 0.6**2))[None, None, None, None, :]
    path = str(tmp_path / 'stale_cache.h5')
    control = dict(BWeissProjectFirst=True, mix=0.5, mixing_method='linear', npulay=5)
    bath = BWeiss(crystal, dlr, projector, '1',
                  vloc=SimpleNamespace(vproj={'1': v}), w=v[..., None] + pole,
                  static_fit=True, hdf5file=path, group='gwedmft', iteration=1)
    bath.Mixing(control)
    previous_cf = bath.cf.copy()
    stale_cf = previous_cf + 0.01
    bath.WriteBrdPrev('bweiss', stale_cf)
    bath.iteration = 2
    bath.w = v[..., None] + 2 * pole
    bath.Cal()

    with pytest.raises(RuntimeError, match='matching mixing history and projection caches'):
        bath.Mixing(control)

    with h5py.File(path, 'r') as handle:
        mixing = handle['gwedmft/Mixing/1/bweiss']
        np.testing.assert_array_equal(mixing['last'][()], previous_cf)
        assert mixing.attrs['last_iter'] == 1
        np.testing.assert_array_equal(handle['gwedmft/BWeiss/bweiss_brd_prev.1'][()], stale_cf)


@pytest.mark.parametrize("fallback_call", [3, 4], ids=["x_only", "d_only"])
def test_pair_fallback_tracks_selected_static_and_leaves_no_tau_constant(monkeypatch, fallback_call):
    import importlib

    module = importlib.import_module("QAssemble.BLocDyn")
    dlr, crystal, projector = fixtures()
    local = BLocDyn(crystal, dlr, projector)
    current = np.array([[1.0, 0.2], [0.2, 2.0]])[:, :, None, None]
    previous = np.array([[3.0, 0.4], [0.4, 4.0]])[:, :, None, None]
    raw = np.repeat(current[..., None], len(dlr.MatsubaraBosonUniform()), axis=-1)
    fallback = np.repeat(previous[..., None], len(dlr.nu), axis=-1)
    calls = []

    def select(projector, target, tail, **kwargs):
        calls.append(target)
        return kwargs["fallback_channel"] if len(calls) == fallback_call else target

    monkeypatch.setattr(module, "ProjectBosonComponentWithFallback", select)
    out = local.CausalProjection(
        raw, grid="uniform", oddzero=True, highzero=False,
        tail_points=5, tail_log_spaced=False, fallback_matrix=fallback, fallback_static=previous,
    )

    assert len(calls) == 4
    x_static = previous.sum() if fallback_call == 3 else current.sum()
    d_static = np.trace(previous if fallback_call == 4 else current)[0, 0]
    expected = 0.5 * np.real(x_static - d_static)
    for i, j in ((0, 1), (1, 0)):
        np.testing.assert_allclose(out[i, j], expected, atol=1e-12)
        np.testing.assert_allclose(local._projection_cstatic[i, j], expected, atol=1e-12)
    np.testing.assert_allclose(local.F2T(out - local._projection_cstatic[..., None]), 0.0, atol=1e-8)
