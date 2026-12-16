from pathlib import Path
import importlib
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from QAssemble.FLocStc import EImp
from QAssemble.FLocDyn import FWeiss, Hyb
from QAssemble.CTQMC import CTQMC
from QAssemble.utility.DLR import DLR
from QAssemble.utility.Fourier import Fourier
from QAssemble.utility.Projection import Projection as PJ


class _SavedObject:
    def __init__(self, **attrs):
        self.saved = []
        self.mixing_calls = []
        self.projection_calls = []
        for key, value in attrs.items():
            setattr(self, key, value)

    def Save(self, name, *args, **kwargs):
        self.saved.append((name, args, kwargs))
        if hasattr(self, "_io"):
            settings, subgroup, field = self._io
            suffix = f".{settings['key']}" if "key" in settings else ""
            with h5py.File(settings["hdf5file"], "a") as handle:
                group = handle.require_group(f"{settings['group']}/{subgroup}")
                dataset = f"{name}.{settings['iteration']}{suffix}"
                if dataset in group:
                    del group[dataset]
                group.create_dataset(dataset, data=kwargs.get("obj", getattr(self, field)))

    def Mixing(self, **kwargs):
        self.mixing_calls.append(kwargs)
        if hasattr(self, "mixing_result"):
            return self.mixing_result
        return kwargs.get("value", getattr(self, "k", None))

    def Projection(self, matin, key):
        self.projection_calls.append((matin, key))
        if hasattr(self, "projector"):
            return PJ.BLatDyn(matin, self.projector.bprojector[str(key)])
        return np.asarray(matin)


class _FakeConvergence:
    def __init__(self, converge_after=1):
        self.converge_after = converge_after
        self.min_iter = 0
        self.start_iters = []
        self.self_checks = []
        self.cross_checks = []
        self.cross_gating = []
        self.self_hdf5_checks = []
        self.cross_hdf5_checks = []
        self.seed_prev_calls = []
        self.diagnostics = None

    def Start(self):
        pass

    def seed_prev(self, name, value, kind):
        self.seed_prev_calls.append((name, value, kind))

    def StartIter(self, iter, ready_after=None):
        self.iter = iter
        self.start_iters.append(iter)

    def CheckSelf(self, name, value, kind):
        self.self_checks.append((name, value, kind))

    def CheckCross(self, name_a, a, name_b, b, kind, gating=True):
        self.cross_checks.append((name_a, name_b, a, b, kind))
        self.cross_gating.append(gating)

    def CheckSelfHDF5(self, name, **kwargs):
        self.self_hdf5_checks.append((name, kwargs))

    def CheckCrossHDF5(self, name_a, **kwargs):
        self.cross_hdf5_checks.append((name_a, kwargs))

    def RecordDiagnostics(self, diagnostics):
        self.diagnostics = diagnostics

    def Commit(self, iter, will_continue):
        return iter >= self.converge_after, {
            "self": {
                "G": {"abs": 1.25},
                "W": {"abs": 2.5},
                "GLoc": {"abs": 0.0},
                "mu": {"abs": 0.0},
                "WLoc": {"abs": 0.0},
            },
            "cross": {
                "GLoc-GImp": {"abs": 0.0},
            },
        }


def _install_fake_edmft_stack(monkeypatch, *, missing=(), hdf5_offset=0.0):
    cf_mod = importlib.import_module("QAssemble.CorrelationFunction")
    missing = set(missing)

    class FakeProjector:
        def __init__(self, basisindex=None, impdict=None, equiv=None):
            self.basisindex = basisindex
            self.impdict = impdict
            keys = [str(key) for key in impdict]
            self.equiv = {key: np.eye(1, dtype=int) for key in keys}
            self.fprojector = {
                key: np.ones((1, 1, 1), dtype=float) for key in keys
            }
            self.bprojector = {}
            for index, key in enumerate(keys):
                projection = np.zeros((len(keys), 1, 1), dtype=float)
                projection[index, 0, 0] = 1.0
                self.bprojector[key] = projection

        def ProbBorb2FPair(self, key, index):
            return 0, 0

        def DensityBorbs(self, key):
            return [0]

    class FakeG:
        instances = []

        def __init__(self, *args, **kwargs):
            FakeG.instances.append(self)
            self.impurity_count = len(FakeImpurityAction.instances)
            self.args = args
            self.kwargs = kwargs
            self.kf = np.asarray([len(FakeG.instances)], dtype=np.complex128)
            self.mu = 0.25 * len(FakeG.instances)
            self.occ = np.asarray([1.0])
            self.occr = np.asarray([2.0])
            self.rt = np.asarray([3.0])
            self.saved = []

        def Save(self, name, *args, **kwargs):
            self.saved.append((name, args, kwargs))

    class FakeGLoc:
        instances = []

        def __init__(self, *args, **kwargs):
            FakeGLoc.instances.append(self)
            self.args = args
            self.kwargs = kwargs
            self.key = kwargs["key"]
            self.crystal = kwargs["crystal"]
            self.dlr = kwargs["dlr"]
            self.projector = kwargs["projector"]
            idx = len(FakeGLoc.instances)
            self.f = np.asarray([10.0 + idx], dtype=np.complex128)
            self.t = np.asarray([20.0 + idx], dtype=np.complex128)
            self.occ = np.ones((1, 1, 1))
            self.saved = []

        def Projection(self, matin, key):
            return np.ones((1, 1, 1), dtype=np.complex128) * np.asarray(matin).flat[0]

        def Save(self, name, *args, **kwargs):
            self.saved.append((name, args, kwargs))

    class FakePLoc:
        instances = []

        def __init__(self, *args, **kwargs):
            FakePLoc.instances.append(self)
            self.args = args
            self.kwargs = kwargs
            self.f = np.ones((1, 1, 1, 1, 2), dtype=np.complex128) * 0.2
            self.saved = []

        def Save(self, name, *args, **kwargs):
            self.saved.append((name, args, kwargs))

    class FakeWLoc:
        instances = []

        def __init__(self, *args, **kwargs):
            FakeWLoc.instances.append(self)
            self.args = args
            self.kwargs = kwargs
            self.f = np.mean(np.asarray(kwargs["wlat"], dtype=np.complex128), axis=4)
            self.ct = np.asarray([7.0])
            self.key = kwargs["key"]
            self.saved = []

        def Save(self, name, *args, **kwargs):
            self.saved.append((name, args, kwargs))

    class FakeEImp:
        instances = []

        def __init__(self, *args, **kwargs):
            FakeEImp.instances.append(self)
            self.args = args
            self.kwargs = kwargs
            self.e = np.asarray([0.0])
            self.saved = []

        def Projection(self, matin, key):
            return np.ones((1, 1, 1), dtype=np.complex128) * np.asarray(matin).flat[0]

        def Save(self, name, *args, **kwargs):
            self.saved.append((name, args, kwargs))

    class FakeHyb:
        instances = []

        def __init__(self, *args, **kwargs):
            FakeHyb.instances.append(self)
            self.args = args
            self.kwargs = kwargs
            self.f = np.asarray([0.1])
            self.saved = []

        def Save(self, name, *args, **kwargs):
            self.saved.append((name, args, kwargs))

    class FakeFWeiss:
        instances = []

        def __init__(self, *args, **kwargs):
            FakeFWeiss.instances.append(self)
            self.args = args
            self.kwargs = kwargs
            self.dlr = kwargs["dlr"]
            self.hyb = kwargs["hyb"].f
            self.mu = kwargs["mu"]

    class FakeBWeiss:
        instances = []

        def __init__(self, *args, **kwargs):
            FakeBWeiss.instances.append(self)
            self.args = args
            self.kwargs = kwargs
            self.p = kwargs.get("p")
            self.w = kwargs["w"]
            self.f = None if self.w is None else np.asarray(self.w.f)
            self.cf = None if self.w is None else np.asarray([1.0])
            self.saved = []
            self.mixing_calls = []

        def Save(self, name, *args, **kwargs):
            self.saved.append((name, args, kwargs))

        def Mixing(self, control):
            self.mixing_calls.append(control)

        def SolverStaticInteraction(self, key):
            assert key == self.kwargs["key"]
            assert len(self.mixing_calls) == (1 if self.kwargs["w"] is not None else 0)
            assert self.saved == [("bweiss", (), {})]
            u0 = 1.0 / (self.kwargs["iteration"] + int(key))
            return np.full((1, 1, 1, 1), u0), "bweiss_solver_uniform_nu0"

        def Dyson(self, value, polarization):
            return np.asarray(value) + np.asarray(polarization)

    class FakeW:
        instances = []

        def __init__(self, *args, **kwargs):
            FakeW.instances.append(self)
            self.kwargs = kwargs
            self.is_bare = kwargs.get("pol") is None
            value = 1.0 if self.is_bare else 2.0
            self.kf = np.ones((1, 1, 1, 1, 1, 2), dtype=np.complex128) * value
            self.crt = np.asarray([4.0])
            self.saved = []

        def Save(self, name, *args, **kwargs):
            self.saved.append((name, args, kwargs))

    class FakePolC:
        instances = []

        def __init__(self, *args, **kwargs):
            FakePolC.instances.append(self)
            self.embedded = []
            self.kf = np.ones((1, 1, 1, 1, 1, 2), dtype=np.complex128) * 0.4
            self.pimp = None

        def ImpEmbedding(self, value, projector, key):
            self.embedded.append((value, projector, key))
            local = np.asarray(
                value.f if hasattr(value, "f") else value,
                dtype=np.complex128,
            )
            projection = projector.bprojector[str(key)][:, 0, 0]
            if self.pimp is None:
                norb = projection.shape[0]
                self.pimp = np.zeros(
                    (norb, norb, 1, 1, 1, local.shape[-1]),
                    dtype=np.complex128,
                )
            orbital_block = projection[:, None] * projection.conj()[None, :]
            self.pimp[:, :, 0, 0, 0, :] += (
                orbital_block[..., None] * local[0, 0, 0, 0, :]
            )

        def GWContribution(self, value):
            self.gw = value

        def GWDoubleCounting(self, value, projector, key, density_only=False):
            self.dc = (value, projector, key)
            self.density_only = density_only

        def __call__(self):
            return self.kf

    class FakeHF:
        instances = []

        def __init__(self, *args, **kwargs):
            FakeHF.instances.append(self)
            self.kwargs = kwargs

        def __call__(self):
            iteration = self.kwargs["iteration"]
            shape = (1, 1, 1, 1, 1) if self.kwargs["group"] == "edmft" else (1,)
            self.result = SimpleNamespace(
                sigh=_SavedObject(k=np.full(shape, 10.0 + 100.0 * iteration),
                                  _io=(self.kwargs, "SigH", "k")),
                sigf=_SavedObject(k=np.asarray([20.0 + 100.0 * iteration]),
                                  _io=(self.kwargs, "SigF", "k")),
            )
            if iteration % 50 == 0 or iteration == 1:
                self.result.sigh.Save("sigh.k")
                self.result.sigf.Save("sigf.k")
            return self.result

    class FakeGW:
        instances = []

        def __init__(self, *args, **kwargs):
            FakeGW.instances.append(self)
            self.kwargs = kwargs

        def __call__(self):
            return SimpleNamespace(
                siggwc=_SavedObject(kf=np.asarray([30.0])),
                pol=_SavedObject(kf=np.asarray([40.0])),
            )

    class FakeHFLoc:
        instances = []

        def __init__(self, *args, **kwargs):
            FakeHFLoc.instances.append(self)
            self.kwargs = kwargs

        def __call__(self):
            self.result = SimpleNamespace(
                sigh=_SavedObject(
                    hloc=np.asarray([
                        50.0 + 100.0 * (self.kwargs["iteration"] - 1)
                        + 10.0 * (int(self.kwargs["key"]) - 1)
                    ]),
                    _io=(self.kwargs, "SigHLoc", "hloc"),
                ),
                sigf=_SavedObject(floc=np.asarray([5.0 + 100.0 * (self.kwargs["iteration"] - 1)]),
                                  _io=(self.kwargs, "SigFLoc", "floc")),
            )
            return self.result

    class FakeGWLoc:
        instances = []

        def __init__(self, *args, **kwargs):
            FakeGWLoc.instances.append(self)
            self.kwargs = kwargs

        def __call__(self):
            self.result = SimpleNamespace(
                siggwc=_SavedObject(f=np.asarray([6.0])),
                pol=_SavedObject(
                    f=np.ones((1, 1, 1, 1, 2), dtype=np.complex128) * 0.2,
                    projector=self.kwargs["gloc"].projector,
                ),
            )
            return self.result

    class FakeSigC:
        instances = []

        def __init__(self, *args, **kwargs):
            FakeSigC.instances.append(self)
            self.args = args
            self.kwargs = kwargs
            self.embedded = []
            self.kf = np.asarray([0.0])
            self.sigh = kwargs.get("sigh")
            self.sigf = kwargs.get("sigf")
            self.sigimp = np.asarray([3.0])

        def ImpEmbedding(self, **kwargs):
            self.embedded.append(kwargs)
            if kwargs.get("sighimp") is not None:
                self.sigh = np.asarray(kwargs["sighimp"])
            if kwargs.get("sigfimp") is not None:
                self.sigf = np.asarray(kwargs["sigfimp"])
            if kwargs.get("sigimp") is not None:
                self.sigimp = np.asarray(kwargs["sigimp"])

        def __call__(self):
            self.kf = np.asarray([4.0])

    class FakeImpurityAction:
        instances = []
        results = []

        def __init__(self, *args, **kwargs):
            FakeImpurityAction.instances.append(self)
            self.args = args
            self.kwargs = kwargs

        def __call__(self):
            iter_no = float(self.kwargs["iteration"])
            key_no = float(self.kwargs["key"])
            key_offset = 10.0 * (key_no - 1.0)
            if self.kwargs["group"] == "gwedmft":
                key_offset += 1000.0 * (iter_no - 1)
            result = SimpleNamespace(
                ctqmc=SimpleNamespace(),
                diagnostics={"sign": iter_no, "nimp": iter_no},
                gimp=_SavedObject(f=np.asarray([1.0]), occ=np.ones((1, 1, 1))),
                sighimp=_SavedObject(h=np.asarray([2.0 + key_offset])),
                sigfimp=_SavedObject(s=np.asarray([3.0 + key_offset])),
                sigimp=_SavedObject(f=np.asarray([4.0 + key_offset])),
                chi=_SavedObject(f=np.asarray([5.0])),
                pimp=_SavedObject(
                    f=np.ones((1, 1, 1, 1, 2), dtype=np.complex128)
                    * (0.3 + 0.1 * key_no + (1000.0 * (iter_no - 1) if self.kwargs["group"] == "gwedmft" else 0.0))
                ),
                wimp=_SavedObject(
                    f=np.ones((1, 1, 1, 1, 2), dtype=np.complex128) * 0.6
                ),
            )
            for attr in missing:
                setattr(result, attr, None)
            with h5py.File(self.kwargs["hdf5file"], "a") as handle:
                for subgroup, name, attr, field in (
                    ("SigHImp", "sighimp", "sighimp", "h"),
                    ("SigFImp", "sigfimp", "sigfimp", "s"),
                    ("SigCImp", "sigimp", "sigimp", "f"),
                    ("PImp", "pimp", "pimp", "f"),
                ):
                    obj = getattr(result, attr)
                    if obj is not None:
                        handle.require_group(
                            f"{self.kwargs['group']}/{subgroup}"
                        ).create_dataset(
                            f"{name}.{int(iter_no)}.{self.kwargs['key']}",
                            data=getattr(obj, field) + hdf5_offset,
                        )
            FakeImpurityAction.results.append(result)
            return result

    monkeypatch.setattr(cf_mod, "Projector", FakeProjector)
    monkeypatch.setattr(cf_mod, "G", FakeG)
    monkeypatch.setattr(cf_mod, "GLoc", FakeGLoc)
    monkeypatch.setattr(cf_mod, "PLoc", FakePLoc)
    monkeypatch.setattr(cf_mod, "WLoc", FakeWLoc)
    monkeypatch.setattr(cf_mod, "EImp", FakeEImp)
    monkeypatch.setattr(cf_mod, "Hyb", FakeHyb)
    monkeypatch.setattr(cf_mod, "FWeiss", FakeFWeiss)
    monkeypatch.setattr(cf_mod, "BWeiss", FakeBWeiss)
    monkeypatch.setattr(cf_mod, "W", FakeW)
    monkeypatch.setattr(cf_mod, "PolC", FakePolC)
    monkeypatch.setattr(cf_mod, "SigC", FakeSigC)
    monkeypatch.setattr(cf_mod, "HF", FakeHF)
    monkeypatch.setattr(cf_mod, "GW", FakeGW)
    monkeypatch.setattr(cf_mod, "HFLoc", FakeHFLoc)
    monkeypatch.setattr(cf_mod, "GWLoc", FakeGWLoc)
    monkeypatch.setattr(cf_mod, "ImpurityAction", FakeImpurityAction)

    return SimpleNamespace(
        cf_mod=cf_mod,
        G=FakeG,
        GLoc=FakeGLoc,
        PLoc=FakePLoc,
        WLoc=FakeWLoc,
        Hyb=FakeHyb,
        BWeiss=FakeBWeiss,
        W=FakeW,
        PolC=FakePolC,
        SigC=FakeSigC,
        HF=FakeHF,
        GW=FakeGW,
        HFLoc=FakeHFLoc,
        GWLoc=FakeGWLoc,
        ImpurityAction=FakeImpurityAction,
    )


class _FakeVLoc:
    def __init__(self):
        self.projector = None
        self.vproj = {}

    def BuildProjection(self, projector):
        self.projector = projector
        self.vproj = {
            key: np.ones((1, 1, 1, 1), dtype=np.complex128)
            for key in projector.bprojector
        }
        return self.vproj


def _edmft_correlation_object(cf_mod, tmp_path, *, nscf=1, conv=None):
    corr = object.__new__(cf_mod.CorrelationFunction)
    corr.control = {
        "run": {
            "nscf": nscf,
            "fn": str(tmp_path / "calc"),
            "mix": 0.5,
            "mixing_method": "pulay",
            "npulay": 5,
        },
        "impurity": {
            "impdict": {"1": [[(0, 0)]]},
            "equiv": {"1": np.eye(1, dtype=int)},
        },
    }
    corr.crystal = SimpleNamespace(_basis_index="basis", soc=False, ns=1)
    corr.dlr = SimpleNamespace(
        beta=1., cutoff=1., lambF=1., lambB=1.,
        fermion_symmetry=True, symmetry=True,
        dF=SimpleNamespace(eps=1e-14, rank=2),
        dB=SimpleNamespace(eps=1e-14, rank=2),
        tauF=np.array([.1, .9]), omega=np.array([-1., 1.]),
        tauB=np.array([.1, .9]), nu=np.asarray([0.0, 1.0]),
    )
    corr.c = 1.0
    corr.niham = SimpleNamespace(k=np.asarray([0.0]))
    corr.greenbare = SimpleNamespace(kf=np.asarray([0.0]))
    corr.vbare = SimpleNamespace(vloc=_FakeVLoc())
    corr.conv = conv if conv is not None else _FakeConvergence()
    return corr


def _dmft_correlation_object(cf_mod, tmp_path, *, nscf=1, conv=None):
    corr = _edmft_correlation_object(
        cf_mod,
        tmp_path,
        nscf=nscf,
        conv=conv,
    )
    return corr


def test_gwedmft_bare_fermionic_bath_has_no_constant_hybridization_tail():
    dlr = DLR(dict(beta=20.0, cutoff=100.0))
    crystal = SimpleNamespace(ns=1)
    projector = SimpleNamespace(
        fprojector={'1': np.ones((1, 1, 1))},
        equiv={'1': np.ones((1, 1), dtype=int)},
    )
    mu0 = -1.0281
    center, hopping = 0.6, 0.4
    h0 = np.asarray([center - hopping, center + hopping]).reshape(1, 1, 1, 2)
    iw = 1j * dlr.omega
    g0 = np.mean(1.0 / (iw[None, :] + mu0 - h0.ravel()[:, None]), axis=0)
    eimp = EImp(crystal, projector, '1', hamtb=h0, mu=mu0)
    hyb = Hyb(crystal, dlr, projector, '1', green=g0.reshape(1, 1, 1, -1), eimp=eimp.e)
    fweiss = FWeiss(crystal, dlr, projector, '1', eimp=eimp, hyb=hyb, mu=mu0)

    np.testing.assert_allclose(eimp.e, center - mu0, atol=1e-12)
    np.testing.assert_allclose(hyb.f.ravel(), hopping**2 / (iw - (center - mu0)), atol=1e-12)
    omega = dlr.MatsubaraFermionUniform()
    coeff = Fourier.FermionTailCoefficients(
        omega, fweiss.h.ravel(), tail_points=min(24, len(omega)), log_spaced=True,
    )
    assert abs(coeff[0]) < 1e-4
    ctqmc = object.__new__(CTQMC)
    ctqmc.key, ctqmc.dlr = '1', dlr
    ctqmc._validate_hybridization_tail(iteration=1, hyb=fweiss.h)


def test_eimp_static_moment_subtracts_impurity_hartree_and_fock_dc():
    projector = SimpleNamespace(
        fprojector={"1": np.ones((1, 1, 1), dtype=np.complex128)}
    )
    hamtb = np.asarray([4.0, 8.0], dtype=np.complex128).reshape(1, 1, 1, 2)
    sigh = np.asarray([2.0, 4.0], dtype=np.complex128).reshape(1, 1, 1, 2)
    sigf = np.asarray([-1.0, 3.0], dtype=np.complex128).reshape(1, 1, 1, 2)
    sigma_imp_h = np.asarray([11.0], dtype=np.complex128).reshape(1, 1, 1)
    sigma_dc_f = np.asarray([-3.0], dtype=np.complex128).reshape(1, 1, 1)

    eimp = EImp(
        crystal=SimpleNamespace(),
        projector=projector,
        key="1",
        hamtb=hamtb,
        mu=1.0,
        sigh=sigh,
        sigf=sigf,
        hloc=sigma_imp_h,
        floc=sigma_dc_f,
    )

    lattice_hf_moment = np.mean(hamtb - 1.0 + sigh + sigf, axis=3)
    np.testing.assert_allclose(
        eimp.e,
        lattice_hf_moment - sigma_imp_h - sigma_dc_f,
    )


@pytest.mark.parametrize("screened_u", [4.0, 2.5])
def test_eimp_single_level_static_ledger(screened_u):
    # U(0)=V is the zero-screening limit; the screened case catches bare-H DC.
    bare_v, density, mu = 4.0, 0.3, 1.25
    projector = SimpleNamespace(fprojector={"1": np.ones((1, 1, 1))})
    h0 = np.asarray([[[[2.0, 6.0]]]])
    h_lat = np.full_like(h0, 2 * bare_v * density)
    f_lat = np.full_like(h0, -bare_v * density)
    h_imp = np.asarray([[[2 * screened_u * density]]])
    f_imp = np.asarray([[[-bare_v * density]]])
    level = EImp(
        crystal=SimpleNamespace(ns=1), projector=projector, key="1",
        hamtb=h0, sigh=h_lat, sigf=f_lat, hloc=h_imp, floc=f_imp, mu=mu,
    )
    measured_correlation = np.asarray([[[[0.2, 0.1]]]])
    impurity_inverse_static = (level.e + h_imp + f_imp)[..., None] + measured_correlation
    lattice_inverse_static = np.mean(h0 + h_lat + f_lat, axis=3)[..., None] - mu + measured_correlation
    np.testing.assert_allclose(impurity_inverse_static, lattice_inverse_static, atol=1e-12)


def test_eimp_single_level_preserves_storage_and_ctqmc_conversion(tmp_path):
    projector = SimpleNamespace(fprojector={
        key: np.eye(2, dtype=complex)[:, :, None] for key in ("1", "2")
    })
    hamtb = np.stack([
        [[4.0, 0.5j], [-0.5j, 8.0]],
        [[6.0, 1.5j], [-1.5j, 10.0]],
    ], axis=-1)[:, :, None, :]
    sigh = np.broadcast_to(np.diag([2.0, 4.0])[:, :, None, None], hamtb.shape)
    sigf = np.broadcast_to(np.diag([-1.0, 3.0])[:, :, None, None], hamtb.shape)
    dc_f = np.diag([-3.0, -2.0])[:, :, None]
    mu = 1.25
    moment = np.mean(hamtb + sigh + sigf, axis=3) - mu * np.eye(2)[:, :, None]
    filename = str(tmp_path / "levels.h5")
    expected_saved = {}
    for iteration in (1, 2):
        for key in ("1", "2"):
            dc_h = np.diag([5.0 + iteration, 7.0 + int(key)])[:, :, None]
            bath_h = dc_h if iteration == 1 else np.diag([11.0, 15.0])[:, :, None]
            common = dict(
                crystal=SimpleNamespace(ns=1), projector=projector, key=key,
                hamtb=hamtb, sigh=sigh, sigf=sigf, floc=dc_f, mu=mu,
                hdf5file=filename, group="gwedmft", iteration=iteration,
            )
            eimp = EImp(hloc=bath_h, **common)
            for name, level, hartree in (
                ("eimp", eimp, bath_h),
            ):
                expected = moment - hartree - dc_f
                np.testing.assert_allclose(level.e, expected)
                level.Save(name)
                expected_saved[f"{name}.{iteration}.{key}"] = expected
                one_body, ctqmc_mu = level.ToCTQMC(key=key, Eimp=level.e)
                expected_mu = -expected[0, 0, 0].real
                assert ctqmc_mu == pytest.approx(expected_mu)
                np.testing.assert_allclose(
                    one_body,
                    np.kron(np.eye(2), expected[:, :, 0] + expected_mu * np.eye(2)),
                )
                np.testing.assert_allclose(
                    one_body - ctqmc_mu * np.eye(4),
                    np.kron(np.eye(2), expected[:, :, 0]),
                )
    with h5py.File(filename, "r") as handle:
        saved = handle["gwedmft/EImp"]
        assert set(saved) == set(expected_saved)
        for name, expected in expected_saved.items():
            np.testing.assert_allclose(saved[name][()], expected)


def test_dmft_projects_gloc_in_problem_loop_and_uses_hdf5_convergence(
    monkeypatch,
    tmp_path,
):
    stack = _install_fake_edmft_stack(monkeypatch)
    conv = _FakeConvergence(converge_after=99)
    corr = _dmft_correlation_object(
        stack.cf_mod,
        tmp_path,
        nscf=2,
        conv=conv,
    )

    corr.DMFT()

    assert [item.kwargs["key"] for item in stack.GLoc.instances] == ["1", "1"]
    assert [item.kwargs["iteration"] for item in stack.GLoc.instances] == [0, 1]
    assert stack.Hyb.instances[0].kwargs["green"] is stack.GLoc.instances[0].f
    assert stack.Hyb.instances[1].kwargs["green"] is stack.GLoc.instances[1].f

    assert conv.start_iters == [1]
    assert conv.self_hdf5_checks == [
        (
            "GLoc",
            {
                "group": "dmft",
                "subgroup": "GLoc",
                "current": "gloc.1",
                "previous": "gloc.0",
                "keys": ["1"],
            },
        ),
    ]
    assert conv.cross_hdf5_checks == [
        (
            "GLoc",
            {
                "name_b": "GImp",
                "group": "dmft",
                "subgroup_a": "GLoc",
                "subgroup_b": "GImp",
                "stem_a": "gloc.1",
                "stem_b": "gimp.1",
                "keys": ["1"],
            },
        ),
    ]
    assert [name for name, _, _ in conv.self_checks] == ["mu"]
    assert [(a, b) for a, b, *_ in conv.cross_checks] == [
        ("NLoc", "NImp"), ("RhoLoc", "RhoImp"), ("SigHRef", "SigHImp"),
    ]
    assert conv.cross_gating == [False, False, False]
    assert conv.diagnostics == {"1": {"sign": 1.0, "nimp": 1.0}}


def test_dmft_skips_convergence_on_first_loop(monkeypatch, tmp_path):
    stack = _install_fake_edmft_stack(monkeypatch)
    conv = _FakeConvergence(converge_after=99)
    corr = _dmft_correlation_object(
        stack.cf_mod,
        tmp_path,
        nscf=1,
        conv=conv,
    )

    corr.DMFT()

    assert [item.kwargs["iteration"] for item in stack.GLoc.instances] == [0]
    assert conv.start_iters == []
    assert conv.self_hdf5_checks == []


@pytest.mark.parametrize("method", ["dmft", "edmft"])
def test_dmft_edmft_embed_only_their_lattice_hartree(monkeypatch, tmp_path, method):
    stack = _install_fake_edmft_stack(monkeypatch)
    corr = _dmft_correlation_object(stack.cf_mod, tmp_path, nscf=1)

    getattr(corr, method.upper())()

    sigc = stack.SigC.instances[-1]
    embedded = sigc.embedded[0]
    if method == "dmft":
        # DMFT's bare-U lattice H is H[U, rho_loc], embedded as the static part.
        assert set(embedded) == {"sigimp", "sighimp", "sigfimp", "projector", "key"}
        np.testing.assert_allclose(embedded["sighimp"], [[[1.0]]])
        with h5py.File(tmp_path / "calc.h5", "r") as handle:
            np.testing.assert_allclose(handle["dmft/SigH/sigh_mixed.k.1"][()], 1.0)
    else:
        # EDMFT keeps the global HF Hartree; the impurity H is only a solver DC.
        assert set(embedded) == {"sigimp", "sigfimp", "projector", "key"}
        np.testing.assert_allclose(sigc.kwargs["sigh"].item(), 110.0)
        with h5py.File(tmp_path / "calc.h5", "r") as handle:
            np.testing.assert_allclose(handle["edmft/SigH/sigh_mixed.k.1"][()].item(), 110.0)
            np.testing.assert_allclose(handle["edmft/SigF/sigf_mixed.k.1"][()], [120.0])
def test_edmft_uses_initial_dynamic_bath_and_skips_first_convergence(
    monkeypatch,
    tmp_path,
):
    stack = _install_fake_edmft_stack(monkeypatch)
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path)

    corr.EDMFT()

    assert len(stack.PLoc.instances) == 0
    assert [item.kwargs["key"] for item in stack.GLoc.instances] == ["1"]
    assert [item.kwargs["iteration"] for item in stack.GLoc.instances] == [0]
    assert len(stack.WLoc.instances) == 1
    assert [item.kwargs["iteration"] for item in stack.WLoc.instances] == [0]
    assert stack.WLoc.instances[0].saved == [("wloc", (), {})]
    assert len(stack.BWeiss.instances) == 1
    assert stack.BWeiss.instances[0].p is None
    assert stack.BWeiss.instances[0].w is stack.WLoc.instances[0]
    assert stack.Hyb.instances[0].kwargs["green"] is stack.GLoc.instances[0].f
    assert stack.W.instances[0].is_bare
    assert stack.WLoc.instances[0].kwargs["wlat"] is stack.W.instances[0].kf

    result = stack.ImpurityAction.results[0]
    assert result.sighimp.mixing_calls == []
    assert result.sigfimp.mixing_calls == []
    assert result.sigimp.mixing_calls == []
    assert result.pimp.mixing_calls == []

    assert corr.conv.start_iters == []
    assert corr.conv.self_checks == []
    assert corr.conv.self_hdf5_checks == []
    assert corr.conv.cross_checks == []
    assert corr.conv.cross_hdf5_checks == []
    assert corr.conv.self_hdf5_checks == []
    assert not hasattr(corr, "gloc")
    assert not hasattr(corr, "wloc")
    assert corr.w is stack.W.instances[1]


def test_edmft_projects_gloc_in_problem_loop_and_uses_hdf5_convergence(
    monkeypatch,
    tmp_path,
):
    stack = _install_fake_edmft_stack(monkeypatch)
    conv = _FakeConvergence(converge_after=99)
    corr = _edmft_correlation_object(
        stack.cf_mod,
        tmp_path,
        nscf=2,
        conv=conv,
    )

    corr.EDMFT()

    assert [item.kwargs["key"] for item in stack.GLoc.instances] == ["1", "1"]
    assert [item.kwargs["iteration"] for item in stack.GLoc.instances] == [0, 1]
    assert stack.Hyb.instances[0].kwargs["green"] is stack.GLoc.instances[0].f
    assert stack.Hyb.instances[1].kwargs["green"] is stack.GLoc.instances[1].f

    assert [item.kwargs["iteration"] for item in stack.WLoc.instances] == [0, 1]
    assert [item.saved for item in stack.WLoc.instances] == [
        [("wloc", (), {})],
        [("wloc", (), {})],
    ]

    assert conv.start_iters == [1]
    assert conv.self_hdf5_checks == [
        (
            "GLoc",
            {
                "group": "edmft",
                "subgroup": "GLoc",
                "current": "gloc.1",
                "previous": "gloc.0",
                "keys": ["1"],
            },
        ),
        (
            "WLoc",
            {
                "group": "edmft",
                "subgroup": "WLoc",
                "current": "wloc.1",
                "previous": "wloc.0",
                "keys": ["1"],
            },
        ),
    ]
    assert conv.cross_hdf5_checks == [
        (
            "GLoc",
            {
                "name_b": "GImp",
                "group": "edmft",
                "subgroup_a": "GLoc",
                "subgroup_b": "GImp",
                "stem_a": "gloc.1",
                "stem_b": "gimp.1",
                "keys": ["1"],
            },
        ),
        (
            "WLoc",
            {
                "name_b": "WImp",
                "group": "edmft",
                "subgroup_a": "WLoc",
                "subgroup_b": "WImp",
                "stem_a": "wloc.1",
                "stem_b": "wimp.1",
                "keys": ["1"],
            },
        ),
    ]
    assert [name for name, _, _ in conv.self_checks] == ["mu"]
    assert [(a, b) for a, b, *_ in conv.cross_checks] == [
        ("NLoc", "NImp"), ("RhoLoc", "RhoImp"), ("SigHRef", "SigHImp"),
    ]
    assert conv.cross_gating == [False, False, False]
    assert conv.diagnostics == {"1": {"sign": 1.0, "nimp": 1.0}}
    assert not hasattr(corr, "gloc")
    assert not hasattr(corr, "wloc")


def test_edmft_feeds_mixed_pimp_into_next_lattice_iteration(monkeypatch, tmp_path):
    stack = _install_fake_edmft_stack(monkeypatch)
    corr = _edmft_correlation_object(
        stack.cf_mod,
        tmp_path,
        nscf=2,
        conv=_FakeConvergence(converge_after=2),
    )

    corr.EDMFT()

    assert len(stack.PLoc.instances) == 0
    assert len(stack.BWeiss.instances) == 2
    assert stack.BWeiss.instances[0].p is None
    assert stack.BWeiss.instances[1].p is stack.ImpurityAction.results[0].pimp
    assert stack.W.instances[0].is_bare
    assert not stack.W.instances[1].is_bare
    assert not stack.W.instances[2].is_bare
    assert stack.PolC.instances[0].embedded[0][0] is stack.ImpurityAction.results[0].pimp


@pytest.mark.parametrize("missing_attr", ["chi", "pimp", "wimp"])
def test_edmft_requires_bosonic_impurity_outputs(monkeypatch, tmp_path, missing_attr):
    stack = _install_fake_edmft_stack(monkeypatch, missing=(missing_attr,))
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path)

    with pytest.raises(RuntimeError, match=f"no {missing_attr}"):
        corr.EDMFT()


def test_run_dispatch_calls_edmft(monkeypatch):
    run_mod = importlib.import_module("QAssemble.Run")
    called = []

    class FakeCorrelationFunction:
        def __init__(self, control):
            self.control = control

        def EDMFT(self):
            called.append(self.control)

    monkeypatch.setattr(run_mod, "CorrelationFunction", FakeCorrelationFunction)

    runner = object.__new__(run_mod.Run)
    runner.control = {"run": {"method": "edmft"}}

    runner.RunDiagE()

    assert called == [runner.control]


def test_gwedmft_composes_gw_dc_and_impurity_without_quantity_dicts(monkeypatch, tmp_path, caplog):
    stack = _install_fake_edmft_stack(monkeypatch, hdf5_offset=100.0)
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path, nscf=1)
    with caplog.at_level("INFO", logger="QAssemble"):
        corr.GWEDMFT()
    assert "dG=1.250e+00/dW=2.500e+00" in caplog.text
    assert "gcheck=" not in caplog.text
    assert "GLoc-GImp" not in caplog.text and "WLoc-WImp" not in caplog.text

    bare, pre, updated = stack.G.instances
    bare_w, pre_w, updated_w = stack.W.instances
    pre_wloc, updated_wloc = stack.WLoc.instances
    pre_hf, hf = stack.HF.instances
    pre_gw, gw = stack.GW.instances
    assert pre_hf.kwargs["iteration"] == pre_gw.kwargs["iteration"] == 0
    assert pre_hf.kwargs["mix"] is pre_gw.kwargs["mix"] is None
    assert pre_hf.kwargs["occ"] is bare.occ
    assert pre_gw.kwargs["g"] is bare
    assert pre_gw.kwargs["w"] is bare_w
    assert bare_w.is_bare
    assert hf.kwargs["iteration"] == gw.kwargs["iteration"] == 1
    assert hf.kwargs["mix"] == gw.kwargs["mix"] == 0.5
    assert hf.kwargs["occ"] is pre.occ
    assert gw.kwargs["g"] is pre and gw.kwargs["w"] is pre_w
    assert not stack.SigC.instances[0].embedded
    assert not stack.PolC.instances[0].embedded
    assert pre.impurity_count == 0 and updated.impurity_count == 1
    assert ("gkf", (), {}) in pre.saved
    assert ("wkf", (), {}) in pre_w.saved
    assert stack.GLoc.instances[0].kwargs["green"] is pre.kf
    assert pre_wloc.kwargs["wlat"] is pre_w.kf

    hf_dc = stack.HFLoc.instances[0].result
    gw_dc = stack.GWLoc.instances[0].result
    assert stack.HFLoc.instances[0].kwargs["gloc"] is stack.GLoc.instances[0]
    assert stack.GWLoc.instances[0].kwargs["wloc"] is pre_wloc
    assert hf_dc.sigh.mixing_calls == []
    for obj, value in ((hf_dc.sigf, hf_dc.sigf.floc), (gw_dc.siggwc, gw_dc.siggwc.f),
                       (gw_dc.pol, gw_dc.pol.f)):
        assert len(obj.mixing_calls) == 1
        call = obj.mixing_calls[0]
        assert call["iter"] == 1 and call["mix"] == 0.5 and call["npulay"] == 5
        np.testing.assert_allclose(call["value"], value)

    sigc = stack.SigC.instances[1]
    np.testing.assert_allclose(sigc.kwargs["sigh"], 110.0)
    np.testing.assert_allclose(sigc.kwargs["sigf"], 120.0)
    assert len(sigc.embedded) == 2
    assert all("sighimp" not in item for item in sigc.embedded)
    np.testing.assert_allclose(sigc.embedded[0]["sigfimp"], -5.0)
    np.testing.assert_allclose(sigc.embedded[0]["sigimp"], -6.0)
    # Read the same iteration's persisted mixed outputs, not the returned objects.
    np.testing.assert_allclose(sigc.embedded[1]["sigfimp"], 103.0)
    np.testing.assert_allclose(sigc.embedded[1]["sigimp"], 104.0)
    polc = stack.PolC.instances[1]
    assert not hasattr(polc.gw, "pimp")
    np.testing.assert_allclose(polc.dc[0].f, 0.2)
    np.testing.assert_allclose(polc.embedded[0][0], 100.4)

    eimp = stack.cf_mod.EImp.instances[0]
    assert eimp.saved == [("eimp", (), {})]
    np.testing.assert_allclose(eimp.kwargs["sigh"], 10.0)
    np.testing.assert_allclose(eimp.kwargs["sigf"], 20.0)
    np.testing.assert_allclose(eimp.kwargs["hloc"], 1.0)
    assert eimp.kwargs["floc"] is hf_dc.sigf.floc
    assert eimp.kwargs["mu"] == pre.mu
    hyb = stack.Hyb.instances[0]
    assert hyb.kwargs["green"] is stack.GLoc.instances[0].f
    assert hyb.kwargs["sigh"] is eimp.kwargs["hloc"]
    assert hyb.kwargs["sigf"] is hf_dc.sigf.floc
    np.testing.assert_array_equal(hyb.kwargs["sigc"], np.zeros_like(gw_dc.siggwc.f))
    fweiss = stack.cf_mod.FWeiss.instances[0]
    assert hyb.kwargs["eimp"] is eimp.e
    solver = stack.cf_mod.EImp.instances[1]
    assert fweiss.kwargs["eimp"] is solver and fweiss.kwargs["hyb"] is hyb
    assert solver.saved == []
    assert fweiss.kwargs["mu"] == pre.mu
    assert stack.ImpurityAction.instances[0].kwargs["fweiss"] is fweiss
    assert stack.ImpurityAction.instances[0].kwargs["bweiss_prepared"] is True
    assert stack.BWeiss.instances[0].mixing_calls == [corr.control["run"]]
    assert stack.BWeiss.instances[0].w is pre_wloc
    assert stack.BWeiss.instances[0].p is gw_dc.pol.f
    assert pre_wloc.kwargs["causal"] is True
    assert stack.GLoc.instances[1].kwargs["green"] is updated.kf
    assert updated_wloc.kwargs["wlat"] is updated_w.kf
    assert updated.kwargs["mu_reference"] == pre.mu
    assert corr.green is updated and corr.w is updated_w
    assert corr.pol is polc and corr.sigc is sigc
    assert not any(name.endswith("_by_key") for name in vars(corr))


def test_gwedmft_routes_mix_p_to_lattice_pol_and_dc(monkeypatch, tmp_path):
    stack = _install_fake_edmft_stack(monkeypatch)
    corr = _edmft_correlation_object(
        stack.cf_mod, tmp_path, nscf=2, conv=_FakeConvergence(converge_after=2),
    )
    corr.control["run"].update(mix=0.5, mix_sigma=0.25, mix_p=0.375, mix_u=0.75)

    corr.GWEDMFT()

    assert len(stack.HFLoc.instances) == len(stack.GWLoc.instances) == 2
    for iteration in (1, 2):
        hf_dc = stack.HFLoc.instances[iteration - 1].result
        gw_dc = stack.GWLoc.instances[iteration - 1].result
        for obj, component, alpha in (
            (hf_dc.sigf, "sigfdc", 0.25),
            (gw_dc.siggwc, "siggwcdc", 0.25),
            (gw_dc.pol, "pdc", 0.375),
        ):
            (call,) = obj.mixing_calls
            assert (call["iter"], call["component"], call["mix"]) == (iteration, component, alpha)
        for method in (stack.HF, stack.GW):
            lattice = method.instances[iteration]
            assert (lattice.kwargs["iteration"], lattice.kwargs["mix"]) == (iteration, 0.5)
        assert stack.GW.instances[iteration].kwargs["mix_p"] == 0.375

    with h5py.File(corr.hdf5path, "r") as file:
        assert file["gwedmft"].attrs["gwedmft_lattice_pol_mix"] == "mix_p"


def test_gwedmft_consistent_seed_rebuilds_pre_run_w_from_hf_green(
    monkeypatch, tmp_path
):
    stack = _install_fake_edmft_stack(monkeypatch)
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path, nscf=1)
    corr.control["run"]["GWEDMFTConsistentSeed"] = True
    seeds = []

    class FakeP:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.kf = np.asarray([55.0])
            seeds.append(self)

        def Save(self, name):
            self.saved = name

    monkeypatch.setattr(stack.cf_mod, "P", FakeP)

    corr.GWEDMFT()

    assert len(seeds) == 1
    seed = seeds[0]
    np.testing.assert_array_equal(
        seed.kwargs["green"], stack.G.instances[2].rt
    )
    assert seed.kwargs["iteration"] == 0
    assert seed.saved == "p_seed.kf"
    np.testing.assert_array_equal(stack.PolC.instances[0].gw.kf, seed.kf)
    assert stack.W.instances[1].kwargs["pol"] is stack.PolC.instances[0].kf

@pytest.mark.parametrize("uoffzero", [False, True])
def test_gwedmft_passes_uoffzero_to_bosonic_dc_and_bweiss(monkeypatch, tmp_path, uoffzero):
    stack = _install_fake_edmft_stack(monkeypatch)
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path, nscf=1)
    corr.control["run"]["UOffZero"] = uoffzero

    corr.GWEDMFT()

    assert stack.PolC.instances[1].density_only is uoffzero
    assert stack.BWeiss.instances[0].kwargs["uoffzero"] is uoffzero


def test_gwedmft_uoffzero_masks_first_bath_polarization(monkeypatch, tmp_path):
    stack = _install_fake_edmft_stack(monkeypatch)
    original_gw_call = stack.GWLoc.__call__
    mixed_pdc = np.arange(128).reshape(4, 4, 2, 2, 2) + 1j

    def gw_call(self):
        result = original_gw_call(self)
        result.pol.mixing_result = mixed_pdc.copy()
        return result

    monkeypatch.setattr(stack.GWLoc, "__call__", gw_call)
    monkeypatch.setattr(stack.cf_mod.Projector, "DensityBorbs", lambda self, key: [0, 3])
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path, nscf=1)
    corr.control["run"]["UOffZero"] = True

    corr.GWEDMFT()

    density = np.ix_([0, 3], [0, 3])
    expected = np.zeros_like(mixed_pdc)
    expected[density] = mixed_pdc[density]
    np.testing.assert_array_equal(stack.BWeiss.instances[0].p, expected)
    np.testing.assert_array_equal(stack.GWLoc.instances[0].result.pol.f, mixed_pdc)


def test_gwedmft_uses_mixed_non_hartree_dc_in_lattice_and_bath(monkeypatch, tmp_path):
    stack = _install_fake_edmft_stack(monkeypatch)
    original_hf_call = stack.HFLoc.__call__
    original_gw_call = stack.GWLoc.__call__

    def mixed_hf_call(self):
        result = original_hf_call(self)
        result.sigh.mixing_result = np.asarray([51.0])
        result.sigf.mixing_result = np.asarray([7.0])
        return result

    def mixed_gw_call(self):
        result = original_gw_call(self)
        result.siggwc.mixing_result = np.asarray([8.0])
        result.pol.mixing_result = np.full_like(result.pol.f, 0.25)
        return result

    monkeypatch.setattr(stack.HFLoc, "__call__", mixed_hf_call)
    monkeypatch.setattr(stack.GWLoc, "__call__", mixed_gw_call)
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path, nscf=1)
    corr.GWEDMFT()
    sigc = stack.SigC.instances[1]
    assert stack.HFLoc.instances[0].result.sigh.mixing_calls == []
    assert all("sighimp" not in item for item in sigc.embedded)
    np.testing.assert_allclose(sigc.embedded[0]["sigfimp"], -7.0)
    np.testing.assert_allclose(sigc.embedded[0]["sigimp"], -8.0)
    np.testing.assert_allclose(sigc.embedded[1]["sigfimp"], 3.0)
    np.testing.assert_allclose(sigc.embedded[1]["sigimp"], 4.0)
    eimp = stack.cf_mod.EImp.instances[0]
    np.testing.assert_allclose(eimp.kwargs["hloc"], 1.0)
    np.testing.assert_allclose(eimp.kwargs["floc"], 7.0)
    hyb = stack.Hyb.instances[0]
    np.testing.assert_allclose(hyb.kwargs["sigf"], 7.0)
    np.testing.assert_allclose(hyb.kwargs["sigc"], 0.0)
    np.testing.assert_allclose(stack.PolC.instances[1].dc[0].f, 0.25)
    np.testing.assert_allclose(stack.BWeiss.instances[0].p, 0.25)
    with h5py.File(corr.hdf5path, "r") as handle:
        np.testing.assert_allclose(handle["gwedmft/SigH/sigh_mixed.k.1"][()], 110.0)
        np.testing.assert_allclose(handle["gwedmft/SigF/sigf_mixed.k.1"][()], 120.0)
        np.testing.assert_allclose(handle["gwedmft/SigFLoc/sigfdc.1.1"][()], 7.0)

def test_gwedmft_builds_bosonic_weiss_from_previous_impurity_polarization(monkeypatch, tmp_path):
    stack = _install_fake_edmft_stack(monkeypatch, hdf5_offset=100.0)
    conv = _FakeConvergence(converge_after=2)
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path, nscf=2, conv=conv)
    corr.GWEDMFT()
    assert stack.BWeiss.instances[0].p is stack.GWLoc.instances[0].result.pol.f
    assert stack.BWeiss.instances[0].w is stack.WLoc.instances[0]
    assert stack.BWeiss.instances[1].w is stack.WLoc.instances[1]
    np.testing.assert_allclose(stack.BWeiss.instances[1].p, 100.4)
    assert stack.GWLoc.instances[0].result.pol.projection_calls == []
    assert stack.GWLoc.instances[1].result.pol.projection_calls == []
    first_hyb, second_hyb = stack.Hyb.instances
    assert first_hyb.kwargs["green"] is stack.GLoc.instances[0].f
    assert second_hyb.kwargs["green"] is stack.GLoc.instances[1].f
    for component, expected in (("sigh", 102.0), ("sigf", 103.0), ("sigc", 104.0)):
        np.testing.assert_allclose(second_hyb.kwargs[component], expected)
    second_eimp = stack.cf_mod.EImp.instances[2]
    for component, expected in (("sigh", 110.0), ("sigf", 120.0), ("hloc", 102.0), ("floc", 5.0)):
        np.testing.assert_allclose(second_eimp.kwargs[component], expected)
    assert second_eimp.kwargs["mu"] == stack.G.instances[2].mu
    np.testing.assert_allclose(stack.SigC.instances[2].embedded[1]["sigfimp"], 1103.0)
    np.testing.assert_allclose(stack.SigC.instances[2].embedded[1]["sigimp"], 1104.0)
    for index, polc in enumerate(stack.PolC.instances[1:]):
        np.testing.assert_allclose(polc.dc[0].f, 0.2)
        np.testing.assert_allclose(polc.embedded[0][0], 100.4 + 1000.0 * index)
    assert conv.start_iters == [1, 2]
    assert conv.self_hdf5_checks == []
    assert [name for name, _, _ in conv.self_checks] == ["G", "W", "mu"] * 2
    assert conv.cross_hdf5_checks == []
    assert conv.cross_checks == []
    lattice_checks = [(name, value, kind) for name, value, kind in conv.self_checks
                      if name in ("G", "W")]
    assert [name for name, _, _ in lattice_checks] == ["G", "W"] * 2
    for index in range(2):
        assert lattice_checks[2 * index][1] is stack.G.instances[index + 2].kf
        assert lattice_checks[2 * index + 1][1] is stack.W.instances[index + 2].kf
    assert all(kind == "array" for _, _, kind in lattice_checks)
    assert [name for name, _, _ in conv.seed_prev_calls] == ["G", "W"]
    assert conv.seed_prev_calls[0][1] is stack.G.instances[1].kf
    assert conv.seed_prev_calls[1][1] is stack.W.instances[1].kf
    assert all(kind == "array" for _, _, kind in conv.seed_prev_calls)

def test_gwedmft_uses_current_unmixed_dc_only_for_solver_level(monkeypatch, tmp_path):
    from QAssemble.FLocStc import EImp

    stack = _install_fake_edmft_stack(monkeypatch, hdf5_offset=100.0)
    fake_eimp_init = stack.cf_mod.EImp.__init__

    def calculate_level(self, **kwargs):
        fake_eimp_init(self, **kwargs)
        self.key = kwargs["key"]
        self.ham = kwargs["hamtb"] + kwargs["sigh"] + kwargs["sigf"] - kwargs["mu"]
        self.hloc = np.asarray(kwargs["hloc"]).reshape(1, 1, 1)
        self.floc = np.asarray(kwargs["floc"]).reshape(1, 1, 1)
        self.mu = kwargs["mu"]
        EImp.Cal(self)

    monkeypatch.setattr(stack.cf_mod.EImp, "__init__", calculate_level)
    corr = _edmft_correlation_object(
        stack.cf_mod, tmp_path, nscf=2, conv=_FakeConvergence(converge_after=2)
    )
    corr.GWEDMFT()

    first_bath, first_solver, bath, solver = stack.cf_mod.EImp.instances
    np.testing.assert_array_equal(first_solver.e, first_bath.e)
    assert stack.Hyb.instances[1].kwargs["eimp"] is bath.e
    assert stack.cf_mod.FWeiss.instances[1].kwargs["eimp"] is solver
    with h5py.File(corr.hdf5path, "r") as handle:
        np.testing.assert_array_equal(bath.hloc.ravel(), handle["gwedmft/SigHImp/sighimp.1.1"][()])
        np.testing.assert_array_equal(bath.floc.ravel(), handle["gwedmft/SigFLoc/sigfdc.1.1"][()])
        np.testing.assert_array_equal(solver.hloc, handle["gwedmft/SigHLoc/sighloc.2.1"][()])
    raw_fock = stack.HFLoc.instances[1].result.sigf.mixing_calls[0]["value"]
    np.testing.assert_array_equal(solver.floc.ravel(), raw_fock)
    assert not np.allclose(bath.floc, solver.floc)
    np.testing.assert_allclose(solver.e - bath.e, bath.hloc - solver.hloc + bath.floc - solver.floc)


def test_gwedmft_runs_each_problem_without_impurity_quantity_dicts(monkeypatch, tmp_path):
    stack = _install_fake_edmft_stack(monkeypatch)
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path, nscf=2,
                                    conv=_FakeConvergence(converge_after=2))
    corr.control["impurity"] = {
        "impdict": {"1": [[(0, 0)]], "2": [[(0, 0)]]},
        "equiv": {"1": np.eye(1, dtype=int), "2": np.eye(1, dtype=int)},
    }
    corr.GWEDMFT()
    assert [item.impurity_count for item in stack.G.instances] == [0, 0, 2, 4]
    assert [item.kwargs["key"] for item in stack.GLoc.instances] == ["1", "2"] * 3
    for cls in (stack.HFLoc, stack.GWLoc, stack.ImpurityAction):
        assert [item.kwargs["key"] for item in cls.instances] == ["1", "2"] * 2
    assert not stack.SigC.instances[0].embedded
    assert not stack.PolC.instances[0].embedded
    for index, (eimp, solver) in enumerate(zip(
        stack.cf_mod.EImp.instances[::2], stack.cf_mod.EImp.instances[1::2], strict=True
    )):
        iteration, key = index // 2 + 1, str(index % 2 + 1)
        hf_dc = stack.HFLoc.instances[index].result
        gw_dc = stack.GWLoc.instances[index].result
        hyb = stack.Hyb.instances[index]
        assert stack.HFLoc.instances[index].kwargs["gloc"] is stack.GLoc.instances[index]
        assert hyb.kwargs["green"] is stack.GLoc.instances[index].f
        assert stack.BWeiss.instances[index].w is stack.WLoc.instances[index]
        assert eimp.kwargs["mu"] == stack.G.instances[iteration].mu
        np.testing.assert_allclose(eimp.kwargs["sigh"], 10.0 + 100.0 * (iteration - 1))
        np.testing.assert_allclose(eimp.kwargs["sigf"], 20.0 + 100.0 * (iteration - 1))
        dc_h_expected = 2.0 / (iteration + int(key))
        with h5py.File(corr.hdf5path, "r") as handle:
            hartree = handle["gwedmft/SigHLoc"]
            np.testing.assert_allclose(hartree[f"sighloc.{iteration}.{key}"][()], dc_h_expected)
            np.testing.assert_array_equal(hartree[f"sighloc_bare.{iteration}.{key}"][()], hf_dc.sigh.hloc)
        if iteration == 1:
            np.testing.assert_allclose(eimp.kwargs["hloc"], dc_h_expected)
            assert eimp.kwargs["floc"] is hf_dc.sigf.floc
            assert hyb.kwargs["sigh"] is eimp.kwargs["hloc"]
            assert hyb.kwargs["sigf"] is hf_dc.sigf.floc
            np.testing.assert_array_equal(hyb.kwargs["sigc"], np.zeros_like(gw_dc.siggwc.f))
            assert stack.BWeiss.instances[index].p is gw_dc.pol.f
        else:
            offset = 10.0 * (int(key) - 1)
            np.testing.assert_allclose(eimp.kwargs["hloc"], 2.0 + offset)
            np.testing.assert_allclose(eimp.kwargs["floc"], 5.0)
            for component, expected in (("sigh", 2.0), ("sigf", 3.0), ("sigc", 4.0)):
                np.testing.assert_allclose(hyb.kwargs[component], expected + offset)
            np.testing.assert_allclose(stack.BWeiss.instances[index].p, 0.3 + 0.1 * int(key))
        dc, imp = stack.SigC.instances[iteration].embedded[(index % 2) * 2:(index % 2) * 2 + 2]
        np.testing.assert_allclose(dc["sigfimp"], -hf_dc.sigf.floc)
        np.testing.assert_allclose(dc["sigimp"], -gw_dc.siggwc.f)
        offset = 10.0 * (int(key) - 1)
        np.testing.assert_allclose(imp["sigfimp"], 3.0 + 1000.0 * (iteration - 1) + offset)
        np.testing.assert_allclose(imp["sigimp"], 4.0 + 1000.0 * (iteration - 1) + offset)
        assert "sighimp" not in dc and "sighimp" not in imp
        fweiss = stack.cf_mod.FWeiss.instances[index]
        assert fweiss.kwargs["eimp"] is solver and fweiss.kwargs["hyb"] is hyb
        assert fweiss.kwargs["mu"] == eimp.kwargs["mu"]
        assert stack.ImpurityAction.instances[index].kwargs["fweiss"] is fweiss
    assert all(len(sigc.embedded) == 4 for sigc in stack.SigC.instances[1:])
    assert all(len(polc.embedded) == 2 for polc in stack.PolC.instances[1:])
    assert not any(name.endswith("_by_key") for name in vars(corr))

@pytest.mark.parametrize("missing_attr", ["pimp", "wimp", "sigimp"])
def test_gwedmft_requires_complete_impurity_pipeline(
    monkeypatch,
    tmp_path,
    missing_attr,
):
    stack = _install_fake_edmft_stack(monkeypatch, missing=(missing_attr,))
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path)

    with pytest.raises(RuntimeError, match=f"no {missing_attr}"):
        corr.GWEDMFT()


def test_gwedmft_resume_uses_previous_bath_ledger_without_prerun(monkeypatch, tmp_path):
    stack = _install_fake_edmft_stack(monkeypatch)
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path, nscf=2,
                                    conv=_FakeConvergence(converge_after=2))
    corr.control["run"]["mode"] = "Restart"
    with h5py.File(corr.hdf5path, "w") as handle:
        handle.require_group("gwedmft").attrs["static_convention"] = 4
        stack.cf_mod.IO.WriteBasisFingerprint(handle, "gwedmft", corr.dlr)
        for subgroup, name, value in (
            ("SigH", "sigh_mixed.k.1", [110.0]),
            ("SigF", "sigf_mixed.k.1", [120.0]),
            ("SigFLoc", "sigfdc.1.1", [7.0]),
            ("SigHImp", "sighimp.1.1", [102.0]),
            ("SigFImp", "sigfimp.1.1", [103.0]),
            ("SigCImp", "sigimp.1.1", [104.0]),
            ("PImp", "pimp.1.1", np.full((1, 1, 1, 1, 2), 100.4)),
        ):
            handle.require_group(f"gwedmft/{subgroup}").create_dataset(name, data=value)
    monkeypatch.setattr(stack.cf_mod.IO, "LastCompleteIteration", lambda *args: 1)
    def restore_green(obj, *args):
        obj.kf = np.full_like(obj.kf, 77.0)
        obj.mu = 2.5
        return obj

    def restore_wlat(obj, *args):
        obj.kf = np.full_like(obj.kf, 88.0)
        return obj

    monkeypatch.setattr(corr, "_restore_green", restore_green)
    monkeypatch.setattr(corr, "_restore_wlat", restore_wlat)
    monkeypatch.setattr(corr.conv, "Resume", lambda *args: None, raising=False)
    corr.GWEDMFT()
    seeds = {name: (value, kind) for name, value, kind in corr.conv.seed_prev_calls}
    assert set(seeds) == {"mu", "G", "W"}
    assert seeds["G"][0] is stack.G.instances[0].kf
    assert seeds["W"][0] is stack.W.instances[0].kf
    np.testing.assert_allclose(seeds["G"][0], 77.0)
    np.testing.assert_allclose(seeds["W"][0], 88.0)
    assert seeds["G"][1] == seeds["W"][1] == "array"
    assert corr.conv.cross_hdf5_checks == []
    assert [call.kwargs["iteration"] for call in stack.HF.instances] == [2]
    assert [call.kwargs["iteration"] for call in stack.GW.instances] == [2]
    assert len(stack.SigC.instances) == len(stack.PolC.instances) == 1
    eimp = stack.cf_mod.EImp.instances[0]
    for component, value in (("sigh", 110.0), ("sigf", 120.0), ("hloc", 102.0), ("floc", 7.0)):
        np.testing.assert_allclose(eimp.kwargs[component], value)
    assert eimp.kwargs["mu"] == stack.G.instances[0].mu
    hyb = stack.Hyb.instances[0]
    for component, value in (("sigh", 102.0), ("sigf", 103.0), ("sigc", 104.0)):
        np.testing.assert_allclose(hyb.kwargs[component], value)
    assert hyb.kwargs["green"] is stack.GLoc.instances[0].f
    assert stack.BWeiss.instances[0].w is stack.WLoc.instances[0]
    np.testing.assert_allclose(stack.BWeiss.instances[0].p, 100.4)
    # The updated Dyson equation uses iteration 2, while the bath used iteration 1.
    np.testing.assert_allclose(stack.SigC.instances[0].embedded[1]["sigfimp"], 1003.0)
    np.testing.assert_allclose(stack.SigC.instances[0].embedded[1]["sigimp"], 1004.0)
    np.testing.assert_allclose(stack.PolC.instances[0].embedded[0][0], 1000.4)


def test_gwedmft_hf_ledger_with_dc_seed_has_no_constant_hybridization_tail():
    dlr = DLR(dict(beta=20.0, cutoff=100.0))
    crystal = SimpleNamespace(ns=1)
    projector = SimpleNamespace(
        fprojector={"1": np.ones((1, 1, 1))},
        equiv={"1": np.ones((1, 1), dtype=int)},
    )
    center, hopping, mu = 0.6, 0.4, -1.0281
    h0 = np.asarray([center - hopping, center + hopping]).reshape(1, 1, 1, 2)
    sigh, sigf = np.full_like(h0, 0.8), np.full_like(h0, -0.3)
    dc_h, dc_f = np.full((1, 1, 1), 0.7), np.full((1, 1, 1), -0.2)
    iw = 1j * dlr.omega
    dc_c = (0.09 / (iw + 1.4)).reshape(1, 1, 1, -1)
    green = np.mean(1.0 / (iw[None, :] + mu - h0.ravel()[:, None]
                           - 0.8 + 0.3 - dc_c.ravel()), axis=0).reshape(1, 1, 1, -1)
    eimp = EImp(crystal, projector, "1", hamtb=h0, sigh=sigh, sigf=sigf,
                hloc=dc_h, floc=dc_f, mu=mu)
    hyb = Hyb(crystal, dlr, projector, "1", green=green, eimp=eimp.e,
              sigh=dc_h, sigf=dc_f, sigc=dc_c)
    fweiss = FWeiss(crystal, dlr, projector, "1", eimp=eimp, hyb=hyb, mu=mu)
    np.testing.assert_allclose(eimp.e, center - mu, atol=1e-12)
    ctqmc = object.__new__(CTQMC)
    ctqmc.key, ctqmc.dlr = "1", dlr
    ctqmc._validate_hybridization_tail(iteration=1, hyb=fweiss.h)
    coeff = Fourier.FermionTailCoefficients(
        dlr.MatsubaraFermionUniform(), fweiss.h.ravel(),
        tail_points=min(24, len(dlr.MatsubaraFermionUniform())),
    )
    assert abs(coeff[0]) < 1e-4


def test_run_dispatch_calls_gwedmft(monkeypatch):
    run_mod = importlib.import_module("QAssemble.Run")
    called = []

    class FakeCorrelationFunction:
        def __init__(self, control):
            self.control = control

        def GWEDMFT(self):
            called.append(self.control)

    monkeypatch.setattr(run_mod, "CorrelationFunction", FakeCorrelationFunction)
    runner = object.__new__(run_mod.Run)
    runner.control = {"run": {"method": "gw+edmft"}}

    runner.RunDiagE()

    assert called == [runner.control]


@pytest.mark.parametrize("mode", ["Auto", "Restart"])
@pytest.mark.parametrize("convention", [None, 1, 2, 3])
def test_gwedmft_rejects_previous_static_convention_without_mutation(monkeypatch, tmp_path, mode, convention):
    stack = _install_fake_edmft_stack(monkeypatch)
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path)
    corr.control["run"]["mode"] = mode
    with h5py.File(corr.hdf5path, "w") as handle:
        group = handle.create_group("gwedmft")
        group.create_dataset("old_checkpoint", data=[42.0])
        if convention is not None:
            group.attrs["static_convention"] = convention
    original = Path(corr.hdf5path).read_bytes()
    with pytest.raises(RuntimeError, match="previous static convention checkpoint.*fresh start"):
        corr.GWEDMFT()
    assert Path(corr.hdf5path).read_bytes() == original
    assert not stack.HFLoc.instances
    assert not stack.ImpurityAction.instances


@pytest.mark.parametrize("mode", ["FromScratch", "Auto", "Restart"])
def test_gwedmft_records_new_static_convention_and_accepts_resume(monkeypatch, tmp_path, mode):
    stack = _install_fake_edmft_stack(monkeypatch)
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path)
    corr.control["run"]["mode"] = mode
    corr.GWEDMFT()
    with h5py.File(corr.hdf5path, "r") as handle:
        assert handle["gwedmft"].attrs["static_convention"] == 4
    # Emulate a fully completed checkpoint; no numerical work remains to resume.
    monkeypatch.setattr(stack.cf_mod.IO, "LastCompleteIteration", lambda *args: 1)
    monkeypatch.setattr(corr, "_restore_green", lambda obj, *args: obj)
    monkeypatch.setattr(corr, "_restore_wlat", lambda obj, *args: obj)
    monkeypatch.setattr(corr.conv, "Resume", lambda *args, **kwargs: None, raising=False)
    monkeypatch.setattr(corr.conv, "seed_prev", lambda *args, **kwargs: None, raising=False)
    corr.control["run"]["mode"] = "Restart"
    corr.GWEDMFT()
    assert len(stack.ImpurityAction.instances) == 1


@pytest.mark.parametrize("resume", [0, 1])
def test_gwedmft_rewinds_static_fallback_pairs_before_wloc(monkeypatch, tmp_path, resume):
    stack = _install_fake_edmft_stack(monkeypatch)
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path)
    corr.control["run"]["mode"] = "Restart"
    shape = (1, 1, 1, 1, 2)
    with h5py.File(corr.hdf5path, "a") as handle:
        root = handle.require_group("gwedmft")
        root.attrs["static_convention"] = 4
        stack.cf_mod.IO.WriteBasisFingerprint(handle, "gwedmft", corr.dlr)
        for subgroup, stem, value, static in (("WLoc", "wloc", 2., .04), ("BWeiss", "bweiss", 4., .05)):
            group = root.require_group(subgroup)
            if resume:
                suffix = "" if stem == "wloc" else "_correlated"
                group.create_dataset(f"{stem}.1.1{suffix}", data=np.full(shape, value + (stem == "wloc")))
                group.create_dataset(f"{stem}.1.1_cstatic", data=np.full(shape[:-1], static))
            group.create_dataset(f"{stem}_brd_prev.1", data=np.full(shape, 99.))
            group.create_dataset(f"{stem}_cstatic_brd_prev.1", data=np.full(shape[:-1], 99.))
    monkeypatch.setattr(stack.cf_mod.IO, "LastCompleteIteration", lambda *args: resume)
    monkeypatch.setattr(corr, "_restore_green", lambda obj, *args: obj)
    monkeypatch.setattr(corr, "_restore_wlat", lambda obj, *args: obj)
    monkeypatch.setattr(corr.conv, "Resume", lambda *args, **kwargs: None, raising=False)
    monkeypatch.setattr(corr.conv, "seed_prev", lambda *args, **kwargs: None, raising=False)
    old_init = stack.cf_mod.WLoc.__init__
    checked = []
    def init(self, *args, **kwargs):
        if not checked:
            for subgroup, stem, value, static in (("WLoc", "wloc", 2., .04), ("BWeiss", "bweiss", 4., .05)):
                cf = stack.cf_mod.IO.ReadProjectionCache(corr.hdf5path, "gwedmft", subgroup, f"{stem}_brd_prev.1")
                cstatic = stack.cf_mod.IO.ReadProjectionCache(corr.hdf5path, "gwedmft", subgroup, f"{stem}_cstatic_brd_prev.1")
                if resume:
                    np.testing.assert_allclose(cf, value)
                    np.testing.assert_allclose(cstatic, static)
                else:
                    assert cf is None and cstatic is None
            checked.append(True)
        old_init(self, *args, **kwargs)
    monkeypatch.setattr(stack.cf_mod.WLoc, "__init__", init)
    corr.GWEDMFT()
    assert checked == [True]


def test_gwedmft_static_gw_dc_is_added_before_dc_mixing(monkeypatch, tmp_path):
    stack = _install_fake_edmft_stack(monkeypatch)
    old_wloc_init = stack.cf_mod.WLoc.__init__
    old_gloc_init = stack.GLoc.__init__
    def wloc_init(self, *args, **kwargs):
        old_wloc_init(self, *args, **kwargs)
        if kwargs['causal']:
            self.cstatic = np.asarray([0.25])
    def gloc_init(self, *args, **kwargs):
        old_gloc_init(self, *args, **kwargs)
        self.occ = np.full((1, 1, 1), 2.0)
    monkeypatch.setattr(stack.cf_mod.WLoc, '__init__', wloc_init)
    monkeypatch.setattr(stack.GLoc, '__init__', gloc_init)
    contractions=[]
    def fock(projector, key, density, static):
        contractions.append((key, density.copy(), static.copy()))
        return -density*static
    monkeypatch.setattr(stack.cf_mod, '_local_fock', fock)
    corr=_edmft_correlation_object(stack.cf_mod,tmp_path)
    corr.GWEDMFT()
    assert len(contractions)==1
    np.testing.assert_array_equal(contractions[0][1],stack.GLoc.instances[0].occ)
    dc=stack.GWLoc.instances[0].result.siggwc
    assert stack.GWLoc.instances[0].kwargs['wloc'].kwargs['causal'] is True
    np.testing.assert_allclose(dc.mixing_calls[0]['value'],5.5)
    saved=[kwargs['obj'] for name,args,kwargs in dc.saved if name=='siggwcloc_static']
    assert len(saved)==1
    np.testing.assert_allclose(saved[0],-0.5)
    assert stack.cf_mod.FWeiss.instances[0].kwargs['eimp'] is stack.cf_mod.EImp.instances[1]
    assert stack.cf_mod.BWeiss.instances[0].kwargs['static_fit'] is True


@pytest.mark.parametrize("mode", ["Auto", "Restart"])
@pytest.mark.parametrize("fingerprint", ["missing", "changed"])
def test_gwedmft_refuses_incompatible_basis_without_mutation(monkeypatch, tmp_path, mode, fingerprint):
    stack = _install_fake_edmft_stack(monkeypatch)
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path)
    corr.control["run"]["mode"] = mode
    with h5py.File(corr.hdf5path, "w") as handle:
        group = handle.create_group("gwedmft")
        group.attrs["static_convention"] = 4
        group.create_dataset("old_checkpoint", data=[42.])
        if fingerprint == "changed":
            stack.cf_mod.IO.WriteBasisFingerprint(handle, "gwedmft", corr.dlr)
            corr.dlr.fermion_symmetry = False
    original = Path(corr.hdf5path).read_bytes()
    with pytest.raises(RuntimeError, match="DLR basis fingerprint.*new Prefix"):
        corr.GWEDMFT()
    assert Path(corr.hdf5path).read_bytes() == original
    assert not stack.HFLoc.instances
    assert not stack.ImpurityAction.instances


@pytest.mark.parametrize("method", ["EDMFT", "GWEDMFT"])
def test_local_boson_projection_false_is_written_and_routed(monkeypatch, tmp_path, method):
    stack = _install_fake_edmft_stack(monkeypatch)
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path)
    corr.control["run"]["BosonCausalProjection"] = False

    getattr(corr, method)()

    with h5py.File(corr.hdf5path, "r") as handle:
        saved = handle[method.lower()].attrs["boson_causal_projection"]
        assert isinstance(saved, np.bool_) and not saved
    assert stack.BWeiss.instances
    assert all(obj.kwargs["causal_projection"] is False for obj in stack.BWeiss.instances)
    assert stack.WLoc.instances
    for obj in stack.WLoc.instances:
        if method == "GWEDMFT":
            assert obj.kwargs["causal"] is True
            assert obj.kwargs["causal_projection"] is False
        else:
            assert "causal_projection" not in obj.kwargs


@pytest.mark.parametrize("method", ["EDMFT", "GWEDMFT"])
@pytest.mark.parametrize("mode", ["Auto", "Restart"])
@pytest.mark.parametrize("saved, requested", [
    (True, False), (False, True), (None, False), (None, True),
])
def test_local_boson_projection_restart_policy(monkeypatch, tmp_path, method, mode, saved, requested):
    stack = _install_fake_edmft_stack(monkeypatch)
    corr = _edmft_correlation_object(stack.cf_mod, tmp_path)
    corr.control["run"].update(mode=mode, BosonCausalProjection=requested)
    group = method.lower()
    with h5py.File(corr.hdf5path, "w") as handle:
        stack.cf_mod.IO.WriteBasisFingerprint(handle, group, corr.dlr)
        attrs = handle[group].attrs
        if method == "GWEDMFT":
            attrs["static_convention"] = 4
        else:
            attrs["hartree_scheme"] = "lattice"
        if saved is not None:
            attrs["boson_causal_projection"] = saved

    run = getattr(corr, method)
    if requested == (True if saved is None else saved):
        run()
        assert stack.ImpurityAction.instances
    else:
        original = Path(corr.hdf5path).read_bytes()
        with pytest.raises(RuntimeError, match="BosonCausalProjection changed.*new Prefix"):
            run()
        assert Path(corr.hdf5path).read_bytes() == original
        assert not stack.ImpurityAction.instances
