import numpy as np
import json
import h5py
import warnings
from .Crystal import Crystal
from .BLocStc import VLoc
from .Projector import Projector
from .utility.DLR import DLR
from .utility.Common import Common
from .utility.Fourier import Fourier
from .utility.Dyson import Dyson
from .utility.Projection import Projection as PJ
from .utility.Causal import CausalBosonProjector, ProjectBosonComponentWithFallback
from .utility.HDF5 import IO
from .utility.Mixing import Mixing as MixingKernel
# log-spaced tail-fit point count for uniform-grid moment estimation; see the
# rationale comment in FLocDyn
from .FLocDyn import _LOG_TAIL_POINTS

import logging

logger = logging.getLogger("QAssemble")

_solvers_logged = False


def _log_available_solvers_once() -> None:
    """Log the installed qpsolvers backends the first time a projection runs.

    A run environment with no backends fails every QP and silently degrades to
    the fallback chain; surfacing the roster once makes that diagnosable.
    """
    global _solvers_logged
    if _solvers_logged:
        return
    _solvers_logged = True
    try:
        import qpsolvers
        available = list(qpsolvers.available_solvers)
    except Exception:
        available = []
    if available:
        logger.info(f"[causal] qpsolvers backends available: {available}")
    else:
        logger.warning(
            "[causal] NO qpsolvers backends are installed; every causal QP "
            "will fail and fall back (previous iteration / clipped / raw)"
        )


class BLocDyn(object):
    mixer = MixingKernel()

    def __init__(self, crystal : Crystal, dlr : DLR, projector : Projector):

        self.crystal = crystal
        self.dlr = dlr
        self.projector = projector
        self.causal_projection = True

    def ResolveProblemKey(self, key):
        if self.projector is None:
            raise ValueError("projector is required to resolve problem key")
        pkey = key
        if hasattr(self.projector, "bprojector") and key not in self.projector.bprojector:
            pkey = str(key)
        if not hasattr(self.projector, "bprojector") or pkey not in self.projector.bprojector:
            raise KeyError(f"Unknown impurity problem key '{key}'")
        if not isinstance(self.projector.equiv, dict) or pkey not in self.projector.equiv:
            raise KeyError(f"Projector equivalence matrix is missing key '{pkey}'")
        return pkey

    def BosonUniform2DLR(self, mat : np.ndarray, omega : np.ndarray = None, hermitian: bool = False) -> np.ndarray:
        mat = np.asarray(mat, dtype=np.complex128)
        nfreq = mat.shape[-1]
        if omega is None:
            omega = 2.0 * np.pi / self.dlr.beta * np.arange(nfreq, dtype=np.float64)
        else:
            omega = np.asarray(omega, dtype=np.float64)
        if omega.ndim != 1:
            raise ValueError(f"omega must be a 1D Matsubara grid, got {omega.ndim}D")
        if omega.size == 0:
            raise ValueError("omega must be a non-empty 1D Matsubara grid")
        if omega.shape[0] != nfreq:
            raise ValueError(
                f"frequency dimension {nfreq} does not match omega length {omega.shape[0]}"
            )

        mat, omega = self.dlr._ExtendUniformTail(mat, omega, 1, oddzero=True)
        if omega.ndim == 1 and omega.size > 0 and np.all(omega >= 0.0):
            istart = 1 if np.isclose(omega[0], 0.0) else 0
            if hermitian:
                neg = np.swapaxes(np.conjugate(mat[..., istart:][..., ::-1]), 0, 1)
            else:
                neg = np.conjugate(mat[..., istart:][..., ::-1])
            mat = np.concatenate((neg, mat), axis=-1)
            omega = np.concatenate((-omega[istart:][::-1], omega))
            nfreq = mat.shape[-1]

        mat_t = np.moveaxis(mat, -1, 0)
        mat_2d = np.ascontiguousarray(mat_t).reshape(nfreq, int(np.prod(mat.shape[:-1])))
        mat_dlr = self.dlr.MatsubaraUniform2DLR(mat_2d, omega=omega, sign=1)
        mat_dlr = mat_dlr.reshape(len(self.dlr.nu), *mat.shape[:-1])
        mat_dlr = np.moveaxis(mat_dlr, 0, -1)

        return np.asfortranarray(mat_dlr)

    def ReadBrdPrev(self, stem : str, expected_shape) -> np.ndarray | None:
        """Previous iteration's projected cache for the causal fallback.

        Returns ``None`` (never raises) when no cache target is configured,
        the dataset is missing, or its shape mismatches ``expected_shape``.
        """
        if getattr(self, "key", None) is None:
            return None
        return IO.ReadProjectionCache(
            getattr(self, "hdf5file", None),
            getattr(self, "group", None),
            getattr(self, "subgroup", type(self).__name__),
            f"{stem}_brd_prev.{self.key}",
            expected_shape=expected_shape,
        )

    def WriteBrdPrev(self, stem : str, value : np.ndarray) -> None:
        """Store this iteration's projected result as the next fallback."""
        if getattr(self, "key", None) is None:
            return
        IO.WriteProjectionCache(
            getattr(self, "hdf5file", None),
            getattr(self, "group", None),
            getattr(self, "subgroup", type(self).__name__),
            f"{stem}_brd_prev.{self.key}",
            value,
        )

    def _as_dyn_dict(self, key = None, dyn : dict = None) -> dict:
        if dyn is not None:
            return dyn

        if key is None and hasattr(self, "key"):
            key = self.key
        if key is None or not hasattr(self, "cf") or self.cf is None:
            return {"1": np.zeros(len(self.dlr.nu), dtype=float).tolist()}

        pkey = self.ResolveProblemKey(key)
        if hasattr(self, "key") and self.key != pkey:
            raise ValueError(f"object key '{self.key}' does not match requested key '{pkey}'")

        # Single source with the utilde served to PImp/WImp: the scalar the
        # solver receives is exactly the one f_to_solver reconstructs from.
        avg = getattr(self, "cf_to_solver_uniform", None)
        if avg is None:
            avg = getattr(self, "cf_to_solver", None)
        if avg is not None:
            return {"1": np.asarray(avg).real.tolist()}

        dyn_source = self.cf_uniform if hasattr(self, "cf_uniform") and self.cf_uniform is not None else self.cf
        dyn = np.asarray(dyn_source, dtype=np.complex128)

        return {"1": self._dynamic_average(pkey, dyn).real.tolist()}

    def _write_json_pair(self, stem : str, iter : int, key, payload : dict) -> None:
        with open(f'{stem}.{iter}.{key}.json', 'w') as outfile:
            json.dump(payload, outfile, sort_keys=True, indent=4, separators=(',', ': '))
        with open(f'{stem}.json', 'w') as outfile:
            json.dump(payload, outfile, sort_keys=True, indent=4, separators=(',', ': '))

    def Projection(self, matin : np.ndarray, key) -> np.ndarray:
        if self.projector is None:
            raise ValueError("projector is required for Projection")

        matin = np.asarray(matin, dtype=np.complex128)
        if matin.ndim != 6:
            raise ValueError(f"matin must be 6D, got {matin.ndim}D")

        pkey = self.ResolveProblemKey(key)
        return PJ.BLatDyn(matin, self.projector.bprojector[pkey])

    def Inverse(self, matin : np.ndarray)-> np.ndarray:

        norb = matin.shape[0]
        ns = matin.shape[2]
        nft = matin.shape[4]

        matout = np.zeros((norb,norb,ns,ns,nft),dtype=np.complex128,order='F')
        tempmat = np.zeros((norb*ns,norb*ns),dtype=np.complex128)
        tempmat2 = np.zeros((norb*ns,norb*ns),dtype=np.complex128)

        for ift in range(nft):
            tempmat = self.crystal.OrbSpin2Composite(matin[...,ift])
            tempmat2 = Common.MatInv(tempmat)
            matout[...,ift] = self.crystal.Composite2OrbSpin(tempmat2)
        
        return matout

    def F2T(self,bf : np.ndarray) -> np.ndarray:

        bf = np.asarray(bf, dtype=np.complex128)
        nfreq = bf.shape[-1]
        if nfreq != len(self.dlr.nu):
            raise ValueError(
                f"frequency dimension {nfreq} does not match bosonic DLR size {len(self.dlr.nu)}"
            )

        bf_t = np.moveaxis(bf, -1, 0)
        batch = int(np.prod(bf.shape[:-1]))
        bf_2d = np.ascontiguousarray(bf_t).reshape(nfreq, batch)

        btau_2d = self.dlr.BatchBF2T(bf_2d)

        ntau = btau_2d.shape[0]
        btau = btau_2d.reshape(ntau, *bf.shape[:-1])
        btau = np.moveaxis(btau, 0, -1)
        btau = np.asfortranarray(btau)

        return btau

    def T2F(self, btau : np.ndarray) -> np.ndarray:

        norb = btau.shape[0]
        ns = btau.shape[2]
        ntau = btau.shape[4]

        btau_t = np.moveaxis(btau, -1, 0)
        batch = norb * norb * ns * ns
        btau_2d = np.ascontiguousarray(btau_t).reshape(ntau, batch)

        bf_2d = self.dlr.BatchBT2F(btau_2d)

        nfreq = bf_2d.shape[0]
        bf = bf_2d.reshape(nfreq, norb, norb, ns, ns)
        bf = np.moveaxis(bf, 0, -1)  # (norb, norb, ns, ns, nrk, nfreq)
        bf = np.asfortranarray(bf)

        return bf

    def T2mT(self, ftau : np.ndarray) -> np.ndarray:

        norb = ftau.shape[0]
        ns = ftau.shape[2]
        ntau = ftau.shape[3]

        fout = np.zeros((norb, norb, ns, ntau), dtype=np.complex128, order='F')

        for js in range(ns):
            for jorb in range(norb):
                for iorb in range(norb):
                    fout[iorb, jorb, js] = self.dlr.T2mT(ftau[iorb, jorb, js])

        return fout
    
    def TauF2TauB(self, ftau : np.ndarray) -> np.ndarray:

        norb = ftau.shape[0]
        ns = ftau.shape[2]
        ntau = len(self.dlr.tauB)
        fout = np.zeros((norb, norb, ns, ntau), dtype=np.complex128, order='F')

        for js in range(ns):
            for jorb in range(norb):
                for iorb in range(norb):
                    fout[iorb, jorb, js] = self.dlr.TauF2TauB(ftau[iorb, jorb, js])

        return fout

    def GaussianLinearBroad(self,x, y, w1, temperature, cutoff):

        norb = y.shape[0]
        ns = y.shape[2]
        nft = y.shape[3]

        ynew = np.zeros((norb,norb,ns,ns,nft),dtype=np.complex128,order='F')
        w0 = (1.0 - 3.0*w1)*np.pi*temperature
        widtharray = w0+w1*x
        cnt = 0

        for x0 in x:
            if (x0>cutoff+(w0+w1*cutoff)*3.0):
                ynew[...,cnt]=y[...,cnt]
            else:
                if ((x0>3*widtharray[cnt])and((x[-1]-x0)>3*widtharray[cnt])):
                    dist = 1.0/np.sqrt(2*np.pi)/widtharray[cnt]*np.exp(-(x-x0)**2/2.0/widtharray[cnt]**2)
                    for js in range(ns):
                        for ks in range(ns):
                            for iorb in range(norb):
                                for jorb in range(norb):
                                    ynew[iorb,jorb,js,ks,cnt] = sum(dist*y[iorb,jorb,js,ks])/sum(dist)
                else:
                    ynew[...,cnt] = y[...,cnt]
            cnt += 1

        return ynew
    
    def Mixing(
        self,
        iter: int = None,
        mix: float = None,
        component: str = None,
        value: np.ndarray = None,
        method: str = "pulay",
        npulay: int = 5,
        key=None,
        seed: np.ndarray = None,
    ) -> np.ndarray:
        if iter is None:
            iter = getattr(self, "iteration", None)
        if key is None:
            key = getattr(self, "key", None)
        return IO.MixComponent(
            hdf5file=getattr(self, "hdf5file", None),
            group=getattr(self, "group", None),
            key=key,
            component=component,
            value=value,
            iter=iter,
            mix=mix,
            method=method,
            npulay=npulay,
            mixer=self.mixer,
            seed=seed,
        )

    def _resolve_equiv_matrix(self, imp=None, key=None) -> np.ndarray:
        """Resolve an equivalent-orbital matrix from legacy/new impurity inputs."""
        def _resolve_dict_key(dct, key_):
            if key_ is None:
                if len(dct) == 1:
                    return str(next(iter(dct.keys())))
                raise ValueError(
                    "key is required when multiple impurity problems are present"
                )
            k_ = str(key_)
            if k_ not in dct:
                raise KeyError(f"equiv source does not contain key '{k_}'")
            return k_

        if imp is None:
            if self.projector is None or not isinstance(self.projector.equiv, dict):
                raise ValueError(
                    "imp is None and projector.equiv is not available; "
                    "provide imp or set projector.equiv"
                )
            peq = self.projector.equiv
            k = _resolve_dict_key(peq, key)
            equiv = np.asarray(peq[k])

        elif isinstance(imp, np.ndarray):
            equiv = imp
        elif isinstance(imp, (list, tuple)):
            equiv = np.asarray(imp)
        elif isinstance(imp, dict):
            k = _resolve_dict_key(imp, key)
            if isinstance(imp[k], dict):
                if "impurity_matrix" not in imp[k]:
                    raise KeyError(
                        f"imp['{k}'] must contain an 'impurity_matrix' entry"
                    )
                equiv = np.asarray(imp[k]["impurity_matrix"])
            else:
                equiv = np.asarray(imp[k])
        else:
            raise TypeError(
                "imp must be ndarray/list/tuple (equiv matrix), direct equiv dict, or legacy impurity dict"
            )

        if equiv.ndim == 1:
            equiv = np.diag(equiv)

        if equiv.ndim != 2 or equiv.shape[0] != equiv.shape[1]:
            raise ValueError(
                f"equivalence matrix must be square 2D, got shape {equiv.shape}"
            )

        return np.asarray(equiv, dtype=int)

    def AverageByEquiv(self, equiv : np.ndarray, matin : np.ndarray, squeeze : bool = True) -> np.ndarray:
        """Average equivalent orbital classes and return array in one pass."""
        if matin.ndim == 3:
            if self.crystal.ns != 1:
                raise ValueError(
                    f"3D input is only allowed for ns=1, crystal ns={self.crystal.ns}"
                )
            matin5 = matin[:, :, np.newaxis, np.newaxis, :]
        elif matin.ndim == 5:
            matin5 = matin
        else:
            raise ValueError(f"matin must be 3D or 5D, got {matin.ndim}D")

        norb = matin5.shape[0]
        if matin5.shape[1] != norb:
            raise ValueError("matin first two dimensions must be square")
        if equiv.shape[0] != norb or equiv.shape[1] != norb:
            raise ValueError(
                f"equiv shape {equiv.shape} is incompatible with matin shape {matin5.shape}"
            )
        if matin5.shape[2] != self.crystal.ns or matin5.shape[3] != self.crystal.ns:
            raise ValueError(
                "spin dimension mismatch: "
                f"matin spin shape=({matin5.shape[2]}, {matin5.shape[3]}), "
                f"crystal ns={self.crystal.ns}"
            )

        matout = np.array(matin5, dtype=np.complex128, copy=True, order='F')
        nind = int(np.amax(equiv))
        if nind <= 0:
            raise ValueError("equiv labels must be positive integers")

        for ind in range(1, nind + 1):
            pos = Common.FindPositions(equiv, ind)
            if len(pos) == 0:
                continue
            for js in range(self.crystal.ns):
                for ks in range(self.crystal.ns):
                    avg = np.zeros(matin5.shape[4], dtype=np.complex128)
                    for ii, jj in pos:
                        avg += matin5[ii, jj, js, ks, :]
                    avg /= len(pos)
                    for ii, jj in pos:
                        matout[ii, jj, js, ks, :] = avg

        if squeeze and self.crystal.ns == 1:
            return matout[:, :, 0, 0, :]
        return matout

    def AverageImpurityByEquiv(self, imp=None, matimp : dict = None, squeeze : bool = True) -> dict:
        """Average equivalent orbital classes for all impurity problems at once."""
        if not isinstance(matimp, dict):
            raise TypeError("matimp must be dict keyed by impurity problem key")

        matout = {}
        for key, matin in matimp.items():
            equiv = self._resolve_equiv_matrix(imp=imp, key=key)
            matout[str(key)] = self.AverageByEquiv(equiv=equiv, matin=matin, squeeze=squeeze)

        return matout
    
    def Arr2Dict(self, equiv : np.ndarray, matin : np.ndarray) -> dict:
        
        ns = matin.shape[2]
        nind = np.amax(equiv)
        matdict = {}

        for ind in range(nind):
            matdict[ind+1] = []
            pos = self.crystal.FindPositions(equiv,ind+1)
            for js in range(ns):
                for ks in range(ns):
                    e = 0
                    for ii, jj in pos:
                        e += matin[ii,jj,js,ks]
                    e /=len(pos)
                    matdict[ind+1].append(e.tolist())
        
        return matdict
    
    def Dict2Arr(self,equiv : np.ndarray, matdict : np.ndarray) -> np.ndarray:

        norb = len(equiv)
        ns = self.crystal.ns
        nfreq = len(matdict["1"])                

        matout = np.zeros((norb,norb,ns,ns,nfreq),dtype=np.complex128,order='F')
        nind = np.amax(equiv)

        for js in range(ns):
            for ks in range(ns):
                for ind in range(nind):
                    pos = self.crystal.FindPositions(equiv,ind+1)
                    for ii, jj in pos:
                        matout[ii,jj,js,ks] = matdict[str(ind+1)]

        return matout

    def ReadDict(self, equiv : np.ndarray, mat_dict : dict) -> np.ndarray:
        """Read equivalent-orbital dict data as a local dynamic bosonic matrix."""
        norb = len(equiv)
        ns = self.crystal.ns
        sample = mat_dict["1"] if "1" in mat_dict else mat_dict[1]
        nfreq = len(sample)

        mat_out = np.zeros((norb,norb,ns,ns,nfreq), dtype=np.complex128, order='F')
        nind = int(np.amax(equiv))

        for js in range(ns):
            for ks in range(ns):
                for ind in range(1, nind + 1):
                    key = str(ind) if str(ind) in mat_dict else ind
                    if key not in mat_dict:
                        continue
                    val = np.asarray(mat_dict[key], dtype=np.complex128)
                    pos_row, pos_col = np.where(equiv == ind)
                    for ii, jj in zip(pos_row, pos_col):
                        mat_out[ii,jj,js,ks,:] = val

        return mat_out

    def Dyson(self, mat1 : np.ndarray, mat2 : np.ndarray):

        return Dyson.BLocDyn(mat1, mat2)
    
    def _static_to_dynamic(self, mat : np.ndarray) -> np.ndarray:
        return np.repeat(mat[..., np.newaxis], len(self.dlr.nu), axis=4)

    def _ResolveCausalGrid(self, grid : str) -> np.ndarray:
        """Bosonic Matsubara sampling grid for a causal projection.

        ``grid='dlr'``     -> ``self.dlr.nu`` (sparse DLR sampling grid).
        ``grid='uniform'`` -> ``self.dlr.MatsubaraBosonUniform()`` (uniform
        non-negative-frequency grid covering the DLR range).

        The returned array is what the input data's frequency dimension is
        validated against, so the two can never drift apart.
        """
        if grid == "dlr":
            return np.asarray(self.dlr.nu, dtype=np.float64)
        if grid == "uniform":
            return np.asarray(self.dlr.MatsubaraBosonUniform(), dtype=np.float64)
        raise ValueError(f"grid must be 'dlr' or 'uniform', got {grid!r}")

    def CausalProjection(
        self,
        matin : np.ndarray,
        *,
        grid : str = "dlr",
        coefficient_sign : int = -1,
        oddzero : bool = False,
        highzero : bool = False,
        reflection_symmetry : bool = True,
        solvers = None,
        max_iter : int = 100000,
        constraint_tol : float | str = 1.0e-8,
        fit_tol : float = 1.0e-6,
        tail_tol : float = 1.0e-1,
        fallback_matrix : np.ndarray | None = None,
        fallback_static : np.ndarray = None,
        tail_points : int = None,
        tail_log_spaced : bool = None,
    ) -> np.ndarray:
        """Project local bosonic channels onto real pole-weight causal QP via
        CausalBosonProjector.

        ``grid`` selects the Matsubara sampling grid the input data lives on:
        ``"dlr"`` (sparse DLR grid, default) or ``"uniform"`` (uniform
        non-negative-frequency grid). The DLR pole basis is unchanged either way;
        uniform output is returned on the DLR grid.
        With projection disabled, return the DLR fit directly, preserving complex off-diagonals.

        Spin-diagonal orbital diagonals ``[iorb, iorb, is_, is_, :]`` are
        projected as scalar channels.  Orbital off-diagonals use the
        FullGWEDMFT-style X combination: project
        ``X_ij = f_ii_out + f_ij_raw + f_ji_raw + f_jj_out`` for the
        ``O_i + O_j`` autocorrelation, then recover
        ``f_ij = (X_ij - f_ii - f_jj) / 2`` using those same projected diagonals.
        Structural zero cross channels bypass X projection and remain exactly zero.
        The off-diagonal imaginary part, including any imaginary static
        ``c0``, is dropped; the returned off-diagonal is real-symmetric and the
        lower triangle is filled by conjugation.  The frequency-independent
        ``c0`` is estimated from the Hermitian-symmetrized input tail, removed
        before the decaying pole projection, and re-added to the returned
        channel.  ``oddzero``/``highzero`` are forwarded to :meth:`Moment`; with
        ``highzero=True`` the constant is excluded from the tail fit and the
        ``c0`` split is skipped, so the projected output strictly decays
        (response functions such as chi). If hard moment constraints fail, the
        QP retries without moment equalities. Solver failure uses
        previous-iteration data when supplied, otherwise a clipped fit (or the
        raw channel if that fit degenerates).
        On X-only failure, previous-iteration X is combined with the current
        selected diagonals.

        ``fallback_matrix`` supplies the previous iteration's projected data on
        the DLR output grid (shape ``(norb, norb, ns, ns, len(self.dlr.nu))``);
        when a component's QP fails outright, its channel from this matrix is
        returned instead of the clipped fallback.

        Known limitations carried over from causal_boson.py: there is no
        matrix-level PSD enforcement.  The X trick only constrains the
        ``O_i + O_j`` direction; the complementary
        ``f_ii - f_ij - f_ji + f_jj`` direction is still unconstrained.  The
        dynamic part of the output is purely real, and spin off-diagonal blocks
        are copied unchanged.
        """

        nu = self._ResolveCausalGrid(grid)
        nfreq = len(nu)

        arr = np.asarray(matin, dtype=np.complex128)
        if arr.ndim != 5:
            raise ValueError(f"matin must be 5D (norb,norb,ns,ns,nfreq), got {arr.ndim}D")

        norb = arr.shape[0]
        ns = self.crystal.ns
        if arr.shape[1] != norb:
            raise ValueError("matin first two dimensions must be square")
        if arr.shape[2] != ns or arr.shape[3] != ns:
            raise ValueError(
                f"spin dimension mismatch: matin ns=({arr.shape[2]},{arr.shape[3]}), "
                f"crystal ns={ns}"
            )
        if arr.shape[4] != nfreq:
            raise ValueError(
                f"frequency dimension mismatch: matin nf={arr.shape[4]}, grid nf={nfreq}"
            )
        if not np.all(np.isfinite(np.real(arr))) or not np.all(np.isfinite(np.imag(arr))):
            raise ValueError("matin contains non-finite values")

        if fallback_matrix is not None:
            fallback_matrix = np.asarray(fallback_matrix, dtype=np.complex128)
            expected = (norb, norb, ns, ns, len(self.dlr.nu))
            if fallback_matrix.shape != expected:
                raise ValueError(
                    f"fallback_matrix shape {fallback_matrix.shape} does not "
                    f"match {expected}"
                )

        # Estimate physical moments on the input grid before interpolation,
        # then pass [high, moment...] explicitly to the projector. Tail-fit
        # sigmas remain forwarded for compatibility; failed hard constraints
        # are dropped before retrying with only the coefficient sign.
        raw = arr

        # For uniform input, interpolate the data onto the DLR basis.  The
        # projection grid is always the DLR grid; uniform output is returned on
        # the DLR grid.
        moment, high, sigma = self.Moment(
            arr, grid=grid, oddzero=oddzero, highzero=highzero,
            tail_points=tail_points, tail_log_spaced=tail_log_spaced, return_sigma=True,
        )
        dynamic = arr - high[..., None]
        if not highzero:
            # An instantaneous term has exactly zero dynamic weight. Canonicalize
            # roundoff before the ill-conditioned DLR LU can amplify it in tau.
            constant = np.max(np.abs(dynamic), axis=-1) <= (
                32 * np.finfo(float).eps * np.maximum(np.max(np.abs(arr), axis=-1), np.finfo(float).tiny)
            )
            powers = np.maximum(np.max(np.abs(nu)), 1.0)**np.arange(1, 4)
            constant &= np.max(np.abs(moment) / powers, axis=-1) <= (
                32 * np.finfo(float).eps * np.maximum(np.max(np.abs(arr), axis=-1), np.finfo(float).tiny)
            )
            dynamic = np.where(constant[..., None], 0.0, dynamic)
            moment = np.where(constant[..., None], 0.0, moment)
            sigma = np.where(constant[..., None], 0.0, sigma)
        if grid == "uniform":
            tail = np.concatenate((np.zeros_like(high)[..., None], moment), axis=-1)
            arr = self.dlr.MatsubaraUniformGrid2DLR(
                dynamic, omega=nu, sign=1, tail=tail,
                highzero=True, oddzero=oddzero,
            ) + high[..., None]

        if not self.causal_projection:
            self._projection_cstatic = np.asfortranarray(high)
            self._projection_c2 = np.asfortranarray(-moment[..., 1])
            return np.asfortranarray(arr)

        _log_available_solvers_once()
        proj_nu = np.asarray(self.dlr.nu, dtype=np.float64)
        projector = CausalBosonProjector(
            d=self.dlr.dB,
            beta=self.dlr.beta,
            fit_omega=proj_nu,
            coefficient_sign=coefficient_sign,
            reflection_symmetry=reflection_symmetry,
            solvers=solvers,
            max_iter=max_iter,
            constraint_tol=constraint_tol,
            fit_tol=fit_tol,
            tail_tol=tail_tol,
            raise_on_failure=True,
        )
        out = np.array(arr, dtype=np.complex128, copy=True, order='F')
        out_static = high.copy()
        for is_ in range(ns):
            for iorb in range(norb):
                # Moment() Hermitian-symmetrizes, so c0 is real on the
                # diagonal.  With highzero the constant is excluded from the
                # fit, so high is identically zero and the split is a no-op.
                c0 = complex(high[iorb, iorb, is_, is_])
                tail_coeffs = np.empty(4, dtype=float)
                tail_coeffs[0] = 0.0
                tail_coeffs[1:] = np.real(moment[iorb, iorb, is_, is_, :])
                # The fallback channel enters c0-subtracted (the caller's
                # cache holds full channels) and the current c0 is re-added
                # below; with highzero c0 is 0 and this is a no-op.
                projected = ProjectBosonComponentWithFallback(
                    projector,
                    arr[iorb, iorb, is_, is_, :] - c0,
                    tail_coeffs,
                    tail_sigma=sigma[iorb, iorb, is_, is_, :],
                    fallback_channel=(
                        fallback_matrix[iorb, iorb, is_, is_, :] - c0
                        if fallback_matrix is not None
                        else None
                    ),
                ) + c0
                out[iorb, iorb, is_, is_, :] = projected
                if fallback_static is not None and fallback_matrix is not None and np.allclose(
                    projected, fallback_matrix[iorb, iorb, is_, is_, :],
                    rtol=64 * np.finfo(float).eps, atol=0.0,
                ):
                    out_static[iorb, iorb, is_, is_] = fallback_static[iorb, iorb, is_, is_]

            diagonal_uniform = None
            if grid == "uniform":
                diagonal_uniform = [
                    self.dlr.MatsubaraDLR2UniformGrid(
                        out[i:i + 1, i:i + 1, is_:is_ + 1, is_:is_ + 1, :],
                        sign=1, method="interp",
                    )[0, 0, 0, 0, :]
                    for i in range(norb)
                ]
            for iorb in range(norb):
                for jorb in range(iorb + 1, norb):
                    if all(
                        np.all(raw[i, j, is_, is_, :] == 0)
                        and np.all(moment[i, j, is_, is_, :] == 0)
                        and high[i, j, is_, is_] == 0
                        for i, j in ((iorb, jorb), (jorb, iorb))
                    ):
                        # Structural zeros must not acquire diagonal QP errors
                        # through X projection and subtractive reconstruction.
                        out[iorb, jorb, is_, is_, :] = 0
                        out[jorb, iorb, is_, is_, :] = 0
                        continue
                    x_target = (
                        out[iorb, iorb, is_, is_, :]
                        + arr[iorb, jorb, is_, is_, :]
                        + arr[jorb, iorb, is_, is_, :]
                        + out[jorb, jorb, is_, is_, :]
                    )
                    x_fit = x_target if grid == "dlr" else (
                        diagonal_uniform[iorb] + raw[iorb, jorb, is_, is_, :]
                        + raw[jorb, iorb, is_, is_, :] + diagonal_uniform[jorb]
                    )
                    # Fit the new X directly, preserving Moment's cross-channel
                    # Hermitian convention and its own tail-fit uncertainty.
                    xarr = np.zeros((2, 2, 1, 1, x_fit.size), dtype=np.complex128)
                    xarr[0, 1, 0, 0, :] = xarr[1, 0, 0, 0, :] = x_fit
                    xmoment, xhigh, xsigma = self.Moment(
                        xarr, grid=grid, oddzero=oddzero, highzero=highzero,
                        return_sigma=True,
                        tail_points=tail_points, tail_log_spaced=tail_log_spaced,
                    )
                    c0x = complex(xhigh[0, 1, 0, 0])
                    tail_coeffs = np.empty(4, dtype=float)
                    tail_coeffs[0] = 0.0
                    tail_coeffs[1:] = np.real(xmoment[0, 1, 0, 0, :])
                    if fallback_matrix is not None:
                        x_fallback = (
                            fallback_matrix[iorb, iorb, is_, is_, :]
                            + fallback_matrix[iorb, jorb, is_, is_, :]
                            + fallback_matrix[jorb, iorb, is_, is_, :]
                            + fallback_matrix[jorb, jorb, is_, is_, :]
                        ) - c0x
                    else:
                        x_fallback = None
                    # If X falls back after diagonal successes, the recovered
                    # off-diagonal mixes previous-iteration X with current
                    # projected diagonals; this is intentional.
                    x_projected = ProjectBosonComponentWithFallback(
                        projector,
                        x_target - c0x,
                        tail_coeffs,
                        tail_sigma=xsigma[0, 1, 0, 0, :],
                        fallback_channel=x_fallback,
                    ) + c0x
                    projected = 0.5 * (
                        x_projected
                        - out[iorb, iorb, is_, is_, :]
                        - out[jorb, jorb, is_, is_, :]
                    )
                    projected = np.real(projected).astype(np.complex128)
                    out[iorb, jorb, is_, is_, :] = projected
                    out[jorb, iorb, is_, is_, :] = np.conj(projected)
                    x_static = c0x
                    if fallback_static is not None and x_fallback is not None and np.allclose(
                        x_projected, x_fallback + c0x,
                        rtol=64 * np.finfo(float).eps, atol=0.0,
                    ):
                        x_static = (fallback_static[iorb, iorb, is_, is_]
                                    + fallback_static[iorb, jorb, is_, is_]
                                    + fallback_static[jorb, iorb, is_, is_]
                                    + fallback_static[jorb, jorb, is_, is_])
                    selected_static = 0.5 * np.real(
                        x_static - out_static[iorb, iorb, is_, is_]
                        - out_static[jorb, jorb, is_, is_]
                    )
                    out_static[iorb, jorb, is_, is_] = selected_static
                    out_static[jorb, iorb, is_, is_] = selected_static


        self._projection_cstatic = np.asfortranarray(out_static)
        # Diagnostic c2 follows Full's c2/nu^2 convention, not M2/(i nu)^2.
        self._projection_c2 = np.asfortranarray(-moment[..., 1])
        return np.asfortranarray(out)

    def _StaticFitProjection(self, cf, stem):
        self.raw_uniform = np.asfortranarray(self.dlr.MatsubaraDLR2UniformGrid(cf, sign=1))
        projected = self.CausalProjection(
            self.raw_uniform, grid="uniform", oddzero=True, highzero=False,
            tail_points=5, tail_log_spaced=False, coefficient_sign=-1, constraint_tol="auto",
            fallback_matrix=self.ReadBrdPrev(stem, cf.shape),
            fallback_static=self.ReadBrdPrev(stem + "_cstatic", cf.shape[:-1]),
        )
        self.cstatic = self._projection_cstatic
        self.c2 = self._projection_c2
        self.projection_delta_abs = float(np.max(np.abs(projected - cf)))
        self.projection_delta_rel = float(np.linalg.norm(projected - cf) / max(np.linalg.norm(cf), np.finfo(float).eps))
        self.WriteBrdPrev(stem, projected)
        self.WriteBrdPrev(stem + "_cstatic", self.cstatic)
        return projected

    def _SaveStaticFitDiagnostics(self, group, name):
        for suffix, value in (
            ("raw_uniform", self.raw_uniform), ("cstatic", self.cstatic), ("c2", self.c2),
            ("projection_delta_abs", self.projection_delta_abs),
            ("projection_delta_rel", self.projection_delta_rel),
        ):
            IO.CreateDataset(group, name + "_" + suffix, value)

    def Moment(
        self,
        bf: np.ndarray,
        oddzero: bool = False,
        highzero: bool = False,
        tail_points: int = None,
        grid: str = "dlr",
        return_sigma: bool = False,
        tail_log_spaced: bool = None,
    ) -> tuple:
        """Physical high-frequency moments of a local bosonic function.

        ``grid`` selects the sampling grid of ``bf``.  Returns
        ``moment[..., :] = [c1, c2, c3]`` and ``high = c0`` in physical sign.
        ``highzero=True`` removes the constant column from the tail fit
        (``c0 = 0``); ``oddzero=True`` removes the odd columns (``c1 = c3 = 0``).
        With both set the fit is the single-column ``c2/(i nu)^2`` form used for
        response functions that decay to zero.

        On the uniform grid the fit points are ``_LOG_TAIL_POINTS`` log-spaced
        frequencies over the top decade (``tail_points`` applies to the DLR
        grid only).  With ``return_sigma=True`` a third array of one-sigma fit
        uncertainties, shape ``(norb, norb, ns, ns, 4)`` for ``[c0..c3]``, is
        appended.  Sigmas are computed from the (possibly restricted) design
        actually fit; inactive oddzero/highzero slots keep sigma = 0 — those
        moments are pinned by convention, not fit, and must never be converted
        into an elastic penalty ``mu = 1/sigma``.
        """
        arr = np.asarray(bf, dtype=np.complex128)
        if arr.ndim != 5:
            raise ValueError(f"bf must be 5D (norb,norb,ns,ns,nfreq), got {arr.ndim}D")
        nu = self._ResolveCausalGrid(grid)
        if arr.shape[4] != nu.size:
            raise ValueError(
                f"frequency dimension {arr.shape[4]} does not match {grid} nu size {nu.size}"
            )
        if tail_points is not None and arr.shape[4] < tail_points:
            raise ValueError(
                f"Need at least {tail_points} frequency points to build "
                "high-frequency moments."
            )

        norb = arr.shape[0]
        ns = arr.shape[2]
        moment = np.zeros((norb, norb, ns, ns, 3), dtype=np.complex128, order="F")
        high = np.zeros((norb, norb, ns, ns), dtype=np.complex128, order="F")
        sigma = np.zeros((norb, norb, ns, ns, 4), dtype=float, order="F")
        log_spaced = grid == "uniform" if tail_log_spaced is None else tail_log_spaced
        pts = (_LOG_TAIL_POINTS if log_spaced else 5) if tail_points is None else tail_points
        idx = Fourier._tail_fit_indices(nu, pts, log_spaced)
        idx = idx[nu[idx] != 0]
        z = 1j * nu[idx]
        columns = [np.ones_like(z), 1.0 / z, 1.0 / z**2, 1.0 / z**3]
        active = [
            imom
            for imom in range(4)
            if not (highzero and imom == 0) and not (oddzero and imom % 2 == 1)
        ]
        design = np.column_stack([columns[imom] for imom in active])
        restricted = len(active) < 4
        for is_ in range(ns):
            for js in range(ns):
                for jorb in range(norb):
                    for iorb in range(norb):
                        if iorb == jorb and is_ == js and not restricted:
                            tail, sig = Fourier.BosonTailCoefficients(
                                nu,
                                arr[iorb, jorb, is_, js, :],
                                pts,
                                log_spaced=log_spaced,
                                return_sigma=True,
                            )
                            tail = tail.astype(np.complex128)
                        else:
                            b = arr[iorb, jorb, is_, js, idx]
                            fit, *_ = np.linalg.lstsq(design, b, rcond=None)
                            tail = np.zeros(4, dtype=np.complex128)
                            tail[active] = fit
                            residual = design @ fit - b
                            dof = max(2 * idx.size - 2 * len(active), 1)
                            cov = (
                                float(np.sum(np.abs(residual) ** 2)) / dof
                            ) * np.linalg.pinv((design.conj().T @ design).real)
                            sig = np.zeros(4, dtype=float)
                            sig[active] = np.sqrt(
                                np.clip(np.diag(cov), 0.0, None)
                            )
                        high[iorb, jorb, is_, js] = tail[0]
                        moment[iorb, jorb, is_, js, :] = tail[1:]
                        sigma[iorb, jorb, is_, js, :] = sig
        high_orig = high.copy()
        high[...] = 0.5 * (
            high_orig + np.swapaxes(np.swapaxes(high_orig, 0, 1), 2, 3).conj()
        )
        for imom in range(3):
            mom_orig = moment[..., imom].copy()
            moment[..., imom] = 0.5 * (
                mom_orig + np.swapaxes(np.swapaxes(mom_orig, 0, 1), 2, 3).conj()
            )

        if return_sigma:
            # Hermitian symmetrization applies to moment/high only — each
            # sigma stays with its own fit.
            return moment, high, sigma
        return moment, high

class Chi(BLocDyn):

    def __init__(
        self,
        crystal : Crystal,
        dlr : DLR,
        projector : Projector,
        key,
        partition : dict = None,
        hdf5file : str = None,
        group : str = None,
        iteration: int = None,
        equiv_average: bool = False,
        causal_projection: bool = True,
    ):

        super().__init__(crystal, dlr, projector)
        self.causal_projection = bool(causal_projection)

        self.key = self.ResolveProblemKey(key)
        self.partition = partition
        self.occupation = None
        self.equiv_average = equiv_average
        self.occupation_susceptibility_bulla = None
        self.occupation_susceptibility_bulla_raw = None
        self.occupation_susceptibility_xij = None
        self.occupation_susceptibility_xij_uniform = None
        self.f_uniform = None
        self.f = None
        self.t = None
        self.hdf5file = hdf5file
        self.group = group
        self.subgroup = self.__class__.__name__
        self.iteration = iteration
        self.Cal()

    def _json_complex_array(self, val) -> np.ndarray:

        if isinstance(val, dict):
            if "function" in val:
                return self._json_complex_array(val["function"])
            if "real" in val:
                real = np.asarray(val["real"], dtype=float)
                imag = np.asarray(val.get("imag", np.zeros_like(real)), dtype=float)
                return real + 1j * imag
            if "moments" in val:
                return self._json_complex_array(val["moments"])

        arr = np.asarray(val)
        if arr.dtype == object:
            return arr.astype(np.complex128)
        return np.asarray(arr, dtype=np.complex128)

    def _json_scalar(self, val) -> complex:

        arr = self._json_complex_array(val)
        if arr.ndim == 0:
            return complex(arr)
        if arr.size == 0:
            raise ValueError("cannot read scalar from empty JSON array")
        return complex(arr.flat[0])

    def _read_occupation(self, partition : dict):

        if "occupation" not in partition:
            return None

        occupation = {}
        for occ_key, val in partition["occupation"].items():
            occupation[occ_key] = self._json_scalar(val)

        equiv = np.asarray(self.projector.equiv[self.key], dtype=int)
        norb = len(equiv)
        ns = self.crystal.ns
        matout = np.zeros((norb, norb, ns), dtype=np.complex128, order='F')
        nind = int(np.amax(equiv))

        for js in range(ns):
            for ind in range(1, nind + 1):
                dict_key = str(ind) if str(ind) in occupation else ind
                if dict_key not in occupation:
                    continue
                pos = Common.FindPositions(equiv, ind)
                for ii, jj in pos:
                    matout[ii, jj, js] = occupation[dict_key]

        return matout

    def QuadSusceptibility2Boson(self, chi : np.ndarray) -> np.ndarray:
        chi = np.asarray(chi, dtype=np.complex128)
        if chi.ndim != 7:
            raise ValueError(f"chi must be 7D, got {chi.ndim}D")

        nspin = chi.shape[4]
        nfreq = chi.shape[6]
        ns = self.crystal.ns
        norbb = self.projector.bprojector[self.key].shape[1]

        chi_temp = np.zeros((norbb, norbb, nspin, nspin, nfreq), dtype=np.complex128, order='F')
        for ib in range(norbb):
            iorb, lorb = self.projector.ProbBorb2FPair(self.key, ib)
            for jb in range(norbb):
                jorb, korb = self.projector.ProbBorb2FPair(self.key, jb)
                chi_temp[ib, jb, :, :, :] = chi[iorb, jorb, korb, lorb, :, :, :]

        chi_boson = np.zeros((norbb, norbb, ns, ns, nfreq), dtype=np.complex128, order='F')
        if ns == 1 and nspin == 2:
            # The ns=1 slot holds the full spin-summed charge susceptibility
            # chi_NN = sum_{ss'} chi^{ss'} (gw_edmft_v208 edmft.py
            # write_comctqmc_susceptibility, FullGWEDMFT cimpurity.py
            # write_xijk): the bare V couples to the total density with no
            # spin factor of its own, so a per-spin normalization here would
            # halve the screening in W.
            chi_boson[:, :, 0, 0, :] = (
                chi_temp[:, :, 0, 0, :]
                + chi_temp[:, :, 0, 1, :]
                + chi_temp[:, :, 1, 0, :]
                + chi_temp[:, :, 1, 1, :]
            )
        else:
            ncopy = min(ns, nspin)
            for js in range(ncopy):
                for ks in range(ncopy):
                    chi_boson[:, :, js, ks, :] = chi_temp[:, :, js, ks, :]

        return chi_boson

    def _average_density_by_equiv(self, susceptibility: np.ndarray) -> np.ndarray:
        equiv = np.asarray(self.projector.equiv[self.key], dtype=int)
        classes = np.diag(equiv)
        if len(np.unique(classes)) == len(classes):
            return susceptibility

        density = []
        for b in range(susceptibility.shape[0]):
            m1, m2 = self.projector.ProbBorb2FPair(self.key, b)
            if m1 == m2:
                density.append((b, m1))

        groups = {}
        for bi, i in density:
            for bj, j in density:
                if i == j:
                    label = ("diagonal", classes[i])
                else:
                    label = ("offdiagonal", *sorted((classes[i], classes[j])))
                groups.setdefault(label, []).append((bi, bj))

        averaged = susceptibility.copy(order='F')
        for pairs in groups.values():
            if len(pairs) > 1:
                bi, bj = np.asarray(pairs).T
                averaged[bi, bj] = np.mean(susceptibility[bi, bj], axis=0)
        return averaged

    def _fermion_orbital_count_from_boson(self) -> int:
        pairs = self.projector.blocal2pair[self.key][0].values()
        if len(pairs) == 0:
            raise ValueError(f"bosonic projector for key '{self.key}' has no local pairs")
        return max(max(pair) for pair in pairs) + 1

    def _read_occupation_susceptibility_bulla(self, partition : dict):

        dict_name = "occupation-susceptibility-bulla"
        if dict_name not in partition:
            return None

        xij_json = partition[dict_name]
        nfreq_uniform = int(self.dlr.MatsubaraBosonUniform().size)
        pairs = []
        ndim = 0
        nfreq = None
        for xij_key, val in xij_json.items():
            try:
                ii, jj = [int(ind) for ind in str(xij_key).split("_")]
            except ValueError as exc:
                raise ValueError(
                    f"invalid occupation susceptibility key '{xij_key}', expected '<i>_<j>'"
                ) from exc

            arr = self._json_complex_array(val)
            if arr.ndim != 1:
                arr = arr.reshape(-1)
            if arr.shape[0] < nfreq_uniform:
                raise ValueError(
                    f"solver susceptibility '{xij_key}' has {arr.shape[0]} frequencies, "
                    f"needs at least {nfreq_uniform}; increase 'susceptibility tail'"
                )
            arr = arr[:nfreq_uniform]
            if nfreq is None:
                nfreq = arr.shape[0]
            elif arr.shape[0] != nfreq:
                raise ValueError(
                    "occupation susceptibility frequency length mismatch: "
                    f"key '{xij_key}' has {arr.shape[0]}, expected {nfreq}"
                )

            pairs.append((ii, jj, arr))
            ndim = max(ndim, ii + 1, jj + 1)

        if nfreq is None:
            return np.zeros((0, 0, 0), dtype=np.complex128)

        xij = np.zeros((nfreq, ndim, ndim), dtype=np.complex128)
        for ii, jj, arr in pairs:
            xij[:, ii, jj] = arr

        self.occupation_susceptibility_xij_uniform = np.asfortranarray(xij)

        norbc = self._fermion_orbital_count_from_boson()
        nspin = ndim // norbc
        if nspin * norbc != ndim:
            raise ValueError(
                f"occupation susceptibility dimension {ndim} is incompatible with bosonic pair map norbc={norbc}"
            )

        susc = np.zeros((norbc, norbc, norbc, norbc, nspin, nspin, nfreq), dtype=np.complex128, order='F')
        for ind1 in range(ndim):
            nn1 = [0] * 2
            _, [iorb, ispin] = Common.Indexing(ndim, 2, [norbc, nspin], 0, ind1, nn1)
            for ind2 in range(ndim):
                nn2 = [0] * 2
                _, [jorb, jspin] = Common.Indexing(ndim, 2, [norbc, nspin], 0, ind2, nn2)
                susc[iorb, jorb, jorb, iorb, ispin, jspin, :] = xij[:, ind1, ind2]

        return susc

    def Cal(self):

        if self.partition is None:
            return None

        self.occupation = self._read_occupation(self.partition)
        susc_uniform = self._read_occupation_susceptibility_bulla(self.partition)
        if susc_uniform is None:
            return None

        susc_uniform = self.QuadSusceptibility2Boson(susc_uniform)
        self.occupation_susceptibility_bulla_raw = np.asfortranarray(susc_uniform)
        if self.equiv_average:
            susc_uniform = self._average_density_by_equiv(susc_uniform)
        raw_uniform = np.asfortranarray(susc_uniform)
        self.occupation_susceptibility_bulla = raw_uniform
        # chi decays to zero and has non-negative diagonal spectral weight, so
        # the causal projection runs with positive pole weights and no
        # constant/odd tail terms.
        fallback = self.ReadBrdPrev(
            "chi", raw_uniform.shape[:4] + (len(self.dlr.nu),)
        )
        self.f = self.CausalProjection(
            raw_uniform,
            grid="uniform",
            coefficient_sign=1,
            oddzero=True,
            highzero=True,
            tail_points=5,
            tail_log_spaced=False,
            fallback_matrix=fallback,
        )
        self.WriteBrdPrev("chi", self.f)
        self.f_uniform = np.asfortranarray(
            self.dlr.MatsubaraDLR2UniformGrid(self.f, sign=1)
        )
        self.t = self.F2T(self.f)

        return None

    def Save(self, fn: str, obj : np.ndarray = None, scf: bool = True):
        if fn is None:
            raise ValueError("Chi.Save requires fn")
        fn_write = fn
        if scf:
            if self.iteration is None:
                raise ValueError("Chi.Save requires iteration when scf=True")
            fn_write = f"{fn}.{self.iteration}.{self.key}"

        with h5py.File(self.hdf5file,'a') as file:
            chi = IO.Group(file, self.group, self.subgroup)
            if obj is not None:
                IO.CreateDataset(chi, fn_write, obj, dtype=complex)
            else:
                IO.CreateDataset(chi, fn_write, self.f, dtype=complex)
                IO.CreateDataset(chi, fn_write + '_uniform', self.f_uniform, dtype=complex)
                if self.equiv_average:
                    IO.CreateDataset(chi, fn_write + '_raw_uniform',
                                     self.occupation_susceptibility_bulla_raw, dtype=complex)

        return None


class PImp(BLocDyn):
    component = "pimp"

    def __init__(self, crystal : Crystal, dlr : DLR, projector : Projector, key,
                 chi : Chi = None, utilde = None, control=None, hdf5file : str = None,
                 group : str = None, iteration: int = None, causal_projection: bool = True):

        super().__init__(crystal, dlr, projector)
        self.causal_projection = bool(causal_projection)

        self.key = self.ResolveProblemKey(key)
        self.chi = chi
        self.utilde = utilde
        self.control = control if control is not None else {}
        self.chi_boson = None
        self.chi_boson_uniform = None
        self.utilde_uniform = None
        self.f_uniform = None
        self.f = None
        self.t = None
        self.hdf5file = hdf5file
        self.group = group
        self.subgroup = self.__class__.__name__
        self.iteration = iteration
        self.Cal()

    def _quad_to_local_boson(self, chi : np.ndarray) -> np.ndarray:

        chi = np.asarray(chi, dtype=np.complex128)
        if chi.ndim != 5:
            raise ValueError(f"PImp expects 5D bosonic susceptibility, got {chi.ndim}D")
        return np.asfortranarray(chi)

    def _boson_uniform_size(self) -> int:
        return int(self._ResolveCausalGrid("uniform").size)

    def _boson_dlr_to_uniform(self, value : np.ndarray, name : str) -> np.ndarray:
        if not hasattr(self.dlr, "MatsubaraDLR2UniformGrid"):
            raise ValueError(f"{name} is on the DLR grid but DLR->uniform conversion is unavailable")
        return np.asfortranarray(self.dlr.MatsubaraDLR2UniformGrid(value, sign=1))

    def _to_uniform_boson(self, value, name : str) -> np.ndarray:
        if value is None:
            return None

        if hasattr(value, "f_uniform") and value.f_uniform is not None:
            value = value.f_uniform
        elif hasattr(value, "f"):
            value = value.f
        if value is None:
            return None

        arr = self._quad_to_local_boson(value)
        nfreq_uniform = self._boson_uniform_size()
        if arr.shape[-1] == nfreq_uniform:
            return arr
        if arr.shape[-1] == len(self.dlr.nu):
            return self._boson_dlr_to_uniform(arr, name)
        raise ValueError(
            f"{name} frequency dimension {arr.shape[-1]} does not match "
            f"uniform grid size {nfreq_uniform} or DLR size {len(self.dlr.nu)}"
        )

    def _dynamic_interaction(self, nfreq : int):

        if self.utilde is None:
            return None

        u_source = self.utilde
        if hasattr(u_source, "f_uniform") and u_source.f_uniform is not None:
            u_source = u_source.f_uniform
        elif hasattr(u_source, "f"):
            u_source = u_source.f
        if u_source is None:
            return None

        u = np.asarray(u_source, dtype=np.complex128)
        bproj = self.projector.bprojector[self.key]
        norbb = bproj.shape[1]

        if u.ndim == 5:
            if u.shape[-1] == len(self.dlr.nu) and u.shape[-1] != nfreq:
                u = self._boson_dlr_to_uniform(u, "utilde")
            if u.shape[-1] != nfreq:
                raise ValueError(
                    f"utilde frequency dimension {u.shape[-1]} does not match "
                    f"uniform grid size {nfreq}"
                )
        elif u.ndim == 4:
            if u.shape[0] != norbb:
                u = PJ.BLocStc(u, bproj)
            u = np.repeat(u[..., np.newaxis], nfreq, axis=4)
        else:
            raise ValueError(f"utilde must be 4D or 5D, got {u.ndim}D")

        if u.shape[0] != norbb:
            uproj = np.zeros((norbb, norbb, u.shape[2], u.shape[3], u.shape[4]), dtype=np.complex128, order='F')
            for ifreq in range(u.shape[4]):
                uproj[..., ifreq] = PJ.BLocStc(u[..., ifreq], bproj)
            u = uproj

        return np.asfortranarray(u)

    def Cal(self):

        chi_uniform = self._to_uniform_boson(self.chi, "chi")
        if chi_uniform is None:
            return None

        self.chi_boson_uniform = chi_uniform
        self.chi_boson = self.chi_boson_uniform
        utilde = self._dynamic_interaction(self.chi_boson_uniform.shape[4])
        self.utilde_uniform = utilde
        if utilde is None:
            self.f_uniform = self.chi_boson_uniform
        else:
            # P = -(1 - chi*U)^-1 chi, per FullGWEDMFT qft_comlocal.F:406-413
            # (and gw_edmft_v208 edmft.py:2676).  Dyson returns the
            # right-multiplied form chi (1 - U*chi)^-1, which equals
            # (1 - chi*U)^-1 chi by the push-through identity, so the operand
            # order here is correct for non-commuting multi-orbital blocks.
            # P is negative for a positive susceptibility, which is what the
            # coefficient_sign=-1 projection below and the negative-P
            # convention in WImp/BWeiss/PolC/W all expect.
            self.f_uniform = -self.Dyson(self.chi_boson_uniform, utilde)

        # Pimp is a response-like quantity that decays to zero at high
        # frequency; the zero-static convention (pimpbrd's static_mode="zero")
        # replaces the historical c0 tail-fit split.
        self.f = self.CausalProjection(
            self.f_uniform, grid="uniform", coefficient_sign=-1,
            oddzero=True, highzero=True, constraint_tol="auto",
            tail_points=5, tail_log_spaced=False,
            fallback_matrix=self.ReadBrdPrev(
                "pimp", self.f_uniform.shape[:4] + (len(self.dlr.nu),)
            ),
        )
        self.WriteBrdPrev("pimp", self.f)
        self.t = self.F2T(self.f)

        return None

    def Mixing(self, seed: np.ndarray = None) -> None:
        control = self.control
        self.f = super().Mixing(
            iter=self.iteration,
            mix=float(control["mix_p"] if "mix_p" in control else control["mix"]),
            component=self.component,
            value=self.f,
            method=self.control["mixing_method"],
            npulay=int(self.control["npulay"]),
            key=self.key,
            seed=seed,
        )
        # Cal already projected the input: FullGWEDMFT runs pimpbrd before
        # comembedmixwrite/compulay and does not re-project the mixed result.
        # Re-projecting and overwriting "last" fed projection loss back into
        # the next fold and biased the fixed point.
        self.f_uniform = np.asfortranarray(
            self.dlr.MatsubaraDLR2UniformGrid(self.f, sign=1)
        )
        self.t = self.F2T(self.f)

    def Save(self, fn: str, obj : np.ndarray = None, scf: bool = True):
        if fn is None:
            raise ValueError("PImp.Save requires fn")
        fn_write = fn
        if scf:
            if self.iteration is None:
                raise ValueError("PImp.Save requires iteration when scf=True")
            fn_write = f"{fn}.{self.iteration}.{self.key}"

        with h5py.File(self.hdf5file,'a') as file:
            pimp = IO.Group(file, self.group, self.subgroup)
            if obj is not None:
                IO.CreateDataset(pimp, fn_write, obj, dtype=complex)
            else:
                IO.CreateDataset(pimp, fn_write, self.f, dtype=complex)

        return None

class BWeiss(BLocDyn):
    """Bosonic impurity Weiss interaction.

    ``p`` is exclusively the irreducible impurity polarization.  Local GW
    polarization used for lattice double counting must not be passed here.
    For a dynamic bath, ``Cal`` evaluates ``U = (W_loc^-1 + p)^-1``.
    """
    component = "bweiss"
    _DENOMINATOR_SMIN_FLOOR = 1.0e-2
    _DENOMINATOR_COND_CEILING = 1.0e2

    def __init__(self, crystal : Crystal, dlr : DLR, projector : Projector, key,
                 vloc : VLoc, w = None, p = None,
                 hdf5file : str = None, group : str = None, iteration: int = None, static_fit: bool = False,
                 uoffzero: bool = False, causal_projection: bool = True):

        super().__init__(crystal, dlr, projector)
        self.causal_projection = bool(causal_projection)

        self.key = self.ResolveProblemKey(key)
        self.static_fit = static_fit
        self.uoffzero = uoffzero
        self.cstatic = None
        self.vloc = vloc
        if hasattr(self.vloc, "projector") and self.vloc.projector is None:
            self.vloc.projector = projector
        self.w = w
        self.p = p
        self.f = None
        self.t = None
        self.cf = None
        self.cf_raw = None
        self.ct = None
        self.f_uniform = None
        self.cf_uniform = None
        self.cf_to_solver = None
        self.cf_to_solver_uniform = None
        self.f_to_solver = None
        self.f_to_solver_uniform = None
        self.denominator_smin = np.nan
        self.denominator_smax = np.nan
        self.denominator_cond = np.nan
        self.denominator_bad_frequency = -1
        self.denominator_bad = False
        self.denominator_fallback = False
        self.projection_delta_abs = np.nan
        self.projection_delta_rel = np.nan
        self.hdf5file = hdf5file
        self.group = group
        self.subgroup = self.__class__.__name__
        self.iteration = iteration

        if self.key not in self.vloc.vproj:
            self.vloc.BuildProjection(self.projector)
        self.is_bare = self.p is None
        if self.w is not None:
            self.Cal()

    @classmethod
    def _denominator_metrics(cls, w: np.ndarray, p: np.ndarray):
        """Diagnose FullGWEDMFT's ``I + W_loc P`` frequency blocks."""
        norb = w.shape[0]
        ns = w.shape[2]
        dim = norb * ns
        w_batch = np.moveaxis(
            w, (0, 1, 2, 3), (-4, -2, -3, -1)
        ).reshape(-1, dim, dim)
        p_batch = np.moveaxis(
            p, (0, 1, 2, 3), (-4, -2, -3, -1)
        ).reshape(-1, dim, dim)
        denominator = w_batch @ p_batch
        denominator[:, np.arange(dim), np.arange(dim)] += 1.0

        try:
            singular_values = np.linalg.svd(denominator, compute_uv=False)
        except np.linalg.LinAlgError:
            return 0.0, np.nan, np.inf, -1, True

        if not np.all(np.isfinite(singular_values)):
            return 0.0, np.nan, np.inf, -1, True

        smin_by_frequency = singular_values[:, -1]
        smax_by_frequency = singular_values[:, 0]
        cond_by_frequency = np.divide(
            smax_by_frequency,
            smin_by_frequency,
            out=np.full_like(smax_by_frequency, np.inf),
            where=smin_by_frequency > 0.0,
        )
        bad_by_frequency = (
            (smin_by_frequency < cls._DENOMINATOR_SMIN_FLOOR)
            | (cond_by_frequency > cls._DENOMINATOR_COND_CEILING)
        )
        if np.any(bad_by_frequency):
            bad_frequency = int(np.flatnonzero(bad_by_frequency)[0])
        else:
            bad_frequency = int(np.argmax(cond_by_frequency))

        return (
            float(np.min(smin_by_frequency)),
            float(np.max(smax_by_frequency)),
            float(np.max(cond_by_frequency)),
            bad_frequency,
            bool(np.any(bad_by_frequency)),
        )

    def _density_boson_indices(self, pkey) -> list:
        return self.projector.DensityBorbs(pkey)

    def _dynamic_average(self, key, mat : np.ndarray) -> np.ndarray:
        ns = mat.shape[2]
        nfreq = mat.shape[4]
        pkey = self.ResolveProblemKey(key)
        density_b = self._density_boson_indices(pkey)

        out = np.zeros(nfreq, dtype=np.complex128)
        count = 0
        for ib in density_b:
            for jb in density_b:
                for js in range(ns):
                    for ks in range(ns):
                        out += mat[ib, jb, js, ks, :]
                        count += 1

        if count == 0:
            return out
        return out / float(count)

    def _build_solver_consistent(self) -> None:
        """Rebuild the solver-consistent interaction served to PImp/WImp.

        dyn.json collapses the correlated bath to one scalar D(nu) coupled to
        the total density, so the impurity chi was generated by v + D(nu) on
        every density pair — not by the matrix-valued Weiss field.  P =
        -chi (1 - U chi)^-1 only removes the reducible ladders if U is that
        same interaction, so PImp/WImp must amputate with this reconstruction
        (gw_edmft_v208 edmft.py:2727, FullGWEDMFT Boson.F read_Uijkl_gname),
        not with the full matrix ``f``.
        """
        pkey = self.key
        self.cf_to_solver = self._dynamic_average(pkey, self.cf)
        self.cf_to_solver_uniform = self._dynamic_average(pkey, self.cf_uniform)

        v = np.asarray(self.vloc.vproj[pkey], dtype=np.complex128)
        density_b = self._density_boson_indices(pkey)
        ix = np.ix_(density_b, density_b)
        if self.uoffzero:
            v = v.copy()
            off_density = np.ones(v.shape[0], dtype=bool)
            off_density[density_b] = False
            v[off_density, ...] = 0.0
            v[:, off_density, ...] = 0.0

        def _assemble(scalar):
            f = np.repeat(v[..., np.newaxis], scalar.shape[-1], axis=4)
            f[ix] += scalar[np.newaxis, np.newaxis, np.newaxis, np.newaxis, :]
            return np.asfortranarray(f)

        self.f_to_solver = _assemble(self.cf_to_solver)
        self.f_to_solver_uniform = _assemble(self.cf_to_solver_uniform)

        return None

    def SolverStaticInteraction(self, key) -> tuple[np.ndarray, str]:
        """Return the solver interaction at uniform bosonic zero frequency."""
        if self.f is None:
            return self.vloc.vproj[key], "bare_vloc"

        solver_uniform = getattr(self, "f_to_solver_uniform", None)
        if solver_uniform is not None:
            return solver_uniform[..., 0], "bweiss_solver_uniform_nu0"

        solver_dlr = getattr(self, "f_to_solver", None)
        if solver_dlr is not None and hasattr(self.dlr, "MatsubaraDLR2UniformGrid"):
            return (
                self.dlr.MatsubaraDLR2UniformGrid(solver_dlr, sign=1)[..., 0],
                "bweiss_solver_dlr_to_uniform_nu0",
            )

        logger.warning(
            "[sighimp] key=%s: solver-consistent BWeiss unavailable; "
            "using legacy matrix-valued interaction",
            key,
        )
        if getattr(self, "f_uniform", None) is not None:
            return self.f_uniform[..., 0], "bweiss_uniform_nu0"
        if hasattr(self.dlr, "MatsubaraDLR2UniformGrid"):
            return (
                self.dlr.MatsubaraDLR2UniformGrid(self.f, sign=1)[..., 0],
                "bweiss_dlr_to_uniform_nu0",
            )
        return self.vloc.vproj[key], "bare_vloc"

    def Cal(self):
        nfreq = len(self.dlr.nu)

        self.denominator_smin = np.nan
        self.denominator_smax = np.nan
        self.denominator_cond = np.nan
        self.denominator_bad_frequency = -1
        self.denominator_bad = False
        self.denominator_fallback = False
        self.projection_delta_abs = np.nan
        self.projection_delta_rel = np.nan

        self.c2_raw = None
        self.c2_mixed = None
        self.cf_raw = None
        if self.w is None:
            raise ValueError("BWeiss.Cal requires w")

        wsource = getattr(self.w, "f", self.w)
        w = np.asarray(wsource, dtype=np.complex128)
        if not np.all(np.isfinite(w)):
            raise ValueError("BWeiss w contains non-finite values")
        if w.shape[4] != nfreq:
            raise ValueError(
                f"BWeiss frequency mismatch key '{self.key}': "
                f"{w.shape[4]} != {nfreq}"
            )

        v = np.asarray(self.vloc.vproj[self.key], dtype=np.complex128)
        if v.shape != w.shape[:4]:
            raise ValueError(
                f"BWeiss static interaction shape mismatch key '{self.key}': "
                f"{v.shape} != {w.shape[:4]}"
            )
        vdyn = np.broadcast_to(v[..., np.newaxis], w.shape)
        if self.p is None:
            self.f = np.array(w, copy=True, order="F")
        else:
            psource = getattr(self.p, "f", self.p)
            p = np.asarray(psource, dtype=np.complex128)
            if p.shape != w.shape:
                raise ValueError(
                    f"BWeiss p shape mismatch: {p.shape} != {w.shape}"
                )
            if not np.all(np.isfinite(p)):
                raise ValueError("BWeiss p contains non-finite values")
            (
                self.denominator_smin,
                self.denominator_smax,
                self.denominator_cond,
                self.denominator_bad_frequency,
                self.denominator_bad,
            ) = self._denominator_metrics(w, p)

            if self.denominator_bad:
                diagnostic = (
                    f"key='{self.key}' iteration={self.iteration} "
                    f"smin={self.denominator_smin:.6e} "
                    f"smax={self.denominator_smax:.6e} "
                    f"cond={self.denominator_cond:.6e} "
                    f"frequency={self.denominator_bad_frequency}"
                )
                if self.iteration is not None and self.iteration > 1:
                    previous_cf = self.ReadBrdPrev("bweiss", w.shape)
                    if previous_cf is None:
                        raise RuntimeError(
                            "BWeiss denominator is near singular and no "
                            f"previous bath is available: {diagnostic}"
                        )
                    warnings.warn(
                        "BWeiss denominator is near singular; reusing "
                        f"previous bath: {diagnostic}",
                        RuntimeWarning,
                    )
                    self.cf = np.array(previous_cf, copy=True, order="F")
                    self.f = np.asfortranarray(self.cf + vdyn)
                    self.denominator_fallback = True
                    if getattr(self, "static_fit", False):
                        self.cstatic = self.ReadBrdPrev("bweiss_cstatic", self.cf.shape[:-1])
                    self._RebuildBath()
                    return None

                warnings.warn(
                    "BWeiss denominator is near singular on the first "
                    f"iteration; continuing without fallback: {diagnostic}",
                    RuntimeWarning,
                )

            self.f = self.Dyson(w, -p)

        if self.f.shape[4] != nfreq:
            raise ValueError(
                f"BWeiss frequency mismatch for key '{self.key}': "
                f"{self.f.shape[4]} != {nfreq}"
            )

        v = np.asarray(self.vloc.vproj[self.key], dtype=np.complex128)
        if v.shape != self.f.shape[:4]:
            raise ValueError(
                f"BWeiss static interaction shape mismatch for key '{self.key}': "
                f"{v.shape} != {self.f.shape[:4]}"
            )
        vdyn = np.broadcast_to(v[..., np.newaxis], self.f.shape)
        self.cf = self.f - vdyn
        # Keep the raw bath until Mixing: FullGWEDMFT mixes Uweisstot before
        # f0brd, and projection fallbacks must still refer to the prior bath.
        self.cf_raw = np.array(self.cf, copy=True)
        self._RebuildBath()
        self.c2_raw = self._BathC2(self.cf)

        return None

    def _BathC2(self, cf):
        """Measure the c2/nu^2 coefficient on the grid used for projection."""
        if getattr(self, "static_fit", False):
            src = self.dlr.MatsubaraDLR2UniformGrid(cf, sign=1)
            kw = dict(grid="uniform", highzero=False, tail_points=5, tail_log_spaced=False)
        else:
            src, kw = cf, dict(grid="dlr", highzero=True)
        if src.shape[-1] < 5:
            return np.full(cf.shape[:-1], np.nan, dtype=complex)
        return -self.Moment(src, oddzero=True, **kw)[0][..., 1]

    def _RebuildBath(self):
        if getattr(self, "static_fit", False):
            if self.cstatic is None:
                self.cstatic = np.zeros(self.cf.shape[:-1], dtype=complex)
            dynamic = self.cf - self.cstatic[..., None]
            self.cf_uniform = self.dlr.MatsubaraDLR2UniformGrid(dynamic, sign=1) + self.cstatic[..., None]
            self.f_uniform = self.cf_uniform + self.vloc.vproj[self.key][..., None]
            self.ct = self.F2T(dynamic)
            self.t = self.ct.copy()
        else:
            self.f_uniform = self.dlr.MatsubaraDLR2UniformGrid(self.f, sign=1)
            self.cf_uniform = self.dlr.MatsubaraDLR2UniformGrid(self.cf, sign=1)
            self.t = self.F2T(self.f)
            self.ct = self.F2T(self.cf)
        self._build_solver_consistent()

    def _ProjectBath(self, cf):
        if getattr(self, "static_fit", False):
            return self._StaticFitProjection(cf, "bweiss")
        projected = self.CausalProjection(
            cf, grid="dlr", coefficient_sign=-1,
            oddzero=True, highzero=True, constraint_tol="auto",
            fallback_matrix=self.ReadBrdPrev("bweiss", cf.shape),
        )
        self.projection_delta_abs = float(np.max(np.abs(projected - cf)))
        self.projection_delta_rel = float(
            np.linalg.norm(projected - cf)
            / max(float(np.linalg.norm(cf)), np.finfo(float).eps)
        )
        return projected

    def Mixing(self, control : dict) -> None:
        """Mix and project the bath used by CTQMC, PImp, and WImp."""
        if self.cf is None:
            return None
        project_first = control.get("BWeissProjectFirst", False)
        method = control["mixing_method"]
        mix = float(control["mix_u"] if "mix_u" in control else control["mix"])
        static_fit = getattr(self, "static_fit", False)
        self.projection_order = "project_then_mix" if project_first else "mix_then_project"
        previous_static = None
        if project_first:
            if str(method).lower() != "linear":
                raise ValueError("BWeissProjectFirst requires linear mixing")
            if static_fit and mix < 1.0 and self.iteration > 1:
                # The presence of last determines whether MixComponent will mix.
                path = f"{self.group}/Mixing/{self.key}/{self.component}/last"
                with h5py.File(self.hdf5file, "r") as handle:
                    last = handle[path][()] if path in handle else None
                if last is not None:
                    previous_cf = self.ReadBrdPrev("bweiss", self.cf.shape)
                    previous_static = self.ReadBrdPrev("bweiss_cstatic", self.cf.shape[:-1])
                    if previous_static is None or not np.array_equal(last, previous_cf):
                        raise RuntimeError(
                            "BWeissProjectFirst requires matching mixing history and "
                            f"projection caches for {self.key} at iteration {self.iteration}"
                        )
            self.cf = self._ProjectBath(self.cf)

        self.cf = super().Mixing(
            iter=self.iteration,
            mix=mix,
            component=self.component,
            value=self.cf,
            method=method,
            npulay=int(control["npulay"]),
            key=self.key,
        )
        if project_first:
            if previous_static is not None:
                self.cstatic = mix * self.cstatic + (1.0 - mix) * previous_static
            if static_fit:
                self.WriteBrdPrev("bweiss_cstatic", self.cstatic)
            self.c2_mixed = self._BathC2(self.cf)
        else:
            self.cf = self._ProjectBath(self.cf)
            self.c2_mixed = getattr(self, "_projection_c2", None)
            IO.OverwriteMixingLast(
                self.hdf5file, self.group, self.key, self.component, self.cf
            )
        self.WriteBrdPrev("bweiss", self.cf)
        v = np.asarray(self.vloc.vproj[self.key], dtype=np.complex128)
        vdyn = np.broadcast_to(v[..., np.newaxis], self.cf.shape)
        self.f = np.asfortranarray(self.cf + vdyn)
        self._RebuildBath()

        return None

    def Save(self, fn: str, obj : np.ndarray = None, scf: bool = True):
        if fn is None:
            raise ValueError("BWeiss.Save requires fn")
        fn_write = fn
        if scf:
            if self.iteration is None:
                raise ValueError("BWeiss.Save requires iteration when scf=True")
            fn_write = f"{fn}.{self.iteration}.{self.key}"

        with h5py.File(self.hdf5file,'a') as file:
            bweiss = IO.Group(file, self.group, self.subgroup)
            if obj is not None:
                IO.CreateDataset(bweiss, fn_write, obj, dtype=complex)
            elif self.f is None:
                # Static DMFT: retain the historical bare-interaction record
                # without pretending that a dynamic bosonic bath exists.
                IO.CreateDataset(bweiss, fn_write, self.vloc.vproj[self.key], dtype=complex)
                bweiss[fn_write].attrs['is_bare'] = True
            else:
                IO.CreateDataset(bweiss, fn_write, self.f, dtype=complex)
                order = getattr(self, "projection_order", "mix_then_project")
                bweiss[fn_write].attrs['projection_order'] = order
                IO.CreateDataset(bweiss, fn_write + '_correlated', self.cf, dtype=complex)
                if getattr(self, "cf_raw", None) is not None:
                    name = fn_write + '_correlated_raw'
                    IO.CreateDataset(bweiss, name, self.cf_raw, dtype=complex)
                    bweiss[name].attrs['stage'] = 'before mixing'
                IO.CreateDataset(bweiss, fn_write + '_uniform', self.f_uniform, dtype=complex)
                IO.CreateDataset(bweiss, fn_write + '_correlated_uniform', self.cf_uniform, dtype=complex)
                if getattr(self, "static_fit", False) and hasattr(self, "raw_uniform"):
                    self._SaveStaticFitDiagnostics(bweiss, fn_write)
                    bweiss[fn_write + '_raw_uniform'].attrs['stage'] = (
                        'before projection and mixing' if order == 'project_then_mix'
                        else 'after mixing, before projection'
                    )
                for stage in ("raw", "mixed"):
                    c2 = getattr(self, f"c2_{stage}", None)
                    if c2 is not None:
                        name = fn_write + f"_c2_{stage}"
                        IO.CreateDataset(bweiss, name, c2, dtype=complex)
                        bweiss[name].attrs['convention'] = 'Ucorr = c0 + c2/nu^2; C_U = -c2'
                        if stage == 'raw':
                            bweiss[name].attrs['stage'] = 'before mixing'
                        else:
                            bweiss[name].attrs['stage'] = (
                                'after projection and mixing' if order == 'project_then_mix'
                                else 'after mixing, before projection'
                            )
                        bweiss[name].attrs['grid'] = 'uniform' if getattr(self, 'static_fit', False) else 'dlr'
                diagnostics = {
                    "denominator_smin": getattr(
                        self, "denominator_smin", np.nan
                    ),
                    "denominator_smax": getattr(
                        self, "denominator_smax", np.nan
                    ),
                    "denominator_cond": getattr(
                        self, "denominator_cond", np.nan
                    ),
                    "denominator_bad_frequency": getattr(
                        self, "denominator_bad_frequency", -1
                    ),
                    "denominator_fallback": int(getattr(
                        self, "denominator_fallback", False
                    )),
                    "projection_delta_abs": getattr(
                        self, "projection_delta_abs", np.nan
                    ),
                    "projection_delta_rel": getattr(
                        self, "projection_delta_rel", np.nan
                    ),
                }
                for diagnostic_name, diagnostic_value in diagnostics.items():
                    IO.CreateDataset(
                        bweiss,
                        fn_write + '_' + diagnostic_name,
                        np.asarray(diagnostic_value),
                    )
                if self.f_to_solver is not None:
                    IO.CreateDataset(bweiss, fn_write + '_to_solver', self.f_to_solver, dtype=complex)
                bweiss[fn_write].attrs['is_bare'] = bool(self.is_bare)

        return None


class WImp(BLocDyn):

    def __init__(self, crystal : Crystal, dlr : DLR, projector : Projector, key,
                 utilde : np.ndarray, polarization : np.ndarray, hdf5file : str = None,
                 group : str = None, iteration: int = None):

        super().__init__(crystal, dlr, projector)

        self.key = self.ResolveProblemKey(key)
        self.utilde = utilde
        self.polarization = polarization
        self.hdf5file = hdf5file
        self.group = group
        self.subgroup = self.__class__.__name__
        self.iteration = iteration
        self.f = None
        self.f_uniform = None
        self.t = None
        self.Cal()

    def Cal(self):
        self.f = self.Dyson(self.utilde, self.polarization)
        self.f_uniform = np.asfortranarray(
            self.dlr.MatsubaraDLR2UniformGrid(self.f, sign=1)
        )
        self.t = self.F2T(self.f)

        return None

    def Save(self, fn: str, obj : np.ndarray = None, scf: bool = True):
        if fn is None:
            raise ValueError("WImp.Save requires fn")
        fn_write = fn
        if scf:
            if self.iteration is None:
                raise ValueError("WImp.Save requires iteration when scf=True")
            fn_write = f"{fn}.{self.iteration}.{self.key}"

        with h5py.File(self.hdf5file, 'a') as file:
            wimp = IO.Group(file, self.group, self.subgroup)
            if obj is not None:
                IO.CreateDataset(wimp, fn_write, obj, dtype=complex)
            else:
                IO.CreateDataset(wimp, fn_write, self.f, dtype=complex)
                IO.CreateDataset(wimp, fn_write + '_uniform', self.f_uniform, dtype=complex)

        return None


class PLoc(BLocDyn):

    def __init__(self, crystal : Crystal, dlr : DLR, projector : Projector, key, gloc : np.ndarray = None, hdf5file : str = None, group : str = None, iteration: int = None):

        super().__init__(crystal, dlr, projector)

        self.key = self.ResolveProblemKey(key)
        self.hdf5file = hdf5file
        self.group = group
        self.subgroup = self.__class__.__name__
        self.iteration = iteration

        ns = self.crystal.ns
        nborb = self.projector.bprojector[self.key].shape[1]
        nfreq = len(self.dlr.nu)
        ntau = len(self.dlr.tauB)

        self.t = np.zeros((nborb, nborb, ns, ns, ntau), dtype=np.complex128, order='F')
        self.f = np.zeros((nborb, nborb, ns, ns, nfreq), dtype=np.complex128, order='F')

        if gloc is None:
            raise ValueError("Error, There is no local Green's function.")
        self.gloc = gloc
        
        self.Cal()
        self.f = self.T2F(self.t)

    def Cal(self):

        ns = self.crystal.ns
        ntau = len(self.dlr.tauB)

        grt = np.asarray(self.gloc, dtype=np.complex128)

        grt = self.TauF2TauB(grt)

        nborb = self.projector.bprojector[self.key].shape[1]
        pol_tau = np.zeros((nborb, nborb, ns, ns, ntau), dtype=np.complex128, order='F')

        gmrt = self.T2mT(grt)

        if ns == 2:
            map0 = np.array([self.projector.ProbBorb2FPair(self.key, iorb)[0] for iorb in range(nborb)])
            map1 = np.array([self.projector.ProbBorb2FPair(self.key, iorb)[1] for iorb in range(nborb)])
            
            term1_tensor = gmrt[map1[np.newaxis, :], map0[:, np.newaxis], :, :]
            term2_tensor = grt[map1[:, np.newaxis], map0[np.newaxis, :], :, :]
            diagonal_product = term1_tensor * term2_tensor
            s_indices = np.arange(ns)

            pol_tau[:, :, s_indices, s_indices, :] = diagonal_product

        else:
            if self.crystal.soc == True:
                C = 1
                map0 = np.array([self.projector.ProbBorb2FPair(self.key, iorb)[0] for iorb in range(nborb)])
                map1 = np.array([self.projector.ProbBorb2FPair(self.key, iorb)[1] for iorb in range(nborb)])

                term1_slice = gmrt[map1[np.newaxis, :], map0[:, np.newaxis], 0, :]
                term2_slice = grt[map1[:, np.newaxis], map0[np.newaxis, :], 0, :]
                result_slice = term1_slice * term2_slice * C
                pol_tau[:, :, 0, 0, :] = result_slice

            else:
                C = 2
                map0 = np.array([self.projector.ProbBorb2FPair(self.key, iorb)[0] for iorb in range(nborb)])
                map1 = np.array([self.projector.ProbBorb2FPair(self.key, iorb)[1] for iorb in range(nborb)])

                term1_slice = gmrt[map1[np.newaxis, :], map0[:, np.newaxis], 0, :]
                term2_slice = grt[map1[:, np.newaxis], map0[np.newaxis, :], 0, :]
                result_slice = term1_slice * term2_slice * C
                pol_tau[:, :, 0, 0, :] = result_slice

        self.t = np.asfortranarray(pol_tau)

        return None

    def Save(self, fn: str, obj : np.ndarray = None, scf: bool = True):
        if fn is None:
            raise ValueError("PLoc.Save requires fn")
        fn_write = fn
        if scf:
            if self.iteration is None:
                raise ValueError("PLoc.Save requires iteration when scf=True")
            fn_write = f"{fn}.{self.iteration}.{self.key}"

        with h5py.File(self.hdf5file,'a') as file:
            ploc = IO.Group(file, self.group, self.subgroup)
            if obj is not None:
                IO.CreateDataset(ploc, fn_write, obj, dtype=complex)
            else:
                IO.CreateDataset(ploc, fn_write, self.f, dtype=complex)

        return None

# class PolImp(BLocDyn): # read Polarizability from CTQMC

#     def __init__(self, crystal: Crystal, ft: FTGrid):
#         super().__init__(crystal, ft)

#         pass

class WLoc(BLocDyn):

    def __init__(self, crystal : Crystal, dlr : DLR, projector : Projector, key,
                 wlat : np.ndarray = None, vloc : np.ndarray = None,
                 hdf5file : str = None, group : str = None, iteration: int = None,
                 causal: bool = False, causal_projection: bool = True):

        super().__init__(crystal, dlr, projector)
        self.causal_projection = bool(causal_projection)

        self.causal = causal
        self.cstatic = None
        self.key = self.ResolveProblemKey(key)

        ns = self.crystal.ns
        nborb = self.projector.bprojector[self.key].shape[1]
        nfreq = len(self.dlr.nu)
        ntau = len(self.dlr.tauB)

        # W quantity
        self.t = np.zeros((nborb, nborb, ns, ns, ntau), dtype=np.complex128, order='F')
        self.f = np.zeros((nborb, nborb, ns, ns, nfreq), dtype=np.complex128, order='F')

        # Wc quantity
        self.ct = np.zeros((nborb, nborb, ns, ns, ntau), dtype=np.complex128, order='F')
        self.cf = np.zeros((nborb, nborb, ns, ns, nfreq), dtype=np.complex128, order='F')

        self.hdf5file = hdf5file
        self.group = group
        self.subgroup = self.__class__.__name__
        self.iteration = iteration
        if wlat is None:
            raise ValueError("Error, lattice screened interaction doesn't exist")
        self.wlat = wlat.kf if hasattr(wlat, "kf") else wlat
        self.vloc = vloc

        self.Cal()

    def Cal(self):  # calculate W and Wc

        wlat = np.asarray(self.wlat, dtype=np.complex128)
        if wlat.ndim != 6:
            raise ValueError(f"WLoc expects 6D lattice W, got {wlat.ndim}D")
        self.f = PJ.BLatDyn(wlat, self.projector.bprojector[self.key])
        # Preserve the direct spatial projection of lattice W. BWeiss keeps
        # its separate causal projection and fallback path.
        if self.vloc is None:
            self.cf = None
        else:
            vdyn = np.broadcast_to(
                np.asarray(self.vloc, dtype=np.complex128)[..., np.newaxis],
                self.f.shape,
            )
            self.cf = np.asfortranarray(self.f - vdyn)

        if self.causal:
            if self.cf is None:
                raise ValueError("WLoc causal projection requires bare vloc")
            self.cf = self._StaticFitProjection(self.cf, "wloc")
            self.f = np.asfortranarray(self.cf + vdyn)
            self.ct = self.F2T(self.cf - self.cstatic[..., None])
            self.t = self.ct.copy()
        else:
            self.t = self.F2T(self.f)
            self.ct = None if self.cf is None else self.F2T(self.cf)

        return None

    def Save(self, fn: str, obj : np.ndarray = None, scf: bool = True):
        if fn is None:
            raise ValueError("WLoc.Save requires fn")
        fn_write = fn
        if scf:
            if self.iteration is None:
                raise ValueError("WLoc.Save requires iteration when scf=True")
            fn_write = f"{fn}.{self.iteration}.{self.key}"

        with h5py.File(self.hdf5file,'a') as file:
            wloc = IO.Group(file, self.group, self.subgroup)
            if obj is not None:
                IO.CreateDataset(wloc, fn_write, obj, dtype=complex)
            else:
                IO.CreateDataset(wloc, fn_write, self.f, dtype=complex)
                if self.causal:
                    self._SaveStaticFitDiagnostics(wloc, fn_write)

        return None

# class WImp(BLocDyn):

#     def __init__(self, crystal: Crystal, ft: FTGrid, flocdyn: FLocDyn):
#         super().__init__(crystal, ft, flocdyn)

#         pass

# class WcLoc(BLocDyn):

#     def __init__(self, crystal: Crystal, ft: FTGrid, flocdyn: FLocDyn):
#         super().__init__(crystal, ft, flocdyn)

#         pass

# class WcImp(BLocDyn):

#     def __init__(self, crystal: Crystal, ft: FTGrid, flocdyn: FLocDyn):
#         super().__init__(crystal, ft, flocdyn)

#         pass
