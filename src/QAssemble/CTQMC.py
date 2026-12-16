import numpy as np
import matplotlib.pyplot as plt
import sys, os
import gc
import h5py
import json
import subprocess
import logging
from .utility.DLR import DLR
from .FLocDyn import *
from .FLocStc import SigHImp, SigFImp
from .BLocDyn import *
from .BLocStc import *
from .utility.Common import Common
from .utility.HDF5 import IO
from .utility.Fourier import Fourier

logger = logging.getLogger("QAssemble")

class CTQMC(object):

    def __init__(self, dlr : DLR, fweiss : FWeiss, bweiss : BWeiss, key, control : dict = None, hdf5file : str = None, group : str = None):

        self.dlr = dlr
        self.fweiss = fweiss
        self.bweiss = bweiss
        self.control = control if control is not None else {}
        self.hdf5file = hdf5file
        self.group = group
        self.crystal = fweiss.crystal
        self.ft = dlr
        self.projector = fweiss.projector
        self.bprojector = bweiss.projector
        self.key = key if key in self.projector.fprojector else str(key)
        self.gimp = None
        self.sighimp = None
        self.sigfimp = None
        self.sigimp = None
        self.chi = None
        self.pimp = None
        self.wimp = None

        self.work_dir = os.path.abspath(os.getcwd())
        cwd = self.work_dir
        if os.path.basename(cwd) == "ctqmc":
            self.root_dir = os.path.dirname(cwd)
            self.ctqmc_dir = cwd
        else:
            self.root_dir = cwd
            self.ctqmc_dir = os.path.join(self.root_dir, "ctqmc")
        os.makedirs(self.ctqmc_dir, exist_ok=True)
        os.chdir(self.ctqmc_dir)

    def _ctqmc_matrix_labels(self, equiv : np.ndarray) -> list:
        mat = np.kron(np.eye(2, dtype=int), np.asarray(equiv, dtype=int))
        labels = mat.astype(object).tolist()
        for ii in range(len(labels)):
            for jj in range(len(labels[ii])):
                labels[ii][jj] = "" if labels[ii][jj] == 0 else str(int(labels[ii][jj]))
        return labels

    def _use_dyn(self) -> bool:
        return getattr(self.bweiss, "cf", None) is not None

    def _control_bool(self, *names, default=False):
        for name in names:
            if name in self.control:
                value = self.control[name]
                if isinstance(value, bool):
                    return value
                if isinstance(value, str):
                    value_lower = value.strip().lower()
                    if value_lower in {"true", "t", "1", "yes", "y", "on"}:
                        return True
                    if value_lower in {"false", "f", "0", "no", "n", "off"}:
                        return False
                return bool(value)
        return default

    def _control_float(self, *names, default):
        for name in names:
            if name in self.control:
                return float(self.control[name])
        return float(default)

    def _control_int(self, *names, default):
        for name in names:
            if name in self.control:
                return int(self.control[name])
        return int(default)

    def _control_string(self, *names, default):
        for name in names:
            if name in self.control:
                return str(self.control[name]).lower()
        return str(default).lower()

    def _read_ctqmc_function_dict(self, data : dict) -> dict:
        matdict = {}
        for sigma_key, val in data.items():
            function = val["function"] if isinstance(val, dict) and "function" in val else val
            real = np.asarray(function["real"], dtype=np.float64)
            imag = np.asarray(function.get("imag", np.zeros_like(real)), dtype=np.float64)
            matdict[sigma_key] = real + 1j * imag
        return matdict

    def _dynamic_dict_to_array(self, equiv : np.ndarray, matdict : dict) -> np.ndarray:
        norb = len(equiv)
        ns = self.crystal.ns
        nind = int(np.amax(equiv))
        sample_key = "1" if "1" in matdict else next(iter(matdict))
        sample = np.asarray(matdict[sample_key], dtype=np.complex128)
        nfreq = sample.shape[0] if ns == 1 else sample.shape[1]
        matout = np.zeros((norb, norb, ns, nfreq), dtype=np.complex128, order="F")

        for ind in range(1, nind + 1):
            key = str(ind) if str(ind) in matdict else ind
            if key not in matdict:
                continue
            val = np.asarray(matdict[key], dtype=np.complex128)
            pos = Common.FindPositions(equiv, ind)
            if ns == 1:
                if val.ndim != 1:
                    raise ValueError(
                        f"CTQMC function '{ind}' must be 1D for ns=1"
                    )
                for ii, jj in pos:
                    matout[ii, jj, 0, :] = val
            else:
                if val.ndim != 2 or val.shape[0] != ns:
                    raise ValueError(
                        f"CTQMC function '{ind}' must have shape (ns, nfreq)"
                    )
                for js in range(ns):
                    for ii, jj in pos:
                        matout[ii, jj, js, :] = val[js, :]
        return np.asfortranarray(matout)

    def _sigma_array_to_ctqmc_dict(
        self,
        equiv : np.ndarray,
        template : dict,
        sigma_grid : np.ndarray,
    ) -> dict:
        out = {}
        nind = int(np.amax(equiv))
        for ind in range(1, nind + 1):
            key = str(ind)
            src_key = key if key in template else ind
            if src_key not in template:
                continue
            pos = Common.FindPositions(equiv, ind)
            if self.crystal.ns == 1:
                val = np.zeros(sigma_grid.shape[-1], dtype=np.complex128)
                for ii, jj in pos:
                    val += sigma_grid[ii, jj, 0, :]
                val /= len(pos)
            else:
                val = np.zeros((self.crystal.ns, sigma_grid.shape[-1]), dtype=np.complex128)
                for js in range(self.crystal.ns):
                    for ii, jj in pos:
                        val[js, :] += sigma_grid[ii, jj, js, :]
                    val[js, :] /= len(pos)
            entry = dict(template[src_key])
            entry["function"] = {
                "real": np.real(val).tolist(),
                "imag": np.imag(val).tolist(),
            }
            out[key] = entry
        return out

    def _read_sigma_error_grid(self, equiv : np.ndarray):
        if not os.path.exists("params.err.json"):
            return None
        try:
            with open("params.err.json") as fh:
                errjson = json.load(fh)
            partition = errjson.get("partition", errjson)
            sigma_err = partition.get("self-energy")
            if sigma_err is None:
                return None
            return self._dynamic_dict_to_array(
                equiv, self._read_ctqmc_function_dict(sigma_err)
            )
        except (OSError, KeyError, TypeError, ValueError) as exc:
            logger.warning(f"[sigimp-guard] ignoring params.err.json: {exc}")
            return None

    def _sigimp_guard_metrics(self, sigma_grid : np.ndarray, err_grid=None) -> dict:
        arr = np.asarray(sigma_grid, dtype=np.complex128)
        nfreq = arr.shape[-1]
        nwin = max(1, min(self._control_int(
            "SigImpGuardLowFreqPoints",
            "sigimp_guard_low_freq_points",
            default=80,
        ), nfreq))

        rough_re = 0.0
        rough_im = 0.0
        max_pos_imag = -np.inf
        diag_n = min(arr.shape[0], arr.shape[1])
        for iorb in range(diag_n):
            for js in range(arr.shape[2]):
                vals = arr[iorb, iorb, js, :]
                if not np.isnan(vals.imag).all():
                    max_pos_imag = max(max_pos_imag, float(np.nanmax(vals.imag)))
                vals = vals[:nwin]
                if vals.size >= 3:
                    d2 = np.diff(vals, n=2)
                    d2_re = np.abs(d2.real)
                    d2_im = np.abs(d2.imag)
                    if np.any(np.isfinite(d2_re)):
                        rough_re = max(rough_re, float(np.nanmean(d2_re)))
                    if np.any(np.isfinite(d2_im)):
                        rough_im = max(rough_im, float(np.nanmean(d2_im)))

        err_mean = np.nan
        err_max = np.nan
        if err_grid is not None:
            err_abs = np.abs(np.asarray(err_grid, dtype=np.complex128))
            err_mean = float(np.nanmean(err_abs))
            err_max = float(np.nanmax(err_abs))

        finite = bool(np.all(np.isfinite(arr.real)) and np.all(np.isfinite(arr.imag)))
        return {
            "finite": finite,
            "raw_roughness_re": float(rough_re),
            "raw_roughness_im": float(rough_im),
            "raw_roughness": float(max(rough_re, rough_im)),
            "err_mean": err_mean,
            "err_max": err_max,
            "max_positive_imag": float(max_pos_imag),
        }

    def _evaluate_sigimp_guard(self, iter : int, sigma_grid : np.ndarray, err_grid=None) -> dict:
        enabled = self._control_bool("SigImpGuard", "sigimp_guard", default=True)
        mode = self._control_string(
            "SigImpGuardMode", "sigimp_guard_mode", default="fallback_previous"
        )
        im_tol = self._control_float(
            "SigImpGuardImTol", "sigimp_guard_im_tol", default=1.0e-10
        )
        metrics = self._sigimp_guard_metrics(sigma_grid, err_grid=err_grid)
        diagnostics = dict(metrics)
        diagnostics.update({
            "guard_enabled": bool(enabled),
            "guard_status": "accepted",
            "guard_reason": "ok",
            "broken": [],
            "used_fallback": False,
            "fallback_source": "",
            "previous_iteration": int(iter) - 1 if iter > 1 else -1,
        })
        if not enabled or mode == "off":
            diagnostics["guard_status"] = "disabled"
            diagnostics["guard_reason"] = "disabled"
            return diagnostics

        reasons = []
        equiv = np.asarray(self.projector.equiv[self.key], dtype=int)
        for ind in np.unique(equiv[equiv > 0]):
            positions = Common.FindPositions(equiv, ind)
            rows, cols = zip(*positions)
            diagonal = [ii for ii, jj in positions if ii == jj]
            for js in range(self.crystal.ns):
                vals = sigma_grid[rows, cols, js, :]
                if not np.all(np.isfinite(vals)):
                    reason = "nonfinite"
                elif diagonal and np.max(sigma_grid[diagonal, diagonal, js, :].imag) > im_tol:
                    reason = "positive_imag"
                else:
                    continue
                diagnostics["broken"].append((int(ind), js))
                if reason not in reasons:
                    reasons.append(reason)

        if reasons:
            diagnostics["guard_status"] = "failed"
            diagnostics["guard_reason"] = ",".join(reasons)
        return diagnostics

    def _replace_broken_sigma(
        self, iter : int, sigma_input : dict, sigma_grid : np.ndarray, diag : dict
    ) -> None:
        if not diag["broken"]:
            return
        previous = None
        source = "zero"
        if (
            iter > 1 and self.hdf5file is not None and self.group is not None
            and os.path.exists(self.hdf5file)
        ):
            with h5py.File(self.hdf5file, "r") as handle:
                base = f"{self.group}/SigCImp"
                for name, path in (
                    ("sigimp_input", f"{base}/sigimp_input.{iter - 1}.{self.key}"),
                    ("sigimp_mixed", f"{base}/sigimp.{iter - 1}.{self.key}_uniform"),
                ):
                    if path in handle:
                        previous = np.asarray(handle[path][()], dtype=np.complex128)
                        source = name
                        break
        if previous is not None and previous.shape != sigma_grid.shape:
            raise ValueError(
                f"SigImp guard {source} shape mismatch for key={self.key}, "
                f"iter={iter}: expected {sigma_grid.shape}, got {previous.shape}"
            )
        if source == "sigimp_mixed":
            logger.warning(
                "[sigimp-guard] key=%s iter=%s: legacy restart has no "
                "sigimp_input; using previous mixed sigimp_uniform",
                self.key, iter,
            )

        equiv = np.asarray(self.projector.equiv[self.key], dtype=int)
        for ind, js in diag["broken"]:
            # Keep current HF moments paired with the current density; replace only Sigma_c.
            m0 = complex(sigma_input[str(ind)]["moments"][0])
            positions = Common.FindPositions(equiv, ind)
            ii, jj = positions[0]
            value = m0 if previous is None else m0 + previous[ii, jj, js, :]
            for ii, jj in positions:
                sigma_grid[ii, jj, js, :] = value
            logger.warning(
                "[sigimp-guard] key=%s iter=%s class=%s spin=%s: "
                "replaced Sigma_c input from %s reason=%s",
                self.key, iter, ind, js, source, diag["guard_reason"],
            )
        diag["used_fallback"] = previous is not None
        diag["fallback_source"] = source

    def _smooth_sigma_grid(self, sigma_grid : np.ndarray) -> np.ndarray:
        try:
            omega = np.asarray(self.dlr.MatsubaraFermionUniform(), dtype=float)
        except AttributeError:
            return sigma_grid
        if len(omega) != sigma_grid.shape[-1]:
            return sigma_grid
        broadener = getattr(getattr(self, "fweiss", None), "GaussianLinearBroad", None)
        if broadener is None:
            return sigma_grid
        # Full uses the solver's green Matsubara cutoff (params.json).
        cutoff = self._control_float(
            "GreenCutoff", "green_cutoff", default=float(self.dlr.cutoff) / 100
        )
        return broadener(omega, sigma_grid, 0.05, 1.0 / float(self.dlr.beta), cutoff)

    def _resolve_sighimp_vloc(self, key):
        return self.bweiss.SolverStaticInteraction(key)

    def _write_sigimp_guard_diagnostics(self, iter : int, diagnostics : dict) -> None:
        if self.hdf5file is None or self.group is None:
            return
        with h5py.File(self.hdf5file, "a") as handle:
            group = IO.Group(handle, self.group, "SigImpGuard", self.key, f"metrics.{iter}")
            for name, value in diagnostics.items():
                if name == "broken":
                    value = ",".join(f"{ind}/{js}" for ind, js in value)
                if isinstance(value, (bool, np.bool_)):
                    group.attrs[name] = int(value)
                elif isinstance(value, (int, float, np.integer, np.floating)):
                    group.attrs[name] = value
                elif isinstance(value, str):
                    group.attrs[name] = value

    @staticmethod
    def _broken_hyb_classes(hyb, equiv, im_tol):
        broken = []
        for label in np.unique(equiv[equiv > 0]):
            members = equiv == label
            diagonal = np.flatnonzero(np.diag(members))
            finite = np.isfinite(hyb[members]).all(axis=(0, 2))
            positive = (hyb[diagonal, diagonal].imag > im_tol).any(axis=(0, 2))
            broken.extend((int(label), int(spin)) for spin in np.flatnonzero(~finite | positive))
        return broken

    def _previous_hyb_input(self, iteration, equiv, shape, im_tol):
        key = self.key
        if self.hdf5file is not None and self.group is not None and os.path.exists(self.hdf5file):
            path = f"{self.group}/FWeiss/hyb_input.{iteration - 1}.{key}"
            try:
                with h5py.File(self.hdf5file, "r") as handle:
                    dataset = handle.get(path)
                    if (isinstance(dataset, h5py.Dataset) and dataset.shape == shape
                            and dataset.attrs.get("beta") == self.dlr.beta
                            and np.array_equal(dataset.attrs.get("equiv"), equiv)):
                        previous = np.asarray(dataset[()], dtype=np.complex128)
                        if not self._broken_hyb_classes(previous, equiv, im_tol):
                            return previous, "hyb_input"
            except (OSError, TypeError, ValueError):
                pass

        path = os.path.join(self.ctqmc_dir, f"impurity_{iteration - 1}_{key}", "hyb.json")
        try:
            with open(path) as stream:
                payload = json.load(stream)
            labels = {str(label) for label in np.unique(equiv[equiv > 0])}
            if not isinstance(payload, dict) or payload.keys() != labels:
                return None, ""
            for channel in payload.values():
                if (float(channel["beta"]) != self.dlr.beta
                        or np.shape(channel["real"]) != (shape[-1],)
                        or np.shape(channel["imag"]) != (shape[-1],)):
                    return None, ""
            with np.errstate(invalid="ignore", over="ignore"):
                previous = self._dynamic_dict_to_array(equiv, self._read_ctqmc_function_dict(payload))
            if not self._broken_hyb_classes(previous, equiv, im_tol):
                return previous, "hyb.json"
        except (OSError, KeyError, TypeError, ValueError, OverflowError):
            pass
        return None, ""

    def _guard_hybridization(self, iteration, equiv):
        key = self.key
        im_tol = self._control_float("SigImpGuardImTol", "sigimp_guard_im_tol", default=1.0e-10)
        raw = self.fweiss._as_dynamic_spin_matrix(self.fweiss.h)
        nfreq = len(self.dlr.MatsubaraFermionUniform())
        shape = (*equiv.shape, self.crystal.ns, nfreq)
        if raw.shape != shape:
            raise ValueError(f"Hybridization shape mismatch for key={key}: {raw.shape} != {shape}")

        with np.errstate(invalid="ignore", over="ignore"):
            payload = self.fweiss._as_hyb_dict(key)
            accepted = self._dynamic_dict_to_array(equiv, self._read_ctqmc_function_dict(payload))
        broken = sorted(set(self._broken_hyb_classes(raw, equiv, im_tol)
                            + self._broken_hyb_classes(accepted, equiv, im_tol)))
        status, source, error = "accepted", "", ""
        if broken:
            status = "fallback"
            if iteration == 1:
                previous, source = np.zeros_like(accepted), "zero"
            else:
                previous, source = self._previous_hyb_input(iteration, equiv, shape, im_tol)
            if previous is None:
                error = "no valid previous solver hybridization"
            else:
                for label, spin in broken:
                    members = equiv == label
                    values = previous[members, spin, :][0]
                    accepted[members, spin, :] = values
                    payload[str(label)]["real"] = values.real.tolist()
                    payload[str(label)]["imag"] = values.imag.tolist()
                diagonal = np.arange(equiv.shape[0])
                if not np.any(accepted[diagonal, diagonal]):
                    error = "all diagonal hybridization channels are zero after fallback"
            if error:
                status = "failed"
            logger.warning(
                "[hyb-guard] key=%s iter=%s classes=%s source=%s %s",
                key, iteration, broken, source or "none", error or "replaced",
            )

        if self.hdf5file is not None and self.group is not None:
            with h5py.File(self.hdf5file, "a") as handle:
                group = IO.Group(handle, self.group, "HybGuard", key, f"metrics.{iteration}")
                group.attrs.update(
                    status=status, broken=",".join(f"{label}/{spin}" for label, spin in broken),
                    fallback_source=source,
                )
        if error:
            raise RuntimeError(f"Hybridization guard for key={key}, iter={iteration}: {error}.")
        return payload, accepted

    def _validate_hybridization_tail(self, iteration, hyb):
        omega = np.asarray(self.dlr.MatsubaraFermionUniform(), dtype=float)
        if hyb.shape[-1] != omega.size:
            raise ValueError(
                "Hybridization/frequency size mismatch: "
                f"{hyb.shape[-1]} != {omega.size}"
            )
        if not np.all(np.isfinite(hyb)):
            raise RuntimeError(
                f"Non-finite hybridization for key={self.key}, "
                f"iter={iteration}."
            )

        c0 = []
        c0_sigma = []
        for channel in hyb.reshape(-1, omega.size):
            coeff, sigma = Fourier.FermionTailCoefficients(
                omega,
                channel,
                tail_points=min(24, omega.size),
                log_spaced=True,
                return_sigma=True,
            )
            c0.append(abs(coeff[0]))
            c0_sigma.append(sigma[0])

        max_c0 = max(c0, default=0.0)
        limit = max(1.0e-4, 10.0 * max(c0_sigma, default=0.0))
        if max_c0 > limit:
            raise RuntimeError(
                "Hybridization has a non-decaying high-frequency constant "
                f"for key={self.key}, iter={iteration}: "
                f"max|c0|={max_c0:.6e} > {limit:.6e}."
            )

    def PreProcessing(self, iter : int, *, bweiss_prepared: bool = False):

        # iter = iter + 1 ### convert index from 0-based to 1-based

        key = self.key
        workdir = f"impurity_{iter}_{key}"
        os.makedirs(workdir, exist_ok=True)
        os.chdir(workdir)
        try:
            Eimp = self.fweiss.e
            equiv = np.asarray(self.projector.equiv[key], dtype=int)
            Eimp_final, ctqmc_mu = self.fweiss.eimp.ToCTQMC(key=key, Eimp=Eimp)
            # Eimp_final = self.fweiss.eimp.ToCTQMC(key=key, Eimp=Eimp)
            Eimp_final = np.array(np.real(Eimp_final), dtype=float)
            # ctqmc_mu = float(np.real(self.fweiss.mu))

            ###########################
            hyb_payload, hyb_input = self._guard_hybridization(iter, equiv)
            self._validate_hybridization_tail(iter, hyb_input)

            logger.info('*** write hyb.json file ***')

            self.fweiss._write_json_pair('hyb', iter, key, hyb_payload)

            ###########################
            ### Write dyn.json file ###
            ###########################
            if self._use_dyn():
                if not bweiss_prepared:
                    logger.info('*** mix dynamic interaction input ***')
                    self.bweiss.Mixing(control=self.control)
                    self.bweiss.Save("bweiss")

                logger.info('*** write dyn.json file ***')
                self.bweiss._write_json_pair('dyn', iter, key, self.bweiss._as_dyn_dict(key))

            ##############################
            ### Write params.json file ###
            ##############################
            if self.crystal.soc is False:
                if self.crystal.ns ==1:
                    params = {}
                    params["hloc"] = {}
                    Eimp_final[np.abs(Eimp_final) < 1.0e-12] = 0.0
                    params["hloc"]['one body'] = Eimp_final.tolist()
                    params["hloc"]["two body"] = self.bweiss.vloc.GetUijklComCTQMC(key).tolist()

                    green_cutoff = self._control_float(
                        "GreenCutoff", "green_cutoff", default=float(self.dlr.cutoff) / 100
                    )
                    susc_cutoff = self._control_float(
                        "SusceptibilityCutoff", "susceptibility_cutoff", default=float(self.dlr.cutoff) / 50
                    )

                    params["partition"]={}

                    params["partition"]["green basis"]= "matsubara"
                    params["partition"]["green bulla"]= True
                    params["partition"]["green matsubara cutoff"] = green_cutoff
                    params["partition"]["occupation susceptibility bulla"]=True
                    params["partition"]["occupation susceptibility direct"]=False
                    params["partition"]["quantum number susceptibility"] = True
                    params["partition"]["susceptibility cutoff"] = susc_cutoff
                    # Measured up to susc_cutoff; EVALSIM fills the rest with the
                    # analytic -M/(nu^2+alpha) tail. Cover both the cutoff and DLR
                    # nodes; Chi truncates the output to the solver uniform grid.
                    spacing = 2 * np.pi / self.dlr.beta
                    required = max(float(np.max(np.abs(self.dlr.nu))), float(np.max(np.abs(self.dlr.omega))))
                    # EVALSIM emits indices 0..nTail-1, so include one more point.
                    dlr_tail = np.nextafter(spacing * (np.ceil(required / spacing) + 1), np.inf)
                    params["partition"]["susceptibility tail"] = max(2 * float(self.dlr.cutoff), dlr_tail)
                    params["partition"]["quantum numbers"]={}
                    tempmat = np.ones(Eimp_final.shape[0])
                    params["partition"]["quantum numbers"]["N"]=tempmat.tolist()
                    for ii in range(len(tempmat)):
                        if ii < Eimp_final.shape[0]//2:
                            tempmat[ii]*= 0.5
                        elif ii >= Eimp_final.shape[0]//2:
                            tempmat[ii]*=-0.5
                    params["partition"]["quantum numbers"]["Sz"]=tempmat.tolist() # make 
                    params["partition"]["probabilities"]={}
                    params["partition"]["probabilities"]=["N","energy","Sz"]#["N","energy","S2","Sz"]
                    params["partition"]["density matrix precise"] = True
                    params["partition"]["print eigenstates"] = True
                    params["partition"]["print density matrix"]= True

                    params["beta"]=self.dlr.beta
                    params["complex"] = False
                    params["mu"]=ctqmc_mu
                    params["hybridisation"]={}

                    params["hybridisation"]["matrix"]=self._ctqmc_matrix_labels(equiv)
                    params["hybridisation"]["functions"]="hyb.json"
                    params["thermalisation time"] = self._control_int(
                        "ThermalisationTime", "thermalisation_time", default=5
                    )  # minutes
                    params["quantum number susceptibility"]=True
                    params["occupation susceptibility bulla"]=True        
                    params["green bulla"]=True       
                    params["density matrix precise"]=False #True 
                    params["measurement time"] = self._control_int(
                        "MeasurementTime", "measurement_time", default=30
                    )  # minutes

                    if self._use_dyn():
                        params["dyn"] = {}
                        params["dyn"]["functions"] = "dyn.json"
                        params["dyn"]["matrix"] = [["1"]]
                        params["dyn"]["quantum numbers"] = [[1] * len(Eimp_final[0])]

                    with open(f'params.{iter}.{key}.json','w') as outfile:
                        json.dump(params,outfile, sort_keys=True, indent=4, separators=(',', ': '))
                    with open('params.json','w') as outfile:
                        json.dump(params,outfile, sort_keys=True, indent=4, separators=(',', ': '))
                    if self.hdf5file is not None and self.group is not None:
                        # Store the level in the spin basis used in params.json.
                        level = Eimp_final - ctqmc_mu * np.eye(Eimp_final.shape[0])
                        with h5py.File(self.hdf5file, "a") as handle:
                            group = IO.Group(handle, self.group, "FWeiss")
                            IO.CreateDataset(group, f"eimp_solver.{iter}.{key}", level)
                            dataset = IO.CreateDataset(group, f"hyb_input.{iter}.{key}", hyb_input)
                            dataset.attrs.update(beta=self.dlr.beta, equiv=equiv)
                elif self.crystal.ns == 2:
                    logger.error("Nspin is not 1")
                    sys.exit()
            elif self.crystal.soc is True:
                logger.error("SOC is not  False, please change SOC")
                sys.exit()
        finally:
            os.chdir(self.ctqmc_dir)
        

        return None
    
    def Run(self, iter : int):

        key = self.key
        workdir = os.path.join(self.ctqmc_dir, f"impurity_{iter}_{key}")
        if not os.path.isdir(workdir):
            raise FileNotFoundError(
                f"CTQMC working directory does not exist: {workdir}"
            )

        os.chdir(workdir)
        try:
            self.RunCTQMC()
            self.RunMeasure()
        finally:
            os.chdir(self.ctqmc_dir)

        return None
    
    def RunCTQMC(self):

        qassemble_path = os.environ.get("QAssemble")
        if qassemble_path is None:
            logger.error("QAssemble environment variable is not set.")
            sys.exit()

        ctqmc_path = os.path.join(os.path.expanduser(qassemble_path), "CTQMC", "bin", "CTQMC")
        ranks = self._control_int('CTQMCMPIRanks', default=64)
        run_cmd = f"mpirun -np {ranks} {ctqmc_path} params"
        logger.info("Running CTQMC with %d MPI ranks", ranks)

        with open('./ctqmc.out', 'w') as logfile, open('./ctqmc.err', 'w') as errfile:
            ret = subprocess.call(run_cmd, stdout=logfile, stderr=errfile, shell=True)
            if ret != 0:
                logger.error("Error in CTQMC. Check ctqmc.err for error message.")
                sys.exit(ret)
        
        return None
    
    def RunMeasure(self):
        
        qassemble_path = os.environ.get("QAssemble")
        if qassemble_path is None:
            logger.error("QAssemble environment variable is not set.")
            sys.exit()

        evalsim_path = os.path.join(os.path.expanduser(qassemble_path), "CTQMC", "bin", "EVALSIM")
        ranks = self._control_int('MeasureMPIRanks', default=64)
        run_cmd = f"mpirun -np {ranks} {evalsim_path} params"
        logger.info("Running EVALSIM with %d MPI ranks", ranks)

        with open('./evalsim.out', 'w') as logfile, open('./evalsim.err', 'w') as errfile :
            ret = subprocess.call(run_cmd, stdout=logfile, stderr=errfile, shell=True)
            if ret != 0:
                logger.error("Error in EVALSIM. Check evalsim.err for error message.")
                sys.exit()

        return None
    
    def _mix_pimp(self, iter):
        seed = None
        if iter == 1 and self.control.get("method") == "gw+edmft":
            if self.control.get("GWEDMFTInitialBWeiss", "pdc") != "pdc":
                seed = np.zeros_like(self.pimp.f)
            elif self._control_bool("GWEDMFTConsistentSeed", "gwedmft_consistent_seed"):
                seed = self.bweiss.p
        if seed is None:
            self.pimp.Mixing()
            return

        value = self.pimp.f
        if seed.shape != value.shape or seed.dtype != value.dtype:
            raise ValueError(
                "PImp seed shape/dtype mismatch: "
                f"got {seed.shape}/{seed.dtype}, expected {value.shape}/{value.dtype}"
            )
        nodes = self.pimp.dlr.nu
        if seed.shape[-1] != len(nodes) or not np.array_equal(self.bweiss.dlr.nu, nodes):
            raise ValueError("PImp seed DLR nodes do not match PImp.f")

        self.pimp.Mixing(seed=seed)
        self.pimp.Save(f"pimp.0.{self.key}", obj=seed, scf=False)

    def PostProcessing(self, iter): 

        key = self.key
        workdir = os.path.join(self.ctqmc_dir, f"impurity_{iter}_{key}")
        if not os.path.isdir(workdir):
            raise FileNotFoundError(
                f"CTQMC working directory does not exist: {workdir}"
            )

        os.chdir(workdir)
        try:
            equiv = np.asarray(self.projector.equiv[key], dtype=int)
            logger.info("*****************************")
            logger.info("Impurity Postprocessing Strat")
            logger.info("*****************************")
            logger.info(f'key : {key}')
            fileobs='./params.obs.json'
            filemeas='./params.meas.json'
            
            obsjson = json.load(open(fileobs))
            obsjson = obsjson['partition']

            histo_temp=obsjson["expansion histogram"]
        
            histo=np.zeros((np.shape(histo_temp)[0], 2))
            histo[:,0]=np.arange(np.shape(histo_temp)[0])
            histo[:,1]=histo_temp

            nn=obsjson["scalar"]["N"]       
            ctqmc_sign=obsjson["sign"]
        
            # histogram
            firstmoment=sum(histo[:,0]*histo[:,1])/sum(histo[:,1])
            secondmoment=sum((histo[:,0]-firstmoment)**2*histo[:,1])/sum(histo[:,1])

            logger.info(f'first moment {firstmoment}')
            logger.info(f'second moment {secondmoment}')

            self.gimp = GImp(
                crystal=self.crystal,
                dlr=self.dlr,
                projector=self.projector,
                key=key,
                green=obsjson["green"],
                hdf5file=self.hdf5file,
                group=self.group,
                iteration=iter,
            )

            sigma_input = obsjson["self-energy"]
            sigma_grid = self._dynamic_dict_to_array(
                equiv, self._read_ctqmc_function_dict(sigma_input)
            )
            # Smooth before the causality guard, as FullGWEDMFT does
            # (impurity_postprocessing -> write_sctqmc).
            sigma_grid = self._smooth_sigma_grid(sigma_grid)
            err_grid = self._read_sigma_error_grid(equiv)
            guard_diag = self._evaluate_sigimp_guard(
                iter, sigma_grid, err_grid=err_grid
            )
            if guard_diag["broken"]:
                self._replace_broken_sigma(iter, sigma_input, sigma_grid, guard_diag)
            sigma_input = self._sigma_array_to_ctqmc_dict(equiv, sigma_input, sigma_grid)
            vloc, sighimp_vloc_source = self._resolve_sighimp_vloc(key)
            guard_diag["sighimp_vloc_source"] = sighimp_vloc_source

            self.sighimp = SigHImp(
                crystal=self.crystal,
                projector=self.projector,
                key=key,
                occ=self.gimp.occ,
                vloc=vloc,
                control=self.control,
                hdf5file=self.hdf5file,
                group=self.group,
                iteration=iter,
            )
            # Local methods split the solver moment with raw H before mixing F.
            if self.control.get("method") not in ("dmft", "edmft"):
                self.sighimp.Mixing()
            fock_inputs = {}
            if self.control.get("method") == "gw+edmft":
                fock_inputs = {
                    "occ": self.gimp.occ,
                    "vloc": self.bweiss.vloc.vproj[key],
                }
            self.sigfimp = SigFImp(
                crystal=self.crystal,
                projector=self.projector,
                key=key,
                sigma=sigma_input,
                sigh=self.sighimp,
                control=self.control,
                hdf5file=self.hdf5file,
                group=self.group,
                iteration=iter,
                **fock_inputs,
            )
            self.sigfimp.Mixing()
            self.sigimp = SigCImp(
                crystal=self.crystal,
                dlr=self.dlr,
                projector=self.projector,
                key=key,
                sigma=sigma_input,
                control=self.control,
                hdf5file=self.hdf5file,
                group=self.group,
                iteration=iter,
            )
            self.sigimp.Save("sigimp_input", obj=sigma_grid - self.sigimp.hf[..., np.newaxis])
            self.sigimp.Mixing()
            self._write_sigimp_guard_diagnostics(iter, guard_diag)

            if self._use_dyn():
                causal_projection = self._control_bool(
                    "BosonCausalProjection", "boson_causal_projection", default=True
                )
                self.chi = Chi(
                    crystal=self.crystal,
                    dlr=self.dlr,
                    projector=self.projector,
                    key=key,
                    partition=obsjson,
                    hdf5file=self.hdf5file,
                    group=self.group,
                    iteration=iter,
                    equiv_average=self._control_bool(
                        "ChiEquivAverage", "chi_equiv_average", default=False
                    ),
                    causal_projection=causal_projection,
                )
                self.pimp = PImp(
                    crystal=self.crystal,
                    dlr=self.dlr,
                    projector=self.projector,
                    key=key,
                    chi=self.chi,
                    utilde=self.bweiss.f_to_solver_uniform,
                    control=self.control,
                    hdf5file=self.hdf5file,
                    group=self.group,
                    iteration=iter,
                    causal_projection=causal_projection,
                )
                self._mix_pimp(iter)
                self.wimp = WImp(
                    crystal=self.crystal,
                    dlr=self.dlr,
                    projector=self.projector,
                    key=key,
                    utilde=self.bweiss.f_to_solver,
                    polarization=self.pimp.f,
                    hdf5file=self.hdf5file,
                    group=self.group,
                    iteration=iter,
                )

            params = json.load(open('./params.json'))
            cutoff = params["partition"]["green matsubara cutoff"]

            # susceptibility = self.read_susceptibility_LocDyn(equiv, obsjson, key=key)
            self.diagnostics = {
                "sign":     float(ctqmc_sign) if np.isscalar(ctqmc_sign) else float(np.mean(ctqmc_sign)),
                "nimp":     float(nn) if np.isscalar(nn) else float(np.sum(nn)),
                "histo":    histo,
                "histo_m1": float(firstmoment),
                "histo_m2": float(secondmoment),
                "sigimp_guard_used_fallback": float(bool(guard_diag["used_fallback"])),
                "sigimp_guard_failed": float(guard_diag["guard_status"] == "failed"),
                "sigimp_raw_roughness": float(guard_diag["raw_roughness"]),
                "sigimp_err_mean": float(guard_diag["err_mean"]),
                "sigimp_err_max": float(guard_diag["err_max"]),
                "sigimp_max_positive_imag": float(guard_diag["max_positive_imag"]),
            }
            logger.info("******************************")
            logger.info("Impurity Postprocessing Finish")
            logger.info("******************************")
        finally:
            os.chdir(self.work_dir)

        self._finalize_outputs(iter)

        return None

    def _finalize_outputs(self, iter : int):

        for attr, fn in (
            ('gimp', 'gimp'),
            ('sighimp', 'sighimp'),
            ('sigfimp', 'sigfimp'),
            ('sigimp', 'sigimp'),
            ('chi', 'chi'),
            ('pimp', 'pimp'),
            ('wimp', 'wimp'),
        ):
            obj = getattr(self, attr, None)
            if obj is not None and hasattr(obj, 'Save'):
                obj.Save(fn)

        return None
