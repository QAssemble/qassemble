import copy
import json
import logging
import os
import numpy as np
import matplotlib.pyplot as plt
import gc
import h5py
from .Crystal import Crystal
# from .FTGrid import FTGrid
from .utility.DLR import DLR
from .utility.Convergence import Convergence
from .utility.HDF5 import IO
from .utility.Mixing import Mixing
from .FLatDyn import *
from .FLatStc import *
from .FLocDyn import *
from .FLocStc import *
from .FLocStc import _local_fock
from .BLatDyn import *
from .BLatStc import *
from .BLocDyn import *
from .BLocStc import *
from .Projector import Projector
from .Method import HF, HFLoc, GW, GWLoc, ImpurityAction

logger = logging.getLogger("QAssemble")

class CorrelationFunction(object):

    def __init__(self, control : dict):

        self.control = control
        self.c = control["run"]["cw"]

        # Resolve the HDF5 path once, against the launch directory, so every
        # later consumer agrees on it (see the hdf5path property).
        self.hdf5path = os.path.abspath(control["run"]["fn"] + '.h5')

        self.green = None
        self.niham = None
        self.greenbare = None
        self.sigmah = None
        self.sigmaf = None
        self.sigmagwc = None
        self.sigh = None
        self.sigf = None
        self.siggwc = None
        self.ham = None
        self.occ = None
        self.vbare = None
        self.pol = None
        self.w = None
        cry = control['crystal']
        ft = control['ft']
        self.crystal = Crystal(cry=cry)
        self.dlr = DLR(ft)
        method = control["run"].get("method")
        if method in ("dmft", "edmft"):
            self._check_local_restart_basis(method)

        
        onebody = control["ham"].get("onebody")

        self.niham = H0(crystal=self.crystal, onebody=onebody, hdf5file=self.hdf5path, group='init')

        self.vbare = V(crystal=self.crystal, twobody=control['ham'].get('twobody'), hdf5file=self.hdf5path, group='init')

        self.greenbare = G0(crystal=self.crystal, dlr=self.dlr, hamtb=self.niham.k, hdf5file=self.hdf5path, group='init')

        # Inject a method-appropriate default HDF5 group for the
        # Convergence mirror BEFORE constructing Convergence (Convergence
        # caches the value in _init_common). User-supplied
        # control['run']['convergence_hdf5_group'] always wins via setdefault.
        _HDF5_GROUP_BY_METHOD = {
            "hf":       "hf/convergence",
            "gw":       "gw/convergence",
            "dmft":     "impurity_solver/convergence",
            "edmft":    "impurity_solver/convergence",
            "gw+edmft": "impurity_solver/convergence",
        }
        _method = control["run"].get("method")
        if _method == "hf" and control["run"].get("mode") == "Restart":
            _default_group = "hf_restart/convergence"
        else:
            _default_group = _HDF5_GROUP_BY_METHOD.get(_method)
        if _default_group is not None:
            control["run"].setdefault("convergence_hdf5_group", _default_group)

        self.conv = Convergence(control)


    @property
    def hdf5path(self) -> str:
        """Absolute path to the run's HDF5 file.

        Must be absolute: CTQMC.PostProcessing calls the impurity objects'
        .Mixing() while os.chdir'd into ctqmc/impurity_<iter>_<key>, and a bare
        relative 'glob.h5' resolves to a brand-new file inside each of those
        per-iteration directories.  IO.MixComponent then never finds a stored
        history and returns its input unmixed on every iteration, disabling
        mixing entirely no matter what Mix is set to.

        Resolved lazily from ``control`` so the value is correct even when the
        object was built without running __init__.
        """
        cached = self.__dict__.get("_hdf5path")
        if cached is not None:
            return cached
        return os.path.abspath(self.control["run"]["fn"] + '.h5')

    @hdf5path.setter
    def hdf5path(self, value) -> None:
        self.__dict__["_hdf5path"] = None if value is None else os.path.abspath(value)

    def _mu_search_kwargs(self, mu_reference=None):
        run = self.control["run"]
        return {
            "mu_reference": mu_reference,
            "mu_search_mode": run.get("mu_search_mode", "reference_nearest"),
            "mu_search_ecut": run.get("mu_search_ecut", 10.0),
            "mu_search_scan_points": run.get("mu_search_scan_points", 41),
            "mu_search_max_iter": run.get("mu_search_max_iter", 1000),
            "mu_search_density_tol": run.get("mu_search_density_tol", 1.0e-7),
        }

    def TightBinding(self):

        # file = h5py.File(fn+'.h5','w')
        # tb = file.create_group('tb')

        group = 'tb'
        errmessage = "missing input for tight binding calculation"
        hdf5file = self.hdf5path
        # niham = NIHamiltonian(crystal=self.cry,hoppinglist=hoppinglist,onsitelist=onsitelist,hdf5file=tb)
        niham = self.niham
        # file.close()

        return niham

    def HartreeFock(self):

        errmessage = "missing input for HF calculation"

        itermax = self.control["run"]["nscf"]
        mix = self.control["run"]["mix"]
        hdf5file = self.hdf5path
        mode = self.control["run"]["mode"]
        group = 'hf'
        mixing_method = self.control["run"]["mixing_method"]
        npulay = int(self.control["run"]["npulay"])

        if (mode == 'FromScratch'):
            
            niham = self.niham
            vbare = self.vbare
            

        elif (mode == 'Restart'):
            group = group + '_restart'
            niham = self.niham
            vbare = self.vbare

        onebody = self.control["ham"].get("onebody")
        # twobody = self.control["ham"].get("twobody")

        self.conv.Start()
        diag_prev_by_key = None

        for iter in range(1, itermax+1):
            if iter==1:
                # onsite_temp = None
                # if self.crystal.ns == 2:
                #     onsite_temp = {}
                #     for js in range(self.crystal.ns):
                #         onsite_temp[js] = {}
                #         for iorb in range(len(self.crystal.find)):
                #             ii, m1 = self.crystal.FAtomOrb(iorb)
                #             if js == 0:
                #                 onsite_temp[js][(ii,m1)] = 1.0
                #             else:
                #                 onsite_temp[js][(ii,m1)] = -1.0 
                if mode == "FromScratch":
                    niham_temp = H0(self.crystal,onebody=onebody, hdf5file=hdf5file,group='test_hf')
                    hold = H(crystal=self.crystal,ham=niham_temp.k,beta=self.dlr.beta,hdf5file=hdf5file,group=group)
                elif mode == "Restart":
                    niham_temp = H0(self.crystal,onebody=onebody, hdf5file=None,group='test_hf')
                    glob = h5py.File(hdf5file,'r')
                    hf = glob['hf']
                    hk = hf['Hamiltonian']['hk'][:]
                    glob.close()
                    hold = H(crystal=self.crystal,ham=hk,beta=self.dlr.beta,hdf5file=hdf5file,group=group)
                    
                    
                self.conv.seed_prev("F", hold.k, kind="array")
                self.conv.seed_prev("mu", float(hold.mu), kind="scalar")

            logger.debug(hold.occ)
            sigmah = SigH(crystal=self.crystal,occ=hold.occ,vbare=vbare.k,hdf5file=hdf5file,group=group,iteration=iter)
            sigmaf = SigF(crystal=self.crystal,occr=hold.occr,vbare=vbare.r,hdf5file=hdf5file,group=group,iteration=iter)
            sigmah.Mixing(mix=mix, method=mixing_method, npulay=npulay)
            sigmaf.Mixing(mix=mix, method=mixing_method, npulay=npulay)
            if (iter % 50 == 0):
                sigmah.Save('sigh')
                sigmaf.Save('sigf')
            hnew = H(crystal=self.crystal,ham=niham.k,beta=self.dlr.beta,sigmah=sigmah.k,sigmaf=sigmaf.k,hdf5file=hdf5file,group=group,iteration=iter)
            # hnew = Hamiltonian(crystal=self.crystal,ham=niham.k,beta=self.ft.beta,sigmah=None,sigmaf=sigmaf,hdf5file=fn,group=group)
            if (iter % 50 == 0):
                hnew.Save('hk')

            self.conv.StartIter(iter)
            self.conv.CheckSelf("F", value=hnew.k, kind="array")
            self.conv.CheckSelf("mu", value=float(hnew.mu), kind="scalar")
            self.conv.RecordDiagnostics({})
            converged, info = self.conv.Commit(iter, will_continue=(iter < itermax))
            fcheck = info["self"]["F"]["abs"]
            logger.info(f"iteration : {iter}\ncriteria : {fcheck}\nchemical potential : {hnew.mu}")
            if converged:
                logger.info(f"Self-consistency is achived with {iter}-th")
                self.ham=hnew
                self.sigmaf = sigmaf
                self.sigmah = sigmah
                hnew.Save('hk', scf=False)
                sigmah.Save('sigh', scf=False)
                sigmaf.Save('sigf', scf=False)
                del hnew, sigmah, sigmaf, hold
                # del hnew, sigmaf, hold
                gc.collect()
                break
            elif(iter==itermax):
                logger.warning(f"Notice: Broadening schemes will be turned off from the {iter}-th iteration.")
                self.ham=hnew
                self.sigmaf = sigmaf
                self.sigmah = sigmah
                hnew.Save('hk', scf=False)
                sigmah.Save('sigh', scf=False)
                sigmaf.Save('sigf', scf=False)
                del hnew, sigmah, sigmaf, hold
                # del hnew, sigmaf, hold
                gc.collect()
            else:
                # hnew.OccMixing(iter=iter, mix=mix, occkb = hnew.occk, occkm=hold.occk)
                hold=hnew
                del sigmaf,sigmah,hnew
                # del sigmaf,hnew
                gc.collect()


    def GWApproximation(self):
        itermax = self.control["run"]["nscf"]
        mix = self.control["run"]["mix"]
        hdf5file = self.hdf5path
        group = 'gw'
        mixing_method = self.control["run"]["mixing_method"]
        npulay = int(self.control["run"]["npulay"])

        gbare = self.greenbare
        vbare = self.vbare

        self.conv.Start()

        g = G(
            crystal=self.crystal,
            dlr=self.dlr,
            greenbare=gbare.kf,
            hdf5file=hdf5file,
            group=group,
            **self._mu_search_kwargs(),
        )
        self.conv.seed_prev("F", g.kf, kind="array")
        self.conv.seed_prev("mu", float(g.mu), kind="scalar")
        g.Save('gkf_ini', False)

        pol_zero = np.zeros(vbare.k.shape + (len(self.dlr.nu),), dtype=np.complex128, order="F")
        w = W(crystal=self.crystal, dlr=self.dlr, pol=pol_zero, vbare=vbare, c=self.c, hdf5file=hdf5file, group=group)
        self.conv.seed_prev("B", np.zeros_like(w.kf), kind="array")
        w.Save('wkf_ini', False)
            
        

        for iter in range(1, itermax + 1):
            
            
            hf_method = HF(
                occ=g.occ,
                occr=g.occr,
                v=vbare,
                hdf5file=hdf5file,
                group=group,
                iteration=iter,
                mix=mix,
                mixing_method=mixing_method,
                npulay=npulay,
            )
            sigh, sigf = hf_method()

            gw_method = GW(
                g=g,
                w=w,
                hdf5file=hdf5file,
                group=group,
                iteration=iter,
                mix=mix,
                mixing_method=mixing_method,
                npulay=npulay,
            )
            siggwc, pol = gw_method()
            pol.Save('pkf')

            wnew = W(crystal=self.crystal, dlr=self.dlr, pol=pol.kf, vbare=vbare, c=self.c, hdf5file=hdf5file, group=group, iteration=iter)
            wnew.Save('wkf')

            siggwc.Save('siggwckf')

            gnew = G(
                self.crystal,
                self.dlr,
                gbare.kf,
                sigh.k,
                sigf.k,
                siggwc.kf,
                hdf5file=hdf5file,
                group=group,
                iteration=iter,
                **self._mu_search_kwargs(mu_reference=g.mu),
            )
            gnew.Save('gkf')

            self.conv.StartIter(iter, ready_after=npulay)
            self.conv.CheckSelf("F", value=gnew.kf, kind="array")
            self.conv.CheckSelf("B", value=wnew.kf, kind="array")
            self.conv.CheckSelf("mu", value=float(gnew.mu), kind="scalar")
            self.conv.RecordDiagnostics({})
            converged, _ = self.conv.Commit(iter, will_continue=(iter < itermax))

            if converged or iter == itermax:
                if converged:
                    logger.info(f"Self-consistency is achieved at iter {iter}")
                else:
                    logger.warning(f"GW reached max iter {itermax} without convergence")
                self.green = gnew
                self.pol = pol
                self.w = wnew
                self.siggwc = siggwc
                self.sigf = sigf
                self.sigh = sigh
                gnew.Save('gkf', scf=False)
                sigh.Save('sigh', scf=False)
                sigf.Save('sigf', scf=False)
                siggwc.Save('siggwckf', scf=False)
                pol.Save('pkf', scf=False)
                wnew.Save('wkf', scf=False)
                break
            else:
                g = gnew
                w = wnew

                del gnew, sigh, sigf, siggwc, pol, wnew
                gc.collect()

    def DMFT(self):

        errmessage = "missing input for DMFT calculation"

        itermax = self.control["run"]["nscf"]
        hdf5file = self.hdf5path
        group = 'dmft'
        # self.control["run"]["method"]

        config = self.control.get("impurity", self.control.get("dmft", {}))
        impdict = config.get("impdict", config.get("ImpDict"))
        equiv = config.get("equiv", config.get("Equiv"))

        if impdict is None:
            raise KeyError("DMFT requires control['impurity']['impdict']")
        if equiv is None:
            raise KeyError("DMFT requires control['impurity']['equiv']")

        projector = Projector(basisindex=self.crystal._basis_index,impdict=copy.deepcopy(impdict),equiv=copy.deepcopy(equiv),)
        problem_keys = list(projector.fprojector.keys())
        self.vbare.vloc.projector=projector
        resume = self._local_resume_iteration(group, problem_keys, itermax)
        
        prev_sigc = None

        green = G(
            crystal=self.crystal,
            dlr=self.dlr,
            greenbare=self.greenbare.kf,
            hdf5file=hdf5file,
            group=group,
            **self._mu_search_kwargs(),
        )
        if resume:
            self._restore_green(green, group, resume, exact=True)
            prev_sigc = self._restore_local_sigc(group, resume, projector)
        else:
            green.Save('gkf_ini', scf=False)

        run = self.control["run"]
        mix = run["mix"]
        min_iter = self.conv.min_iter

        logger.info(
            "[DMFT] mix=%s, mix_sigma=%s, mix_p=%s, mix_u=%s, min_iter=%s",
            mix, run.get("mix_sigma", mix), run.get("mix_p", mix),
            run.get("mix_u", mix), min_iter,
        )

        if itermax <= min_iter:
            logger.warning(f"nscf={itermax} <= min_iter={min_iter}; delta convergence "
                           f"cannot trigger break. Loop will run to max_iter.")

        diag_prev_by_key = self._start_local_convergence(group, problem_keys, resume)

        for iter in range(resume + 1, itermax+1):
            sigc = SigC(crystal=self.crystal, dlr=self.dlr)

            gcheck = 0.0
            
            diag_by_key = {}        # captured immediately inside the per-key loop

            for key in problem_keys:
                gloc = GLoc(crystal=self.crystal,dlr=self.dlr,projector=projector,green=green.kf,key=key,hdf5file=hdf5file,group=group,iteration=iter-1,scf=True)

                bweiss = BWeiss(
                    crystal=self.crystal,
                    dlr=self.dlr,
                    projector=projector,
                    key=key,
                    vloc=self.vbare.vloc,
                    w=None,
                    p=None,
                    hdf5file=hdf5file,
                    group=group,
                    iteration=iter,
                    causal_projection=self.control["run"].get("BosonCausalProjection", True),
                )
                bweiss.Save('bweiss')
                fweiss, dc_h = self._local_fweiss(
                    group, iter, key, projector, green.mu, gloc, bweiss, prev_sigc
                )

                impurity_method = ImpurityAction(
                    fweiss=fweiss,
                    bweiss=bweiss,
                    key=key,
                    control=self.control["run"],
                    hdf5file=hdf5file,
                    group=group,
                    iteration=iter,
                )
                impurity_result = impurity_method()

                # ---- CTQMC output guard (F12): explicit failure if PostProcessing
                #      produced no sigma/Green's function for this key. ----
                for _attr in ("gimp", "sighimp", "sigfimp", "sigimp"):
                    if getattr(impurity_result, _attr, None) is None:
                        raise RuntimeError(
                            f"CTQMC produced no {_attr} for key={key}, iter={iter}. "
                            f"Inspect params.obs.json or solver stderr."
                        )

                sigfimp = impurity_result.sigfimp
                sigimp = impurity_result.sigimp

                sigc.ImpEmbedding(
                    sigimp=sigimp.f,
                    sighimp=dc_h.hloc,  # DMFT uses bare U for both H_latt and H_ref.
                    sigfimp=sigfimp.s,
                    projector=projector,
                    key=key,
                )
                self._save_local_hartree_residuals(group, iter, key, gloc, dc_h, impurity_result)
                diag_by_key[key] = dict(impurity_result.diagnostics)

            sigc.sigh = self._mix_local_hartree(group, iter, sigc.sigh)
            sigc()
            with h5py.File(hdf5file, "a") as handle:
                IO.CreateDataset(IO.Group(handle, group, "SigH"), f"sigh_mixed.k.{iter}", sigc.sigh)

            green_next = G(
                crystal=self.crystal,
                dlr=self.dlr,
                greenbare=self.greenbare.kf,
                sigmagwc=sigc.kf,
                hdf5file=hdf5file,
                group=group,
                iteration=iter,
                **self._mu_search_kwargs(mu_reference=green.mu),
            )

            # ---- mu NaN guard (F10): catch corrupted chemical potential
            #      before it propagates into the next iter's G. ----
            if not np.isfinite(green_next.mu):
                raise RuntimeError(
                    f"iter {iter}: mu solver produced non-finite mu={green_next.mu}. "
                    f"Likely cause: Sigma corruption (NaN/Inf) or bisection failure."
                )

            green_next.Save('gkf')
            self._mark_local_complete(group, iter)

            converged = False
            gcheck = float("nan")
            dG_iter = float("nan")
            dmu = float("nan")
            if iter > 1:
                completed_iter = iter - 1
                self.conv.StartIter(completed_iter)
                self.conv.CheckSelfHDF5(
                    name="GLoc",
                    group=group,
                    subgroup="GLoc",
                    current=f"gloc.{completed_iter}",
                    previous=f"gloc.{completed_iter - 1}",
                    keys=problem_keys,
                )
                self.conv.CheckSelf('mu', value=float(green.mu), kind='scalar')
                self.conv.CheckCrossHDF5(
                    name_a = "GLoc",
                    name_b="GImp",
                    group=group,
                    subgroup_a="GLoc",
                    subgroup_b="GImp",
                    stem_a=f"gloc.{completed_iter}",
                    stem_b=f"gimp.{completed_iter}",
                    keys=problem_keys,
                )
                self._check_local_hartree_residuals(group, completed_iter, problem_keys)
                self.conv.RecordDiagnostics(diag_prev_by_key)
                converged, info = self.conv.Commit(
                    completed_iter,
                    will_continue=(iter < itermax),
                )

                gcheck = info['cross']['GLoc-GImp']['abs']
                dG_iter = info['self']['GLoc']['abs']
                dmu = info['self']['mu']['abs']

                logger.info(
                    f"iteration : {completed_iter} | gcheck={gcheck:.3e} | "
                    f"dG={dG_iter:.3e}/dmu={dmu:.3e} | "
                    f"μ={green.mu}"
                )
            else:
                logger.info("iteration : 1 | convergence skipped")

            if converged:
                logger.info(
                    f"DMFT self-consistency achieved at iter {completed_iter}"
                )
                break
            elif iter == itermax:
                logger.info(
                    f"DMFT max iter {itermax} reached; "
                    f"gcheck={gcheck:.3e}, dG={dG_iter:.3e}, "
                    f"dmu={dmu:.3e}"
                )
            else:
                prev_sigc = sigc
                green = green_next
                diag_prev_by_key = diag_by_key

            gc.collect()

    def EDMFT(self):

        errmessage = "missing input for EDMFT calculation"

        itermax = self.control["run"]["nscf"]
        hdf5file = self.hdf5path
        group = 'edmft'

        config = self.control.get("impurity", self.control.get("edmft", {}))
        impdict = config.get("impdict", config.get("ImpDict"))
        equiv = config.get("equiv", config.get("Equiv"))

        if impdict is None:
            raise KeyError("EDMFT requires control['impurity']['impdict']")
        if equiv is None:
            raise KeyError("EDMFT requires control['impurity']['equiv']")

        projector = Projector(
            basisindex=self.crystal._basis_index,
            impdict=copy.deepcopy(impdict),
            equiv=copy.deepcopy(equiv),
        )
        problem_keys = list(projector.fprojector.keys())
        if len(problem_keys) != 1:
            raise ValueError("EDMFT currently supports exactly one impurity problem")
        impurity_key = problem_keys[0]
        self.vbare.vloc.projector = projector
        if hasattr(self.vbare.vloc, "BuildProjection"):
            self.vbare.vloc.BuildProjection(projector)
        resume = self._local_resume_iteration(group, problem_keys, itermax)

        prev_sigc = None

        green = G(
            crystal=self.crystal,
            dlr=self.dlr,
            greenbare=self.greenbare.kf,
            hdf5file=hdf5file,
            group=group,
            **self._mu_search_kwargs(),
        )
        if resume:
            self._restore_green(green, group, resume, exact=True)
            prev_sigc = self._restore_local_sigc(group, resume, projector)
            with h5py.File(hdf5file, "r") as handle:
                pimp = np.asfortranarray(handle[f"{group}/PImp/pimp.{resume}.{impurity_key}"][()])
        else:
            green.Save('gkf_ini', scf=False)

        run = self.control["run"]
        mix = run["mix"]
        min_iter = self.conv.min_iter

        logger.info(
            "[EDMFT] mix=%s, mix_sigma=%s, mix_p=%s, mix_u=%s, min_iter=%s",
            mix, run.get("mix_sigma", mix), run.get("mix_p", mix),
            run.get("mix_u", mix), min_iter,
        )

        if itermax <= min_iter:
            logger.warning(
                f"nscf={itermax} <= min_iter={min_iter}; delta convergence "
                f"cannot trigger break. Loop will run to max_iter."
            )

        diag_prev_by_key = self._start_local_convergence(group, problem_keys, resume)

        # Bare bosonic lattice state used only to construct the first
        # impurity bath.  Subsequent W updates are made next to green_next.
        wlat = W(
            crystal=self.crystal,
            dlr=self.dlr,
            pol=None,
            vbare=self.vbare,
            c=self.c,
            hdf5file=hdf5file,
            group=group,
            iteration=0,
        )
        if resume:
            self._restore_wlat(wlat, group, resume)
            if resume == itermax:
                self.green, self.sigc, self.w = green, prev_sigc, wlat
                return
        else:
            wlat.Save('wkf')
        if self.control["run"].get("mode") in ("Auto", "Restart"):
            self._rewind_edmft_cache(resume, impurity_key)

        for iter in range(resume + 1, itermax + 1):
            hf_result = HF(
                occ=green.occ, occr=green.occr, v=self.vbare,
                hdf5file=hdf5file, group=group, iteration=iter,
            )()
            hf_result.sigh.k = self._mix_local_hartree(group, iter, hf_result.sigh.k)
            hf_result.sigf.Mixing(
                mix=mix, method=self.control["run"]["mixing_method"],
                npulay=self.control["run"]["npulay"],
            )
            sigc = SigC(crystal=self.crystal, dlr=self.dlr, sigh=hf_result.sigh.k)
            diag_by_key = {}

            for key in problem_keys:
                gloc = GLoc(
                    crystal=self.crystal,
                    dlr=self.dlr,
                    projector=projector,
                    green=green.kf,
                    key=key,
                    hdf5file=hdf5file,
                    group=group,
                    iteration=iter - 1,
                    scf=True,
                )
                wloc = WLoc(
                    crystal=self.crystal,
                    dlr=self.dlr,
                    projector=projector,
                    key=key,
                    wlat=wlat.kf,
                    vloc=self.vbare.vloc.vproj[key],
                    hdf5file=hdf5file,
                    group=group,
                    iteration=iter - 1,
                )
                wloc.Save('wloc')

                bweiss = BWeiss(
                    crystal=self.crystal,
                    dlr=self.dlr,
                    projector=projector,
                    key=key,
                    vloc=self.vbare.vloc,
                    w=wloc,
                    p=None if iter == 1 else pimp,
                    hdf5file=hdf5file,
                    group=group,
                    iteration=iter,
                    causal_projection=self.control["run"].get("BosonCausalProjection", True),
                )
                bweiss.Mixing(control=self.control["run"])
                bweiss.Save('bweiss')
                fweiss, dc_h = self._local_fweiss(
                    group, iter, key, projector, green.mu, gloc, bweiss, prev_sigc
                )

                impurity_method = ImpurityAction(
                    fweiss=fweiss,
                    bweiss=bweiss,
                    bweiss_prepared=True,
                    key=key,
                    control=self.control["run"],
                    hdf5file=hdf5file,
                    group=group,
                    iteration=iter,
                )
                impurity_result = impurity_method()

                for _attr in ("gimp", "sighimp", "sigfimp", "sigimp", "chi", "pimp", "wimp"):
                    if getattr(impurity_result, _attr, None) is None:
                        raise RuntimeError(
                            f"CTQMC produced no {_attr} for key={key}, iter={iter}. "
                            f"EDMFT requires dynamic impurity susceptibility output. "
                            f"Inspect params.obs.json, dyn.json, or solver stderr."
                        )

                sigfimp = impurity_result.sigfimp
                sigimp = impurity_result.sigimp

                sigc.ImpEmbedding(
                    sigimp=sigimp.f,
                    sigfimp=sigfimp.s,
                    projector=projector,
                    key=key,
                )
                self._save_local_hartree_residuals(group, iter, key, gloc, dc_h, impurity_result)
                pimp_new = impurity_result.pimp
                diag_by_key[key] = dict(impurity_result.diagnostics)

            sigc()
            hf_result.sigh.Save("sigh_mixed.k")
            hf_result.sigf.Save("sigf_mixed.k")  # Checkpoint only, never embedded.

            green_next = G(
                crystal=self.crystal,
                dlr=self.dlr,
                greenbare=self.greenbare.kf,
                sigmagwc=sigc.kf,
                hdf5file=hdf5file,
                group=group,
                iteration=iter,
                **self._mu_search_kwargs(mu_reference=green.mu),
            )

            if not np.isfinite(green_next.mu):
                raise RuntimeError(
                    f"iter {iter}: mu solver produced non-finite mu={green_next.mu}. "
                    f"Likely cause: Sigma corruption (NaN/Inf) or bisection failure."
                )

            green_next.Save('gkf')

            polc = PolC(crystal=self.crystal, dlr=self.dlr)
            polc.ImpEmbedding(pimp_new, projector, impurity_key)
            polc()
            wlat_next = W(
                crystal=self.crystal,
                dlr=self.dlr,
                pol=polc.kf,
                vbare=self.vbare,
                c=self.c,
                hdf5file=hdf5file,
                group=group,
                iteration=iter,
            )
            self._save_edmft_pimp_cache(iter, impurity_key)
            wlat_next.Save('wkf')
            self._mark_local_complete(group, iter)

            converged = False
            gcheck = float("nan")
            dG_iter = float("nan")
            dmu = float("nan")
            dW_iter = float("nan")
            if iter > 1:
                completed_iter = iter - 1
                self.conv.StartIter(completed_iter)
                self.conv.CheckSelfHDF5(
                    name="GLoc",
                    group=group,
                    subgroup="GLoc",
                    current=f"gloc.{completed_iter}",
                    previous=f"gloc.{completed_iter - 1}",
                    keys=problem_keys,
                )
                if iter > 2:
                    self.conv.CheckSelfHDF5(
                        name="PImp",
                        group=group,
                        subgroup="PImp",
                        current=f"pimp.{completed_iter}",
                        previous=f"pimp.{completed_iter - 1}",
                        keys=problem_keys,
                    )
                self.conv.CheckSelfHDF5(
                    name="WLoc",
                    group=group,
                    subgroup="WLoc",
                    current=f"wloc.{completed_iter}",
                    previous=f"wloc.{completed_iter - 1}",
                    keys=problem_keys,
                )
                self.conv.CheckCrossHDF5(
                    name_a="GLoc",
                    name_b="GImp",
                    group=group,
                    subgroup_a="GLoc",
                    subgroup_b="GImp",
                    stem_a=f"gloc.{completed_iter}",
                    stem_b=f"gimp.{completed_iter}",
                    keys=problem_keys,
                )
                self.conv.CheckSelf('mu', value=float(green.mu), kind='scalar')
                self.conv.CheckCrossHDF5(
                    name_a="WLoc",
                    name_b="WImp",
                    group=group,
                    subgroup_a="WLoc",
                    subgroup_b="WImp",
                    stem_a=f"wloc.{completed_iter}",
                    stem_b=f"wimp.{completed_iter}",
                    keys=problem_keys,
                )
                self._check_local_hartree_residuals(group, completed_iter, problem_keys)
                self.conv.RecordDiagnostics(diag_prev_by_key)
                converged, info = self.conv.Commit(
                    completed_iter,
                    will_continue=(iter < itermax),
                )

                gcheck = info.get('cross', {}).get('GLoc-GImp', {}).get('abs', float('nan'))
                dG_iter = info.get('self', {}).get('GLoc', {}).get('abs', float('nan'))
                dmu = info.get('self', {}).get('mu', {}).get('abs', float('nan'))
                dW_iter = info.get('self', {}).get('WLoc', {}).get('abs', float('nan'))

                logger.info(
                    f"iteration : {completed_iter} | gcheck={gcheck:.3e} | "
                    f"dG={dG_iter:.3e}/dW={dW_iter:.3e}/dmu={dmu:.3e} | "
                    f"μ={green.mu}"
                )
            else:
                logger.info("iteration : 1 | convergence skipped")

            # Keep only the terminal EDMFT result on the driver object.
            # Intermediate states are carried by local variables below.
            if converged or iter == itermax:
                self.green = green_next
                self.sigc = sigc
                self.w = wlat_next

            if converged:
                logger.info(
                    f"EDMFT self-consistency achieved at iter {completed_iter}"
                )
                break
            elif iter == itermax:
                logger.info(
                    f"EDMFT max iter {itermax} reached; "
                    f"gcheck={gcheck:.3e}, dG={dG_iter:.3e}, "
                    f"dW={dW_iter:.3e}, dmu={dmu:.3e}"
                )
            else:
                prev_sigc = sigc
                green = green_next
                diag_prev_by_key = diag_by_key

                # CTQMC already mixed PImp in PostProcessing; these local
                # states are needed only when another iteration will run.
                pimp = pimp_new
                wlat = wlat_next

            gc.collect()

    @staticmethod
    def _hermitian_hartree(h):
        return np.asfortranarray(0.5 * (h + h.swapaxes(0, 1).conj()))

    def _mix_local_hartree(self, group, iteration, h):
        run = self.control["run"]
        return IO.MixComponent(
            self.hdf5path, group, "global", "sigh", self._hermitian_hartree(h),
            iter=iteration, mix=run["mix"], method=run["mixing_method"],
            npulay=run["npulay"], mixer=Mixing(),
        )

    def _local_fweiss(self, group, iteration, key, projector, mu, gloc, bweiss, prev_sigc):
        args = dict(
            crystal=self.crystal, projector=projector, key=key,
            hdf5file=self.hdf5path, group=group,
        )
        solver_u0, _ = bweiss.SolverStaticInteraction(key)
        dc_h = SigHLoc(**args, iteration=iteration, occ=gloc.occ, vloc=solver_u0)
        dc_h.hloc = self._hermitian_hartree(dc_h.hloc)
        dc_h.Save("sighloc")

        # The Hartree in the bath level must be the one used to build G, not H[U_s, rho_loc].
        eimp_args = dict(
            **args, iteration=iteration, hamtb=self.niham.k, mu=mu,
            sigh=None if prev_sigc is None else prev_sigc.sigh,
        )
        eimp = EImp(**eimp_args)
        eimp.Save("eimp")
        hyb = Hyb(
            **args, dlr=self.dlr, iteration=iteration, green=gloc.f, eimp=eimp.e,
            sigf=None if prev_sigc is None else eimp.Projection(prev_sigc.sigf, key),
            sigc=None if prev_sigc is None else gloc.Projection(prev_sigc.sigimp, key),
        )
        hyb.Save("hyb")

        # Keep the bare solver level at startup. There is no Fock DC.
        eimp_solver = eimp if iteration == 1 else EImp(
            **eimp_args, hloc=dc_h.hloc, floc=np.zeros_like(dc_h.hloc)
        )
        eimp_solver.Save("eimp_solver")
        return FWeiss(**args, dlr=self.dlr, eimp=eimp_solver, hyb=hyb, mu=mu), dc_h

    def _save_local_hartree_residuals(self, group, iteration, key, gloc, dc_h, impurity):
        drho = gloc.occ - impurity.gimp.occ
        spin_weight = 2 if self.crystal.ns == 1 and not self.crystal.soc else 1
        with h5py.File(self.hdf5path, "a") as handle:
            handle[f"{group}/SigHLoc/sighloc.{iteration}.{key}"].attrs["hartree_residuals"] = (
                spin_weight * abs(np.trace(drho).real.sum()),
                np.linalg.norm(drho),
                np.linalg.norm(dc_h.hloc - impurity.sighimp.h),
            )

    def _check_local_hartree_residuals(self, group, iteration, keys):
        with h5py.File(self.hdf5path, "r") as handle:
            residuals = np.max([
                handle[f"{group}/SigHLoc/sighloc.{iteration}.{key}"].attrs["hartree_residuals"]
                for key in keys
            ], axis=0)
        for value, (a, b) in zip(residuals, (
            ("NLoc", "NImp"), ("RhoLoc", "RhoImp"), ("SigHRef", "SigHImp"),
        )):
            self.conv.CheckCross(a, a=value, name_b=b, b=0.0, kind="scalar", gating=False)

    def _check_boson_causal_projection(self, group, attrs):
        saved = bool(attrs.get("boson_causal_projection", True))
        requested = bool(self.control["run"].get("BosonCausalProjection", True))
        if saved != requested:
            raise RuntimeError(
                f"BosonCausalProjection changed for the {group} checkpoint "
                f"(saved {saved}, requested {requested}). A fresh start with a new Prefix is required."
            )

    def _check_local_restart_basis(self, group):
        if (self.control["run"].get("mode") in ("Auto", "Restart")
                and os.path.exists(self.hdf5path)):
            with h5py.File(self.hdf5path, "r") as handle:
                if group in handle:
                    scheme = handle[group].attrs.get("hartree_scheme")
                    if scheme != "lattice":
                        raise RuntimeError(
                            f"{group.upper()} incompatible hartree_scheme={scheme!r}; "
                            "expected 'lattice'. Use FromScratch with a new Prefix."
                        )
                    IO.CheckBasisFingerprint(handle, group, self.dlr)
                    if group == "edmft":
                        self._check_boson_causal_projection(group, handle[group].attrs)

    def _local_resume_iteration(self, group, keys, itermax):
        restarting = self.control["run"].get("mode") in ("Auto", "Restart")
        rewind = False
        if restarting:
            self._check_local_restart_basis(group)
            resume = IO.LastCompleteIteration(self.hdf5path, group, keys, itermax)
            if resume:
                lattice_stems = ["SigH/sigh_mixed.k"]
                if group == "edmft":
                    lattice_stems.append("SigF/sigf_mixed.k")
                with h5py.File(self.hdf5path, "r") as handle:
                    for iteration in range(1, resume + 1):
                        static = [handle.get(f"{group}/{stem}.{iteration}") for stem in lattice_stems]
                        refs = [handle.get(f"{group}/SigHLoc/sighloc.{iteration}.{key}") for key in keys]
                        if (not all(isinstance(data, h5py.Dataset) for data in static)
                                or not all(isinstance(ref, h5py.Dataset) and "hartree_residuals" in ref.attrs
                                           for ref in refs)):
                            resume = iteration - 1
                            rewind = True
                            break
            logger.info("[%s] resume iteration=%d", group.upper(), resume)
        else:
            resume = 0
        with h5py.File(self.hdf5path, "a") as handle:
            if not restarting or group not in handle:
                IO.WriteBasisFingerprint(handle, group, self.dlr)
                handle[group].attrs["hartree_scheme"] = "lattice"
                handle[group].attrs["last_complete_iteration"] = 0
                if group == "edmft":
                    handle[group].attrs["boson_causal_projection"] = bool(
                        self.control["run"].get("BosonCausalProjection", True)
                    )
            elif rewind:
                handle[group].attrs["last_complete_iteration"] = resume
        return resume

    def _mark_local_complete(self, group, iteration):
        # On a reused FromScratch prefix, old datasets beyond this commit are stale.
        with h5py.File(self.hdf5path, "a") as handle:
            handle[group].attrs["last_complete_iteration"] = iteration

    def _restore_local_sigc(self, group, iteration, projector):
        with h5py.File(self.hdf5path, "r") as handle:
            sigc = SigC(
                crystal=self.crystal, dlr=self.dlr,
                sigh=handle[f"{group}/SigH/sigh_mixed.k.{iteration}"][()],
            )
            for key in projector.fprojector:
                suffix = f".{iteration}.{key}"
                sigc.ImpEmbedding(
                    sigfimp=np.asfortranarray(handle[f"{group}/SigFImp/sigfimp{suffix}"][()]),
                    sigimp=np.asfortranarray(handle[f"{group}/SigCImp/sigimp{suffix}"][()]),
                    projector=projector,
                    key=key,
                )
        sigc()
        return sigc

    def _align_local_mixing(self, group, keys, resume):
        per_key = [("sigfimp", "SigFImp/sigfimp", ""), ("sigimp", "SigCImp/sigimp", "")]
        if group == "edmft":
            per_key.extend((("pimp", "PImp/pimp", ""), ("bweiss", "BWeiss/bweiss", "_correlated")))
        folds = [
            (key, component, f"{stem}.{resume}.{key}{suffix}")
            for key in keys for component, stem, suffix in per_key
        ]
        folds.append(("global", "sigh", f"SigH/sigh_mixed.k.{resume}"))
        if group == "edmft":
            folds.append(("global", "sigf", f"SigF/sigf_mixed.k.{resume}"))
        with h5py.File(self.hdf5path, "a") as handle:
            for key, component, snapshot in folds:
                history = IO.Group(handle, group, "Mixing", key, component)
                fold = handle[f"{group}/{snapshot}"][()]
                if (history.attrs.get("last_iter") == resume and "last" in history
                        and np.array_equal(history["last"][()], fold)):
                    continue
                # A torn attempt can have changed Pulay slots as well as the last value.
                IO._reset_mixing_component(history)
                IO._write_mixing_last(history, fold, resume)
                IO._write_mixing_attrs(history, shape=fold.shape, iter=resume,
                                       num_history=0, next_slot=0)
                logger.info("[restart] mixing %s/%s rewound to iteration %d", key, component, resume)

    def _start_local_convergence(self, group, keys, resume):
        if not resume:
            self.conv.Start()
            return None

        self._align_local_mixing(group, keys, resume)
        # The legacy local loops report n only after computing n+1.
        self.conv.Resume(resume - 1)
        diagnostics = {}
        ctqmc = os.path.join(os.path.dirname(self.hdf5path), "ctqmc")
        with h5py.File(self.hdf5path, "r") as handle:
            if resume > 1:
                mu = handle[f"{group}/G/mu.{resume - 1}"][()]
                self.conv.seed_prev("mu", float(mu), kind="scalar")
            for key in keys:
                path = os.path.join(ctqmc, f"impurity_{resume}_{key}", "params.obs.json")
                try:
                    with open(path) as stream:
                        obs = json.load(stream)["partition"]
                    hist = np.asarray(obs["expansion histogram"], dtype=float)
                    bins = np.arange(hist.size, dtype=float)
                    total = sum(hist)
                    if total <= 0:
                        raise ValueError("empty expansion histogram")
                    mean = sum(bins * hist) / total
                    diagnostics[key] = diag = {
                        "nimp": float(np.sum(obs["scalar"]["N"])),
                        "sign": float(np.mean(obs["sign"])),
                        "histo_m1": float(mean),
                        "histo_m2": float(sum((bins - mean)**2 * hist) / total),
                    }
                except (OSError, ValueError, KeyError, TypeError):
                    logger.info("[%s] previous CTQMC diagnostics unavailable: %s", group, path)
                    continue
                guard = handle.get(f"{group}/SigImpGuard/{key}/metrics.{resume}")
                if guard is not None:
                    diag["sigimp_guard_failed"] = float(guard.attrs.get("guard_status") == "failed")
                    diag["sigimp_guard_used_fallback"] = float(guard.attrs.get("used_fallback", 0))
                    for name in ("raw_roughness", "err_mean", "err_max", "max_positive_imag"):
                        if name in guard.attrs:
                            diag[f"sigimp_{name}"] = float(guard.attrs[name])
        return diagnostics

    def _save_edmft_pimp_cache(self, iteration, key):
        # The public pimp snapshot is mixed, but the fallback uses pre-mix PImp.
        with h5py.File(self.hdf5path, "a") as handle:
            cache = handle.get("edmft/PImp")
            name = f"pimp_brd_prev.{key}"
            if cache is not None and name in cache:
                IO.CreateDataset(cache, f"pimp_brd.{iteration}.{key}", cache[name][()])

    def _rewind_edmft_cache(self, resume, key):
        with h5py.File(self.hdf5path, "a") as handle:
            group = handle["edmft"]
            pimp_snapshot = f"pimp_brd.{resume}.{key}"
            if (resume and f"PImp/pimp_brd_prev.{key}" in group
                    and f"PImp/{pimp_snapshot}" not in group
                    and f"BWeiss/bweiss.{resume + 1}.{key}_to_solver" in group):
                raise RuntimeError(
                    "EDMFT torn legacy checkpoint lacks the completed pre-mix PImp cache"
                )
            for subgroup, stem, suffix in (
                ("BWeiss", "bweiss", "_correlated"),
                ("Chi", "chi", ""),
                ("PImp", "pimp", ""),
            ):
                cache = group.get(subgroup)
                if cache is None:
                    continue
                name = f"{stem}_brd_prev.{key}"
                if not resume:
                    if name in cache:
                        del cache[name]
                    continue
                if stem == "pimp":
                    snapshot = pimp_snapshot
                    if snapshot not in cache and name in cache:
                        IO.CreateDataset(cache, snapshot, cache[name][()])
                else:
                    snapshot = f"{stem}.{resume}.{key}{suffix}"
                if snapshot in cache:
                    IO.CreateDataset(cache, name, cache[snapshot][()])

    def _restore_green(self, green, group, iteration, *, exact=False):
        path = f"{group}/G/gkf.{iteration}"
        mu_path = f"{group}/G/mu.{iteration}"
        with h5py.File(self.hdf5path, "r") as handle:
            saved = np.asfortranarray(handle[path][()])
            mu = np.asarray(handle[mu_path][()])
        if saved.shape != self.greenbare.kf.shape:
            raise ValueError(f"{path}: shape {saved.shape} != {self.greenbare.kf.shape}")
        if exact and not np.isfinite(saved).all():
            raise ValueError(f"{path}: non-finite checkpoint Green function")
        if mu.size != 1 or not np.isfinite(mu).all():
            raise ValueError(f"{mu_path}: expected one finite chemical potential")
        green.mu = float(mu.reshape(-1)[0])
        # UpdateMu reconstructs kf from the zero-mu Green function.
        green.gkfmu0 = green.Dyson(saved, green.ChemEmbedding(green.mu))
        if exact:
            # Reusing the saved bath input avoids a second Dyson solve at mu.
            green.kf = saved
            green.kt = green.F2T(saved)
            green.rf = green.K2R(saved)
            green.rt = green.K2R(green.kt)
            green.Occ()
        else:
            green.UpdateMu()
        return green

    def _restore_wlat(self, wlat, group, iteration):
        path = f"{group}/W/wkf.{iteration}"
        with h5py.File(self.hdf5path, "r") as handle:
            saved = np.asfortranarray(handle[path][()])
        if saved.shape != wlat.kf.shape:
            raise ValueError(f"{path}: shape {saved.shape} != {wlat.kf.shape}")
        wlat.kf = saved
        wlat.ckf = np.asfortranarray(saved - wlat.StcEmbedding(self.vbare.k))
        wlat.ckt = wlat.F2T(wlat.ckf)
        wlat.crf = wlat.K2R(wlat.ckf)
        wlat.crt = wlat.K2R(wlat.ckt)
        return wlat

    def GWEDMFT(self):
        itermax = self.control["run"]["nscf"]
        uoffzero = bool(self.control["run"].get("UOffZero", False))
        hdf5file = self.hdf5path
        group = "gwedmft"
        run = self.control["run"]
        initial_bweiss = run.get("GWEDMFTInitialBWeiss", "pdc")
        consistent_seed = run.get(
            "GWEDMFTConsistentSeed", run.get("gwedmft_consistent_seed", False)
        )

        config = self.control.get("impurity", self.control.get("gwedmft", {}))
        impdict = config.get("impdict", config.get("ImpDict"))
        equiv = config.get("equiv", config.get("Equiv"))
        if impdict is None:
            raise KeyError("GW+EDMFT requires control['impurity']['impdict']")
        if equiv is None:
            raise KeyError("GW+EDMFT requires control['impurity']['equiv']")

        projector = Projector(
            basisindex=self.crystal._basis_index,
            impdict=copy.deepcopy(impdict),
            equiv=copy.deepcopy(equiv),
        )
        problem_keys = list(projector.fprojector.keys())
        if not problem_keys:
            raise ValueError("GW+EDMFT requires at least one impurity problem")
        mode = self.control["run"].get("mode", "FromScratch")
        if mode in ("Auto", "Restart") and os.path.exists(hdf5file):
            with h5py.File(hdf5file, "r") as handle:
                if group in handle:
                    attrs = handle[group].attrs
                    saved_bweiss = attrs.get("gwedmft_initial_bweiss", "pdc")
                    if saved_bweiss != initial_bweiss:
                        raise RuntimeError(
                            "GWEDMFTInitialBWeiss checkpoint mismatch: "
                            f"saved {saved_bweiss!r}, requested {initial_bweiss!r}. "
                            "Use FromScratch with a new Prefix."
                        )
                    if attrs.get("static_convention") != 4:
                        raise RuntimeError(
                            "GW+EDMFT previous static convention checkpoint: fresh start "
                            "required with a new output prefix (static_convention=4). "
                            "이전 규약 checkpoint, fresh start 필요."
                        )
                    IO.CheckBasisFingerprint(handle, group, self.dlr)
                    self._check_boson_causal_projection(group, attrs)
        resume = (IO.LastCompleteIteration(hdf5file, group, problem_keys, itermax)
                  if mode in ("Auto", "Restart") else 0)
        with h5py.File(hdf5file, "a") as handle:
            if mode not in ("Auto", "Restart") or group not in handle:
                IO.WriteBasisFingerprint(handle, group, self.dlr)
                handle[group].attrs["boson_causal_projection"] = bool(run.get("BosonCausalProjection", True))
            attrs = handle.require_group(group).attrs
            attrs["static_convention"] = 4
            if not resume:
                attrs["gwedmft_consistent_seed"] = bool(consistent_seed)
                attrs["gwedmft_initial_bweiss"] = initial_bweiss
                attrs["gwedmft_lattice_pol_mix"] = "mix_p"
        if mode in ("Auto", "Restart"):
            logger.info("[GW+EDMFT] resume iteration=%d", resume)
            if resume:
                with h5py.File(hdf5file, "r") as handle:
                    if f"{group}/G/gkf.{resume + 1}" in handle:
                        logger.info("[GW+EDMFT] recomputing incomplete iteration=%d", resume + 1)
        self.vbare.vloc.projector = projector
        if hasattr(self.vbare.vloc, "BuildProjection"):
            self.vbare.vloc.BuildProjection(projector)

        if mode in ("Auto", "Restart"):
            # A torn next iteration may have overwritten both fallback caches.
            # Restore the dynamic/static pair before the first causal WLoc.
            with h5py.File(hdf5file, "a") as handle:
                for key in problem_keys:
                    for subgroup, stem, suffix in (
                        ("WLoc", "wloc", ""),
                        ("BWeiss", "bweiss", "_correlated"),
                    ):
                        cache = IO.Group(handle, group, subgroup)
                        snapshot = f"{stem}.{resume}.{key}"
                        names = (f"{stem}_brd_prev.{key}", f"{stem}_cstatic_brd_prev.{key}")
                        if resume and snapshot + suffix in cache and snapshot + "_cstatic" in cache:
                            value = cache[snapshot + suffix][()]
                            if stem == "wloc":
                                value = value - self.vbare.vloc.vproj[key][..., None]
                            IO.CreateDataset(cache, names[0], value)
                            IO.CreateDataset(cache, names[1], cache[snapshot + "_cstatic"][()])
                        else:
                            for name in names:
                                if name in cache:
                                    del cache[name]

        mix = run["mix"]
        mix_sigma = float(run.get("mix_sigma", mix))
        mix_p = float(run.get("mix_p", mix))
        mixing_method = self.control["run"]["mixing_method"]
        npulay = int(self.control["run"]["npulay"])
        min_iter = self.conv.min_iter
        logger.info(
            "[GW+EDMFT] mix=%s, mix_sigma=%s, mix_p=%s, mix_u=%s, min_iter=%s",
            mix, mix_sigma, mix_p, run.get("mix_u", mix), min_iter,
        )
        if itermax <= min_iter:
            logger.warning(
                f"nscf={itermax} <= min_iter={min_iter}; convergence cannot "
                f"trigger break. Loop will run max_iter."
            )

        green = G(
            crystal=self.crystal,
            dlr=self.dlr,
            greenbare=self.greenbare.kf,
            hdf5file=hdf5file,
            group=group,
            **self._mu_search_kwargs(),
        )
        if resume:
            green = self._restore_green(green, group, resume)
        else:
            green.Save("gkf_ini", scf=False)
        wlat = W(
            crystal=self.crystal,
            dlr=self.dlr,
            pol=None,
            vbare=self.vbare,
            c=self.c,
            hdf5file=hdf5file,
            group=group,
            iteration=0,
        )
        if resume:
            wlat = self._restore_wlat(wlat, group, resume)
        else:
            wlat.Save("wkf_ini", scf=False)

        if not resume:
            pre_hf = HF(
                occ=green.occ, occr=green.occr, v=self.vbare,
                hdf5file=hdf5file, group=group, iteration=0, mix=None,
            )()
            pre_gw = GW(
                g=green, w=wlat, hdf5file=hdf5file, group=group,
                iteration=0, mix=None,
            )()
            sigc = SigC(
                crystal=self.crystal, dlr=self.dlr, sigh=pre_hf.sigh.k,
                sigf=pre_hf.sigf.k, siggwc=pre_gw.siggwc.kf,
            )
            polc = PolC(crystal=self.crystal, dlr=self.dlr)
            polc.GWContribution(pre_gw.pol)
            sigc()
            polc()
            green = G(
                crystal=self.crystal, dlr=self.dlr, greenbare=self.greenbare.kf,
                sigmagwc=sigc.kf, hdf5file=hdf5file, group=group, iteration=0,
                **self._mu_search_kwargs(mu_reference=green.mu),
            )
            if not np.isfinite(green.mu):
                raise RuntimeError(f"GW+EDMFT non-finite pre-run mu={green.mu}")
            green.Save("gkf")
            if consistent_seed:
                if initial_bweiss != "pdc":
                    logger.info(
                        "[GW+EDMFT] GWEDMFTInitialBWeiss=%s uses a zero seed for P_imp. "
                        "GWEDMFTConsistentSeed still rebuilds W^(0) "
                        "from the G_HF bubble.",
                        initial_bweiss,
                    )
                p_seed_lattice = P(
                    crystal=self.crystal, dlr=self.dlr, green=green.rt,
                    hdf5file=hdf5file, group=group, iteration=0,
                )
                p_seed_lattice.Save("p_seed.kf")
                polc.GWContribution(p_seed_lattice)
                polc()
                del p_seed_lattice
            wlat = W(
                crystal=self.crystal, dlr=self.dlr, pol=polc.kf,
                vbare=self.vbare, c=self.c, hdf5file=hdf5file,
                group=group, iteration=0,
            )
            wlat.Save("wkf")

        gloc_by_key = {}
        wloc_by_key = {}
        for key in problem_keys:
            gloc_by_key[key] = GLoc(
                crystal=self.crystal,
                dlr=self.dlr,
                projector=projector,
                green=green.kf,
                key=key,
                hdf5file=hdf5file,
                group=group,
                iteration=resume,
                scf=True,
            )
            wloc = WLoc(
                crystal=self.crystal,
                dlr=self.dlr,
                projector=projector,
                key=key,
                wlat=wlat.kf,
                vloc=self.vbare.vloc.vproj[key],
                hdf5file=hdf5file,
                group=group,
                iteration=resume,
                causal=True,
                causal_projection=self.control["run"].get("BosonCausalProjection", True),
            )
            wloc.Save("wloc")
            wloc_by_key[key] = wloc

        if resume:
            IO.AlignMixingHistory(hdf5file, group, problem_keys, resume)
            self.conv.Resume(resume)
            self.conv.seed_prev("mu", green.mu, kind="scalar")
        else:
            self.conv.Start()

        self.conv.seed_prev("G", green.kf, kind="array")
        self.conv.seed_prev("W", wlat.kf, kind="array")

        for iteration in range(resume + 1, itermax + 1):
            hf_result = HF(
                occ=green.occ,
                occr=green.occr,
                v=self.vbare,
                hdf5file=hdf5file,
                group=group,
                iteration=iteration,
                mix=mix,
                mixing_method=mixing_method,
                npulay=npulay,
            )()
            gw_result = GW(
                g=green,
                w=wlat,
                hdf5file=hdf5file,
                group=group,
                iteration=iteration,
                mix=mix,
                mix_p=mix_p,
                mixing_method=mixing_method,
                npulay=npulay,
            )()

            hf_result.sigh.Save("sigh_mixed.k")
            hf_result.sigf.Save("sigf_mixed.k")
            previous = iteration - 1
            # The bath static terms must match the Green function entering this iteration.
            with h5py.File(hdf5file, "r") as handle:
                bath_sigh, bath_sigf = (
                    np.asfortranarray(handle[f"{group}/{subgroup}/{stem}.{previous}"][()])
                    for subgroup, stem in (
                        ("SigH", "sigh.k" if iteration == 1 else "sigh_mixed.k"),
                        ("SigF", "sigf.k" if iteration == 1 else "sigf_mixed.k"),
                    )
                )

            sigc = SigC(
                crystal=self.crystal,
                dlr=self.dlr,
                sigh=hf_result.sigh.k,
                sigf=hf_result.sigf.k,
                siggwc=gw_result.siggwc.kf,
            )
            polc = PolC(crystal=self.crystal, dlr=self.dlr)
            polc.GWContribution(gw_result.pol)

            diag_by_key = {}
            first_bath_without_pdc = iteration == 1 and initial_bweiss != "pdc"
            for key in problem_keys:
                hf_loc_result = HFLoc(
                    gloc=gloc_by_key[key],
                    vloc=self.vbare.vloc,
                    key=key,
                    hdf5file=hdf5file,
                    group=group,
                    iteration=iteration,
                )()
                gw_loc_result = GWLoc(
                    gloc=gloc_by_key[key],
                    wloc=wloc_by_key[key],
                    key=key,
                    hdf5file=hdf5file,
                    group=group,
                    iteration=iteration,
                )()

                dc_f_raw = hf_loc_result.sigf.floc.copy()
                hf_loc_result.sigf.floc = hf_loc_result.sigf.Mixing(
                    iter=iteration,
                    mix=mix_sigma,
                    component="sigfdc",
                    value=hf_loc_result.sigf.floc,
                    method=mixing_method,
                    npulay=npulay,
                )
                cstatic = getattr(wloc_by_key[key], "cstatic", None)
                if cstatic is not None:
                    static_dc = _local_fock(projector, key, gloc_by_key[key].occ, cstatic)
                    gw_loc_result.siggwc.f = gw_loc_result.siggwc.f + static_dc[..., None]
                    gw_loc_result.siggwc.Save("siggwcloc_static", obj=static_dc)
                    if iteration == 1 or iteration % 50 == 0:
                        gw_loc_result.siggwc.Save("siggwcloc.f")
                gw_loc_result.siggwc.f = gw_loc_result.siggwc.Mixing(
                    iter=iteration,
                    mix=mix_sigma,
                    component="siggwcdc",
                    value=gw_loc_result.siggwc.f,
                    method=mixing_method,
                    npulay=npulay,
                )
                gw_loc_result.pol.f = gw_loc_result.pol.Mixing(
                    iter=iteration,
                    mix=mix_p,
                    component="pdc",
                    value=gw_loc_result.pol.f,
                    method=mixing_method,
                    npulay=npulay,
                )

                dc_f = hf_loc_result.sigf.floc
                dc_c = gw_loc_result.siggwc.f
                hf_loc_result.sigf.Save("sigfdc", obj=dc_f)

                # Keep the global Hartree term; replace only local Fock and
                # correlation diagrams with their impurity counterparts.
                sigc.ImpEmbedding(
                    sigfimp=-dc_f,
                    sigimp=-dc_c,
                    projector=projector,
                    key=key,
                )
                polc.GWDoubleCounting(
                    gw_loc_result.pol, projector, key, density_only=uoffzero
                )

                w_seed = wloc_by_key[key]
                if first_bath_without_pdc:
                    p_seed = None
                    if initial_bweiss == "bare":
                        v = self.vbare.vloc.vproj[key]
                        w_seed = np.broadcast_to(v[..., None], w_seed.f.shape)
                elif iteration == 1:
                    # First bath: (I + W_loc P_dc)^-1 W_loc (FullGWEDMFT pdc1st=1).
                    p_seed = gw_loc_result.pol.f
                    if uoffzero:
                        p_seed = p_seed.copy(order="F")
                        off_density = np.ones(p_seed.shape[0], dtype=bool)
                        off_density[projector.DensityBorbs(key)] = False
                        p_seed[off_density, ...] = 0.0
                        p_seed[:, off_density, ...] = 0.0
                else:
                    with h5py.File(hdf5file, "r") as handle:
                        bath_h, bath_f, bath_c = (
                            np.asfortranarray(handle[f"{group}/{subgroup}/{stem}.{previous}.{key}"][()])
                            for subgroup, stem in (
                                ("SigHImp", "sighimp"), ("SigFImp", "sigfimp"),
                                ("SigCImp", "sigimp"),
                            )
                        )
                        bath_dc_f = np.asfortranarray(
                            handle[f"{group}/SigFLoc/sigfdc.{previous}.{key}"][()]
                        )
                        p_seed = np.asfortranarray(
                            handle[f"{group}/PImp/pimp.{previous}.{key}"][()]
                        )

                bweiss = BWeiss(
                    crystal=self.crystal,
                    dlr=self.dlr,
                    projector=projector,
                    key=key,
                    vloc=self.vbare.vloc,
                    w=w_seed,
                    p=p_seed,
                    hdf5file=hdf5file,
                    group=group,
                    iteration=iteration,
                    static_fit=True,
                    uoffzero=uoffzero,
                    causal_projection=self.control["run"].get("BosonCausalProjection", True),
                )
                # The solver uses the bath after mixing and causal projection.
                logger.info('*** mix dynamic interaction input ***')
                bweiss.Mixing(control=self.control["run"])
                bweiss.Save("bweiss")
                solver_u0, _ = bweiss.SolverStaticInteraction(key)
                dc_h = SigHLoc(
                    crystal=self.crystal,
                    projector=projector,
                    key=key,
                    occ=gloc_by_key[key].occ,
                    vloc=solver_u0,
                    hdf5file=hdf5file,
                    group=group,
                    iteration=iteration,
                )
                hf_loc_result.sigh.Save("sighloc_bare")
                dc_h.Save("sighloc")
                if iteration == 1:
                    # G^(0) was built with bare W=V before updating W, so the
                    # first bath removes no dynamic self-energy.
                    # dc_c is still embedded into G^(1) below.
                    bath_h, bath_f, bath_c = dc_h.hloc, dc_f, np.zeros_like(dc_c)
                    bath_dc_f = dc_f

                eimp_args = dict(
                    crystal=self.crystal,
                    projector=projector,
                    key=key,
                    hamtb=self.niham.k,
                    sigh=bath_sigh,
                    sigf=bath_sigf,
                    mu=green.mu,
                    hdf5file=hdf5file,
                    group=group,
                    iteration=iteration,
                )
                eimp = EImp(**eimp_args, hloc=bath_h, floc=bath_dc_f)
                eimp.Save("eimp")

                hyb = Hyb(
                    crystal=self.crystal,
                    dlr=self.dlr,
                    projector=projector,
                    key=key,
                    green=gloc_by_key[key].f,
                    eimp=eimp.e,
                    sigh=bath_h,
                    sigf=bath_f,
                    sigc=bath_c,
                    hdf5file=hdf5file,
                    group=group,
                    iteration=iteration,
                )
                hyb.Save("hyb")
                # Full's default eimp2=1 uses the current, unmixed local DC.
                eimp_solver = EImp(**eimp_args, hloc=dc_h.hloc, floc=dc_f_raw)
                fweiss = FWeiss(
                    crystal=self.crystal,
                    dlr=self.dlr,
                    projector=projector,
                    key=key,
                    eimp=eimp_solver,
                    hyb=hyb,
                    mu=green.mu,
                    hdf5file=hdf5file,
                    group=group,
                )
                impurity_result = ImpurityAction(
                    fweiss=fweiss,
                    bweiss=bweiss,
                    bweiss_prepared=True,
                    key=key,
                    control=self.control["run"],
                    hdf5file=hdf5file,
                    group=group,
                    iteration=iteration,
                )()
                for attr in (
                    "gimp",
                    "sighimp",
                    "sigfimp",
                    "sigimp",
                    "chi",
                    "pimp",
                    "wimp",
                ):
                    if getattr(impurity_result, attr, None) is None:
                        raise RuntimeError(
                            f"CTQMC produced no {attr} for key={key}, "
                            f"iter={iteration}. GW+EDMFT requires complete "
                            f"impurity pipeline output."
                        )

                diag_by_key[key] = dict(impurity_result.diagnostics)

                # PostProcessing has already mixed and saved this iteration's impurity outputs.
                with h5py.File(hdf5file, "r") as handle:
                    sigfimp = np.asfortranarray(handle[f"{group}/SigFImp/sigfimp.{iteration}.{key}"][()])
                    sigimp = np.asfortranarray(handle[f"{group}/SigCImp/sigimp.{iteration}.{key}"][()])
                    pimp = np.asfortranarray(handle[f"{group}/PImp/pimp.{iteration}.{key}"][()])
                sigc.ImpEmbedding(
                    sigfimp=sigfimp, sigimp=sigimp, projector=projector, key=key,
                )
                polc.ImpEmbedding(pimp, projector, key)

            sigc()
            polc()
            green_next = G(
                crystal=self.crystal,
                dlr=self.dlr,
                greenbare=self.greenbare.kf,
                sigmagwc=sigc.kf,
                hdf5file=hdf5file,
                group=group,
                iteration=iteration,
                **self._mu_search_kwargs(mu_reference=green.mu),
            )
            if not np.isfinite(green_next.mu):
                raise RuntimeError(
                    f"GW+EDMFT produced non-finite mu={green_next.mu} "
                    f"at iter={iteration}."
                )
            green_next.Save("gkf")
            wlat_next = W(
                crystal=self.crystal,
                dlr=self.dlr,
                pol=polc.kf,
                vbare=self.vbare,
                c=self.c,
                hdf5file=hdf5file,
                group=group,
                iteration=iteration,
            )
            wlat_next.Save("wkf")

            gloc_next_by_key = {}
            wloc_next_by_key = {}
            for key in problem_keys:
                gloc = GLoc(
                    crystal=self.crystal,
                    dlr=self.dlr,
                    projector=projector,
                    green=green_next.kf,
                    key=key,
                    hdf5file=hdf5file,
                    group=group,
                    iteration=iteration,
                    scf=True,
                )
                wloc = WLoc(
                    crystal=self.crystal,
                    dlr=self.dlr,
                    projector=projector,
                    key=key,
                    wlat=wlat_next.kf,
                    vloc=self.vbare.vloc.vproj[key],
                    hdf5file=hdf5file,
                    group=group,
                    iteration=iteration,
                    causal=True,
                    causal_projection=self.control["run"].get("BosonCausalProjection", True),
                )
                wloc.Save("wloc")
                gloc_next_by_key[key] = gloc
                wloc_next_by_key[key] = wloc

            self.conv.StartIter(iteration)
            self.conv.CheckSelf("G", value=green_next.kf, kind="array")
            self.conv.CheckSelf("W", value=wlat_next.kf, kind="array")
            self.conv.CheckSelf("mu", value=float(green_next.mu), kind="scalar")
            self.conv.RecordDiagnostics(diag_by_key)
            converged, info = self.conv.Commit(
                iteration, will_continue=(iteration < itermax)
            )

            dG_iter = info.get("self", {}).get("G", {}).get(
                "abs", float("nan")
            )
            dW_iter = info.get("self", {}).get("W", {}).get(
                "abs", float("nan")
            )
            dmu = info.get("self", {}).get("mu", {}).get("abs", float("nan"))
            logger.info(
                f"iteration : {iteration} | "
                f"dG={dG_iter:.3e}/dW={dW_iter:.3e}/dmu={dmu:.3e} | "
                f"mu={green_next.mu}"
            )

            if converged or iteration == itermax:
                self.green = green_next
                self.w = wlat_next
                self.pol = polc
                self.sigc = sigc
                if converged:
                    logger.info(
                        f"GW+EDMFT self-consistency achieved at iter {iteration}"
                    )
                else:
                    logger.info(
                        f"GW+EDMFT max iter {itermax} reached; "
                        f"dG={dG_iter:.3e}, "
                        f"dW={dW_iter:.3e}, dmu={dmu:.3e}"
                    )
                break

            green = green_next
            wlat = wlat_next
            gloc_by_key = gloc_next_by_key
            wloc_by_key = wloc_next_by_key
            gc.collect()
