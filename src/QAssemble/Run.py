import copy
import datetime
import logging
import math
import os
import sys
import time
from numbers import Integral

import h5py

from .CorrelationFunction import CorrelationFunction
from .Crystal import Crystal
from .utility.DLR import DLR

logger = logging.getLogger("QAssemble")
_DEFAULT_NSCF = 100
_SPLIT_MIX_KEYS = {"MixSigma": "mix_sigma", "MixP": "mix_p", "MixU": "mix_u"}


class Run:
    def __init__(self, test=False) -> None:

        self.control = None
        self.func = None
        self.ReadInput()
        if test:
            control = self.control
            func = self.BuildCorrelationFunction(control)
            self.func = func
        else:
            if (
                (self.control["run"]["method"] == "tb")
                | (self.control["run"]["method"] == "hf")
                | (self.control["run"]["method"] == "gw")
                | (self.control["run"]["method"] == "dmft")
                | (self.control["run"]["method"] == "edmft")
                | (self.control["run"]["method"] == "gw+edmft")
            ):
                self.RunDiagE()

    def CheckKeyinString(self, key: str, dictionary: dict):

        if key not in dictionary:
            logger.error("missing '" + key + "' in " + dictionary["name"])
            sys.exit()
        return None

    def _as_bool(self, value):
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            value_lower = value.strip().lower()
            if value_lower in {"true", "t", "1", "yes", "y", "on"}:
                return True
            if value_lower in {"false", "f", "0", "no", "n", "off"}:
                return False
        return bool(value)

    # def BuildCorrelationFunction(self, control: dict):

    #     try:
    #         return CorrelationFunction(control=control)
    #     except Exception:
    #         func = CorrelationFunction.__new__(CorrelationFunction)
    #         func.control = control
    #         func.c = control["run"]["cw"]
    #         func.niham = None
    #         func.green = None
    #         func.greenbare = None
    #         func.sigmah = None
    #         func.sigmaf = None
    #         func.sigmagwc = None
    #         func.ham = None
    #         func.occ = None
    #         func.vbare = None
    #         func.pol = None
    #         func.w = None
    #         func.crystal = Crystal(cry=control["crystal"])
    #         func.dlr = DLR(control["ft"])

    #         return func

    def ReadInput(self):

        loc = {}
        glob = {}
        exec(open("input.ini").read(), glob, loc)

        control = {}
        control["name"] = "control"
        control["crystal"] = {}
        control["ft"] = {}
        control["ham"] = {}
        control["run"] = {}
        control["impurity"] = copy.deepcopy(loc.get("Impurity", {}))
        inicrystal = loc["Crystal"]
        ham = loc["Hamiltonian"]
        ini = loc["Control"]
        ini["name"] = "Control"
        self.CheckKeyinString("Method", ini)
        self.CheckKeyinString("Prefix", ini)
        control["run"]["fn"] = ini.get("Prefix", "glob")
        control["run"]["method"] = ini.get("Method")
        control["run"]["mode"]   = ini.get("Mode", "FromScratch")
        mix = control["run"]["mix"] = ini.get("Mix", 0.1)
        mixing_method = ini.get("MixingMethod", "pulay")
        if self._as_bool(ini.pop("BWeissProjectFirst", False)):
            raise ValueError(
                "BWeissProjectFirst was removed: U is always mixed then projected. "
                "Remove the key and start with a new Prefix."
            )
        consistent_seed = self._as_bool(ini.get("GWEDMFTConsistentSeed", False))
        initial_bweiss = str(ini.get("GWEDMFTInitialBWeiss", "pdc")).lower()
        if initial_bweiss not in {"pdc", "bare", "wloc"}:
            raise ValueError("GWEDMFTInitialBWeiss must be 'pdc', 'bare', or 'wloc'")

        mix_rates = {}
        for input_key, run_key in _SPLIT_MIX_KEYS.items():
            default = mix_rates["mix_p"] if input_key == "MixU" else 0.1
            message = f"{input_key} must satisfy 0 < x <= 1"
            try:
                value = float(ini.get(input_key, default))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(message) from exc
            if not 0 < value <= 1:
                raise ValueError(message)
            mix_rates[run_key] = value
        control["run"].update(mix_rates)

        hdf5file = control["run"]["fn"] + ".h5"
        if os.path.exists(hdf5file):
            is_restart = control["run"]["mode"] in ("Auto", "Restart")
            missing_mix = {}
            with h5py.File(hdf5file, "r") as file:
                # The correlation-function constructor writes the init group.
                legacy_gwedmft = False
                if (control["run"]["method"] == "gw+edmft"
                        and is_restart
                        and "gwedmft" in file):
                    gwedmft_attrs = file["gwedmft"].attrs
                    saved_bweiss = gwedmft_attrs.get("gwedmft_initial_bweiss", "pdc")
                    if saved_bweiss != initial_bweiss:
                        raise RuntimeError(
                            "GWEDMFTInitialBWeiss checkpoint mismatch: "
                            f"saved {saved_bweiss!r}, requested {initial_bweiss!r}. "
                            "Use FromScratch with a new Prefix."
                        )
                    legacy_gwedmft = "gwedmft_lattice_pol_mix" not in gwedmft_attrs

                input_group = file["input"]
                d1 = self.Hdf52Dict(input_group)
                saved_control = d1.get("Control", {})
                if is_restart and self._as_bool(saved_control.get("BWeissProjectFirst", False)):
                    raise RuntimeError(
                        "This checkpoint was created with BWeissProjectFirst=True, which was removed. "
                        "Start with a new Prefix."
                    )
                if is_restart and control["run"]["method"] in ("dmft", "edmft", "gw+edmft"):
                    legacy_mix = saved_control.get("Mix", 0.1)
                    attrs = input_group.attrs
                    saved_mix = {key: float(attrs.get(key, legacy_mix)) for key in mix_rates}
                    if saved_mix != mix_rates:
                        details = ", ".join(
                            f"{name}: saved={saved_mix[key]}, requested={mix_rates[key]}"
                            for name, key in _SPLIT_MIX_KEYS.items()
                        )
                        raise RuntimeError(
                            f"Checkpoint mixing ratios differ ({details}). "
                            "Set MixSigma/MixP/MixU explicitly to the saved values "
                            "or use FromScratch with a new Prefix."
                        )
                    missing_mix = {key: value for key, value in mix_rates.items() if key not in attrs}

                if legacy_gwedmft:
                    if saved_bweiss != "pdc":
                        raise RuntimeError(
                            "This GW+EDMFT checkpoint was written before P_DC started from the "
                            "raw first iteration for 'bare'/'wloc'. Its mixing history cannot "
                            "be continued. Use FromScratch with a new Prefix."
                        )
                    try:
                        lattice_mix = float(mix)
                    except (TypeError, ValueError, OverflowError) as exc:
                        raise ValueError("Mix must be numeric") from exc
                    if mix_rates["mix_p"] != lattice_mix:
                        raise RuntimeError(
                            "This GW+EDMFT checkpoint mixed the lattice GW polarization with "
                            "Mix while P_DC used MixP. Its mixing history cannot be continued "
                            "with lattice MixP mixing. Use FromScratch with a new Prefix."
                        )
            logger.info(self.CheckInput(d1=d1, d2=loc))
            testloc = self.ChangeInput(copy.deepcopy(loc))
            if not self.CheckInput(d1=d1, d2=testloc):
                logger.error("Please change the prefix of hdf5 file")
                sys.exit()
            if missing_mix:
                with h5py.File(hdf5file, "a") as file:
                    file["input"].attrs.update(missing_mix)
        else:
            with h5py.File(hdf5file, "w") as file:
                group = file.create_group("input")
                self.Dict2Hdf5(loc, group)
                group.attrs.update(mix_rates)

        inicrystal["name"] = "Crystal"
        ham["name"] = "Hamiltonian"
        ham["OneBody"]["name"] = "OneBody"
        ham["TwoBody"]["name"] = "TwoBody"
        ham["TwoBody"]["Local"]["name"] = "Local"
        ini["name"] = "Control"

        ######## Construct Crystal Structure ########
        self.CheckKeyinString("RVec", inicrystal)
        Rvec = inicrystal["RVec"]
        self.CheckKeyinString("Basis", inicrystal)
        Basis = inicrystal["Basis"]
        CorF = inicrystal.get("CorF", "F")
        Nspin = inicrystal.get("NSpin", 1)
        SOC = inicrystal.get("SOC", False)
        self.CheckKeyinString("KGrid", inicrystal)
        KGrid = inicrystal["KGrid"]
        self.CheckKeyinString("NElec", inicrystal)
        NElec = inicrystal["NElec"]
        control["crystal"]["RVec"] = Rvec
        control["crystal"]["CorF"] = CorF
        control["crystal"]["Basis"] = Basis
        control["crystal"]["NSpin"] = Nspin
        control["crystal"]["SOC"] = SOC
        control["crystal"]["KGrid"] = KGrid
        control["crystal"]["NElec"] = NElec
        # control["crystal"]["orbital"] = orboption

        ######## Construct One-Body Hamiltonian ########
        self.CheckKeyinString("OneBody", ham)
        self.CheckKeyinString("Hopping", ham["OneBody"])
        self.CheckKeyinString("Onsite", ham["OneBody"])
        self.CheckKeyinString("TwoBody", ham)
        self.CheckKeyinString("Local", ham["TwoBody"])
        self.CheckKeyinString("Parameter", ham["TwoBody"]["Local"])

        control["ham"]["onebody"] = copy.deepcopy(ham["OneBody"])

        ######## Construct Two-Body Hamiltonian ########
        control["ham"]["twobody"] = copy.deepcopy(ham["TwoBody"])


        ######## Check the method ########

        control["run"]["MixingMethod"] = mixing_method
        if "MinSCF" in ini:
            min_scf = int(ini["MinSCF"])
        elif str(control["run"]["MixingMethod"]).lower() == "pulay":
            min_scf = 5
        else:
            min_scf = 1
        control["run"]["MinSCF"] = min_scf
        control["run"]["min_iter"] = min_scf
        control["run"]["NPulay"] = int(ini.get("NPulay", min_scf))
        control["run"]["mixing_method"] = control["run"]["MixingMethod"]
        control["run"]["npulay"] = control["run"]["NPulay"]
        control["run"]["nscf"] = ini.get("NSCF", _DEFAULT_NSCF)
        control["run"]["cw"] = ini.get("ConstantW", 1.0)
        mu_search_ecut = float(ini.get("MuSearchEcut", ini.get("Ecut", 10.0)))
        control["run"]["Ecut"] = mu_search_ecut
        control["run"]["MuSearchEcut"] = mu_search_ecut
        control["run"]["mu_search_ecut"] = mu_search_ecut
        control["run"]["MuSearchMode"] = ini.get("MuSearchMode", "reference_nearest")
        control["run"]["mu_search_mode"] = str(control["run"]["MuSearchMode"]).lower()
        control["run"]["MuSearchScanPoints"] = int(ini.get("MuSearchScanPoints", 41))
        control["run"]["mu_search_scan_points"] = control["run"]["MuSearchScanPoints"]
        control["run"]["MuSearchMaxIter"] = int(ini.get("MuSearchMaxIter", 1000))
        control["run"]["mu_search_max_iter"] = control["run"]["MuSearchMaxIter"]
        control["run"]["MuSearchDensityTol"] = float(ini.get("MuSearchDensityTol", 1.0e-7))
        control["run"]["mu_search_density_tol"] = control["run"]["MuSearchDensityTol"]
        control["run"]["SigImpGuard"] = self._as_bool(ini.get("SigImpGuard", True))
        control["run"]["sigimp_guard"] = control["run"]["SigImpGuard"]
        control["run"]["ChiEquivAverage"] = self._as_bool(ini.get("ChiEquivAverage", False))
        control["run"]["chi_equiv_average"] = control["run"]["ChiEquivAverage"]
        control["run"]["UOffZero"] = self._as_bool(ini.get("UOffZero", False))
        control["run"]["u_off_zero"] = control["run"]["UOffZero"]
        control["run"]["BosonCausalProjection"] = self._as_bool(ini.get("BosonCausalProjection", True))
        control["run"]["boson_causal_projection"] = control["run"]["BosonCausalProjection"]
        control["run"]["GWEDMFTConsistentSeed"] = consistent_seed
        control["run"]["gwedmft_consistent_seed"] = consistent_seed
        control["run"]["GWEDMFTInitialBWeiss"] = initial_bweiss
        control["run"]["SigImpGuardMode"] = str(
            ini.get("SigImpGuardMode", "fallback_previous")
        ).lower()
        control["run"]["sigimp_guard_mode"] = control["run"]["SigImpGuardMode"]
        control["run"]["SigImpGuardImTol"] = float(
            ini.get("SigImpGuardImTol", 1.0e-10)
        )
        control["run"]["sigimp_guard_im_tol"] = control["run"]["SigImpGuardImTol"]
        control["run"]["SigImpGuardLowFreqPoints"] = int(
            ini.get("SigImpGuardLowFreqPoints", 80)
        )
        control["run"]["sigimp_guard_low_freq_points"] = control["run"][
            "SigImpGuardLowFreqPoints"
        ]
        control["run"]["MeasurementTime"] = int(ini.get("MeasurementTime", 30))
        control["run"]["measurement_time"] = control["run"]["MeasurementTime"]
        control["run"]["ThermalisationTime"] = int(
            ini.get("ThermalisationTime", 5)
        )
        control["run"]["thermalisation_time"] = control["run"][
            "ThermalisationTime"
        ]
        for key in ("CTQMCMPIRanks", "MeasureMPIRanks"):
            value = ini.get(key, 64)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
            control["run"][key] = value

        # ---- Legacy / removed key deprecation warnings -----------------
        # Keys here are dropped — they are NOT copied into control['run'].
        # Both CamelCase (input.ini style) and snake_case variants are
        # warned so users who write either form get feedback.
        _REMOVED_INPUT_KEYS = {
            "DMFTTol":          "tol_d<Name>_abs/_rel",
            "dmft_tol":         "tol_d<Name>_abs/_rel",
            "ConvergenceMode":  "(removed; delta criteria are mandatory)",
            "convergence_mode": "(removed; delta criteria are mandatory)",
            "TolG":             "tol_dGLoc_abs",
            "tol_G":            "tol_dGLoc_abs",
        }

        # ---- Convergence-related ingestion -----------------------------
        # All tolerance keys (`tol_d<Name>_abs/_rel`, `tol_<A>_<B>_abs`)
        # are copied verbatim into control['run']. Convergence treats
        # missing keys leniently (test becomes observational).
        # Removed keys are skipped so they don't trigger Convergence's
        # _MIN_DEFENSE_REMOVED_KEYS guard.
        for k, v in ini.items():
            if not isinstance(k, str):
                continue
            if k in _REMOVED_INPUT_KEYS:
                continue
            if k.startswith("tol_"):
                control["run"][k] = v
        gwedmft = control["run"]["method"] == "gw+edmft"
        g_tol_keys = (("tol_dG_abs", "tol_dG_rel") if gwedmft else
                      ("tol_dGLoc_abs", "tol_dGLoc_rel", "tol_GLoc_GImp_abs"))
        w_tol_keys = (("tol_dW_abs", "tol_dW_rel") if gwedmft else
                      ("tol_dWLoc_abs", "tol_dWLoc_rel"))
        for shortcut in ("TolerenceG", "ToleranceG"):
            if shortcut in ini:
                for key in g_tol_keys:
                    control["run"].setdefault(key, ini[shortcut])
                break
        if "ToleranceW" in ini:
            for key in w_tol_keys:
                control["run"].setdefault(key, ini["ToleranceW"])
        if "convergence_hdf5_group" in ini:
            control["run"]["convergence_hdf5_group"] = ini["convergence_hdf5_group"]
        _LEGACY_TOL_KEYS = {
            "tol_f":        "tol_dF_abs",
            "tol_b":        "tol_dB_abs",
            "tol_mu":       "tol_dmu_abs",
            "tol_dG_abs":   "tol_dGLoc_abs",
            "tol_dG_rel":   "tol_dGLoc_rel",
            "tol_dsig_abs": "(SigH/F/C convergence tests removed)",
            "tol_dsig_rel": "(SigH/F/C convergence tests removed)",
            "tol_dmu":      "tol_dmu_abs",
        }
        for old, hint in _REMOVED_INPUT_KEYS.items():
            if old in ini:
                logger.warning(
                    f"input.ini key '{old}' is deprecated and ignored. "
                    f"Use {hint} in the Control section instead."
                )
        for old, hint in _LEGACY_TOL_KEYS.items():
            if gwedmft and old in ("tol_dG_abs", "tol_dG_rel"):
                continue
            if old in ini:
                logger.warning(
                    f"input.ini Control key '{old}' is deprecated. "
                    f"Rename to '{hint}'."
                )

        # CheckKeyinString("MatsubaraMesh",ini)
        cutoff = ini.get("MatsubaraCutOff", 50)
        kb = 8.6173303 * 10**-5
        if ("T" not in ini) and ("beta" not in ini):
            logger.error("missing T and beta in '" + ini["name"])
            sys.exit()
        if ("T" not in ini) and ("beta" in ini):
            beta = ini.get("beta", 100)
            T = 1 / (beta * kb)
        if ("T" in ini) and ("beta" not in ini):
            T = ini.get("T", 300)
            beta = 1 / (T * kb)

        control["ft"]["T"] = T
        control["ft"]["beta"] = beta
        control["ft"]["cutoff"] = cutoff
        for name, alias, divisor, minimum in (
            ("GreenCutoff", "green_cutoff", 100, math.pi / beta),
            ("SusceptibilityCutoff", "susceptibility_cutoff", 50, 2 * math.pi / beta),
        ):
            value = ini.get(name, cutoff / divisor)
            message = (
                f"{name}={value!r} must be finite and positive, in "
                f"[{minimum}, {cutoff}] eV (MatsubaraCutOff={cutoff} eV)"
            )
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ValueError(message) from None
            if not math.isfinite(value) or not (0 < value and minimum <= value <= cutoff):
                raise ValueError(message)
            control["run"][name] = value
            control["run"][alias] = value
        control["ft"]["symmetry"] = ini.get("BosonSymmetry", True)
        control["ft"]["fermion_symmetry"] = ini.get("FermionSymmetry", True)
        control["ft"]["eps"] = ini.get("DLREps", 1e-12)

        self.control = control

        return None

    def Dict2Hdf5(self, d: dict, h5file: h5py.File):
        for key, value in d.items():
            if isinstance(value, dict):
                group = h5file.create_group(str(key))
                # pprint.pprint(key,value)
                self.Dict2Hdf5(value, group)
            elif isinstance(value, list):
                h5file[str(key)] = str(value)
            else:
                h5file[str(key)] = value

        return None

    def Hdf52Dict(self, h5file: h5py.File):
        def LoadDict(group: h5py.File):
            d = {}
            for key, item in group.items():
                if isinstance(item, h5py.Group):
                    d[key] = LoadDict(item)
                else:
                    if isinstance(item[()], bytes):
                        d[key] = str(item[()], "utf-8")
                    else:
                        d[key] = item[()]
            for key, item in group.attrs.items():
                d[key] = item
            return d

        return LoadDict(h5file)

    def CheckInput(self, d1: dict, d2: dict):
        """
        Compare the input file
        d1 : already saved input file
        d2 : new input file
        """

        for key, value in d2.items():

            if isinstance(value, dict):
                # self.CheckInput()
                self.CheckInput(d1[str(key)], d2[key])
            else:
                val1 = d1[str(key)]
                val2 = d2[key]
                if isinstance(val1, bytes):
                    if str(val1, "utf-8") == str(val2):
                        return True
                    else:
                        logger.warning(f"{key} {val1} {val2}")
                        return False
                else:
                    if str(val1) == str(val2):
                        return True
                    else:
                        if key == "Method":
                            continue
                        else:
                            logger.warning(f"{key} {val1} {val2}")
                            return False

    def ChangeInput(self, d: dict):

        dtemp = {}
        for key, val in d.items():
            if isinstance(val, dict):
                valtemp = self.ChangeInput(val)
                dtemp[str(key)] = valtemp
            else:
                if isinstance(val, list):
                    dtemp[str(key)] = str(val)
                else:
                    dtemp[str(key)] = val
        return dtemp

    def CompareDict(self, d1: dict, d2: dict):

        check = []
        requested = d2.get("Control", {})
        method = requested.get("Method")
        restarting = requested.get("Mode") in ("Auto", "Restart")
        mix_restart = method in ("dmft", "edmft", "gw+edmft") and restarting
        local_restart = mix_restart and method != "gw+edmft"
        if local_restart:
            saved = d1.get("Control", {})
            if saved.get("Method") != method:
                return [0]
            old_limit = saved.get("NSCF", _DEFAULT_NSCF)
            new_limit = requested.get("NSCF", _DEFAULT_NSCF)
            if old_limit != new_limit and not (
                isinstance(old_limit, Integral) and not isinstance(old_limit, bool)
                and isinstance(new_limit, Integral) and not isinstance(new_limit, bool)
                and new_limit > old_limit
            ):
                return [0]

        for key in d2.keys():
            for key2 in d2[key].keys():
                if key2 in ("Method", "Mode") or (
                    key == "Control" and key2 in ("CTQMCMPIRanks", "MeasureMPIRanks")
                ):
                    continue
                elif local_restart and key == "Control" and key2 == "NSCF":
                    continue
                elif mix_restart and key == "Control" and key2 in _SPLIT_MIX_KEYS:
                    # ReadInput already compared the effective ratios.
                    continue
                elif (method == "gw+edmft" and restarting and key == "Control"
                      and key2 == "GWEDMFTInitialBWeiss"):
                    # ReadInput validates the checkpoint attribute instead.
                    continue
                elif (method in ("edmft", "gw+edmft") and restarting and key == "Control"
                      and key2 == "BosonCausalProjection"):
                    # CorrelationFunction checks the effective value against the checkpoint.
                    continue
                elif key not in d1 or key2 not in d1[key] or d1[key][key2] == d2[key][key2]:
                    check.append(1)
                else:
                    check.append(0)
        return check

    def CheckInput(self, d1: dict, d2: dict):

        checklist = self.CompareDict(d1, d2)
        check = True
        if 0 in checklist:
            check = False

        return check

    def RunDiagE(self):

        control = self.control
        func = CorrelationFunction(control)

        method = control["run"]["method"]

        if method == "tb":
            logger.info("Tight-Binding calculation start")
            func.TightBinding()
            logger.info("Tight-Binding calculation finish")
        if method == "hf":
            logger.info("Hartree-Fock calculation start")


            start = time.time()
            func.HartreeFock()
            end = time.time()
            logger.info("Hartree-Fock calculation finish")
            delta = datetime.timedelta(seconds=(end - start))
            logger.info(f"Hartree-Fock loop time = {delta}")

        if method == "gw":
            logger.info("GW calculation start")


            start = time.time()
            func.GWApproximation()
            end = time.time()
            logger.info("GW calculation finish")
            delta = datetime.timedelta(seconds=(end - start))
            logger.info(f"GW loop time = {delta}")

        if method == "dmft":
            logger.info("DMFT calculation start")


            start = time.time()
            func.DMFT()
            end = time.time()
            logger.info("DMFT calculation finish")
            delta = datetime.timedelta(seconds=(end - start))
            logger.info(f"DMFT loop time = {delta}")

        if method == "edmft":
            logger.info("EDMFT calculation start")


            start = time.time()
            func.EDMFT()
            end = time.time()
            logger.info("EDMFT calculation finish")
            delta = datetime.timedelta(seconds=(end - start))
            logger.info(f"EDMFT loop time = {delta}")

        if method == "gw+edmft":
            logger.info("GW+EDMFT calculation start")
            start = time.time()
            func.GWEDMFT()
            end = time.time()
            logger.info("GW+EDMFT calculation finish")
            delta = datetime.timedelta(seconds=(end - start))
            logger.info(f"GW+EDMFT loop time = {delta}")

        

        return None
