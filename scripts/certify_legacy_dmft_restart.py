#!/usr/bin/env python3
"""Certify a local 0213c56 DMFT/EDMFT restart copy; dry-run unless --apply."""
import argparse
import json
from pathlib import Path
import re

import h5py
import numpy as np

from QAssemble.Run import Run
from QAssemble.utility.Bare import Bare
from QAssemble.utility.DLR import DLR
from QAssemble.utility.HDF5 import IO


LEGACY_SHA = "0213c56566290af2707025bd0a23b51f7cb44dd5"
# G0 is a direct resolvent. The paired transforms sum/fit over many nodes,
# so allow more cross-platform double-precision roundoff for them.
RESOLVENT_TOL = 1e-11
TRANSFORM_TOL = 1e-9


def _fourier_control(control):
    ft = {
        "cutoff": control.get("MatsubaraCutOff", 50),
        "symmetry": control.get("BosonSymmetry", True),
        "fermion_symmetry": control.get("FermionSymmetry", True),
        "eps": control.get("DLREps", 1e-12),
    }
    thermal = [key for key in ("beta", "T") if key in control]
    if len(thermal) != 1:
        raise ValueError("checkpoint must specify exactly one of beta or T")
    return {**ft, thermal[0]: control[thermal[0]]}


def _compare(actual, saved, name, tol):
    if actual.shape != saved.shape or not np.isfinite(actual).all() or not np.isfinite(saved).all():
        raise ValueError(f"{name}: incompatible shape or non-finite evidence")
    error = float(np.max(np.abs(actual - saved)))
    limit = tol * max(1.0, float(np.max(np.abs(saved))))
    if error > limit:
        raise ValueError(f"{name}: max |difference|={error:.6g} exceeds {limit:.6g}")
    return {"max_abs_error": error, "limit": limit}


def _require_source(log_path, method, prefix):
    stamps = re.findall(r"^QASSEMBLE_SOURCE=\S+ SHA=([0-9a-f]{40}) METHOD=(\S+)\s*$",
                        log_path.read_text(), flags=re.MULTILINE)
    if not stamps or set(stamps) != {(LEGACY_SHA, method)}:
        raise ValueError(f"source log must certify {method} at {LEGACY_SHA}")
    if not re.search(rf"(?:^|_){LEGACY_SHA[:7]}(?:_|$)", prefix):
        raise ValueError("archived Prefix does not identify the legacy commit")


def _dataset(group, name):
    obj = group.get(name)
    if not isinstance(obj, h5py.Dataset):
        raise ValueError(f"missing checkpoint evidence {group.name}/{name}")
    return obj


def _local_groups(group, stem, iteration):
    prefix = f"{stem}.{iteration}."
    return {name[len(prefix):]: val for name, val in group.items()
            if name.startswith(prefix) and not name.endswith("_uniform")}


def _interpolation_metric(group, name, dlr, sign):
    source = _dataset(group, name)[()]
    uniform = _dataset(group, name + "_uniform")[()]
    actual = dlr.MatsubaraDLR2UniformGrid(source, sign=sign)
    return _compare(actual, uniform, name, TRANSFORM_TOL)


def _collect_evidence(file, reference, source_log):
    read_input = Run.__new__(Run).Hdf52Dict
    inputs = read_input(file["input"])
    ref_inputs = read_input(reference["input"])
    control = inputs["Control"]
    method = control.get("Method")
    if method not in ("dmft", "edmft"):
        raise ValueError("only a legacy DMFT or EDMFT checkpoint is eligible")
    _require_source(source_log, method, control["Prefix"])
    group = file[method]
    if "basis_fingerprint" in group.attrs:
        raise ValueError("checkpoint already has a fingerprint; use normal strict restart")
    if ref_inputs["Control"].get("Method") != "gw+edmft":
        raise ValueError("reference must be a sibling GW+EDMFT checkpoint")
    for section in ("Crystal", "Hamiltonian", "Impurity"):
        if inputs[section] != ref_inputs[section]:
            raise ValueError(f"reference checkpoint has a different {section} input")
    ft = _fourier_control(control)
    if ft != _fourier_control(ref_inputs["Control"]):
        raise ValueError("reference and legacy DLR inputs differ")
    dlr = DLR(ft)
    IO.CheckBasisFingerprint(reference, "gwedmft", dlr)

    h0 = _dataset(file, "init/H0/h0k")[()]
    g0 = _dataset(file, "init/G0/g0kf")[()]
    _compare(h0, _dataset(reference, "init/H0/h0k")[()], "sibling H0", RESOLVENT_TOL)
    evidence = {"G0": _compare(Bare.FLatFreq(dlr.omega, h0), g0, "G0", RESOLVENT_TOL)}
    saves = [int(key[4:]) for key in group["G"] if re.fullmatch(r"gkf\.[1-9]\d*", key)]
    if not saves:
        raise ValueError("no numbered lattice Green checkpoint")
    last = max(saves)
    for iteration in range(max(1, last - 1), last + 1):
        if _dataset(group, f"G/gkf.{iteration}").shape != g0.shape:
            raise ValueError(f"G/gkf.{iteration} does not match saved G0 shape")
        mu = _dataset(group, f"G/mu.{iteration}")[()]
        if np.size(mu) != 1 or not np.isfinite(mu).all():
            raise ValueError(f"G/mu.{iteration} is not one finite chemical potential")
        green = _local_groups(group["GImp"], "gimp", iteration)
        if not green:
            raise ValueError(f"missing iteration {iteration} impurity Green")
        for key, target in green.items():
            # GImp.Cal keeps the measured positive grid and fits G with M1=I.
            data = _dataset(group, f"GImp/gimp.{iteration}.{key}_uniform")[()]
            uniform = dlr.MatsubaraAddNegativeFrequency(data)
            m1 = np.broadcast_to(np.eye(data.shape[0])[:, :, None], uniform.shape[:-1])
            actual = dlr.MatsubaraUniformGrid2DLR(uniform, highzero=True, m1=m1)
            evidence[target.name] = _compare(actual, target[()], target.name, TRANSFORM_TOL)
            for subgroup, stem in (("SigHImp", "sighimp"), ("SigFImp", "sigfimp")):
                _dataset(group, f"{subgroup}/{stem}.{iteration}.{key}")
            # SigCImp.Mixing regenerates the stored uniform grid after mixing.
            name = f"SigCImp/sigimp.{iteration}.{key}"
            evidence[name] = _interpolation_metric(group, name, dlr, sign=-1)
            if method == "edmft":
                _dataset(group, f"W/wkf.{iteration}")
                _dataset(group, f"PImp/pimp.{iteration}.{key}")
                for subgroup, stem in (("Chi", "chi"), ("WImp", "wimp")):
                    name = f"{subgroup}/{stem}.{iteration}.{key}"
                    # Both Chi and WImp save the interpolation of their DLR output.
                    evidence[name] = _interpolation_metric(group, name, dlr, sign=1)
    return dlr, {
        "method": method, "legacy_source_commit": LEGACY_SHA, "checkpoint_iteration": last,
        "metrics": evidence, "basis_fingerprint": IO.BasisFingerprint(dlr),
    }


def _identity(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def certify(checkpoint, sibling, source_log, *, apply=False):
    """Validate archived data and, only if requested, write the standard fingerprint."""
    checkpoint, sibling, source_log = map(Path, (checkpoint, sibling, source_log))
    original = (_identity(checkpoint), _identity(sibling))
    if checkpoint.samefile(sibling):
        raise ValueError("checkpoint and sibling must be separate files")
    with (h5py.File(checkpoint, "r", locking=False) as file,
          h5py.File(sibling, "r", locking=False) as reference):
        dlr, report = _collect_evidence(file, reference, source_log)
    if (_identity(checkpoint), _identity(sibling)) != original:
        raise ValueError("checkpoint or sibling changed during certification")
    if apply:
        with h5py.File(checkpoint, "r+") as file:
            group = report["method"]
            if "basis_fingerprint" in file[group].attrs:
                raise ValueError("checkpoint acquired a fingerprint during certification")
            IO.WriteBasisFingerprint(file, group, dlr)
            IO.CheckBasisFingerprint(file, group, dlr)
    report["applied"] = apply
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="local legacy HDF5 copy")
    parser.add_argument("--sibling", type=Path, required=True, help="sibling GW+EDMFT HDF5 with fingerprint")
    parser.add_argument("--source-log", type=Path, required=True, help="archived Slurm log confirming source SHA and method")
    parser.add_argument("--apply", action="store_true", help="write the fingerprint to the local checkpoint copy")
    args = parser.parse_args()
    try:
        report = certify(args.checkpoint, args.sibling, args.source_log, apply=args.apply)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        parser.exit(1, f"Certification refused: {exc}\n")
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
