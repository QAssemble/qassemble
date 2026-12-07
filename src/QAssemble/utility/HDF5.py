import hashlib
import json
import logging
import os

import h5py
import numpy as np

logger = logging.getLogger("QAssemble")


class IO:
    """Small HDF5 IO helpers used by QAssemble objects."""

    @staticmethod
    def Group(handle, *path):
        """Return a nested HDF5 group, creating missing groups."""
        if handle is None:
            raise ValueError("HDF5 handle is required")
        if not path:
            raise ValueError("HDF5 group path is required")

        group = handle
        for name in path:
            if name is None:
                raise ValueError("HDF5 group path cannot contain None")
            group = group.require_group(str(name))
        return group

    @staticmethod
    def CreateDataset(group, name: str, data, dtype=None):
        """Create or replace a dataset in an HDF5 group."""
        if name in group:
            del group[name]
        if dtype is None:
            return group.create_dataset(name, data=data)
        return group.create_dataset(name, data=data, dtype=dtype)

    @staticmethod
    def BasisFingerprint(dlr) -> dict:
        """Identify the actual transform grids before reusing SCF history."""
        fingerprint = {
            "version": 1,
            "beta": float(dlr.beta), "cutoff": float(dlr.cutoff),
            "lambda_F": float(dlr.lambF), "lambda_B": float(dlr.lambB),
            "eps_F": float(dlr.dF.eps), "eps_B": float(dlr.dB.eps),
            "fermion_symmetry": bool(dlr.fermion_symmetry),
            "boson_symmetry": bool(dlr.symmetry),
            "rank_F": int(dlr.dF.rank), "rank_B": int(dlr.dB.rank),
        }
        for name in ("tauF", "omega", "tauB", "nu"):
            nodes = np.asarray(getattr(dlr, name), dtype="<f8")
            fingerprint[f"{name}_sha256"] = hashlib.sha256(nodes.tobytes()).hexdigest()
        return fingerprint

    @staticmethod
    def WriteBasisFingerprint(handle, group, dlr):
        IO.Group(handle, group).attrs["basis_fingerprint"] = json.dumps(
            IO.BasisFingerprint(dlr), sort_keys=True)

    @staticmethod
    def CheckBasisFingerprint(handle, group, dlr):
        saved = handle[group].attrs.get("basis_fingerprint") if group in handle else None
        expected = json.dumps(IO.BasisFingerprint(dlr), sort_keys=True)
        if saved != expected:
            reason = "missing" if saved is None else "mismatched"
            method = group.upper() if group in ("dmft", "edmft") else "GW+EDMFT"
            raise RuntimeError(
                f"{method} {reason} DLR basis fingerprint: fresh start required "
                "with a new Prefix; checkpoint grids and mixing history cannot be reused."
            )

    @staticmethod
    def LastCompleteIteration(hdf5file, group, keys, itermax) -> int:
        """Return the end of the contiguous, fully saved SCF iterations."""
        if not os.path.exists(hdf5file):
            return 0
        local_scf = group in ("dmft", "edmft")
        impurity_outputs = (
            ("GImp", "gimp"), ("SigHImp", "sighimp"),
            ("SigFImp", "sigfimp"), ("SigCImp", "sigimp"),
        )
        if group != "dmft":
            impurity_outputs += (("Chi", "chi"), ("PImp", "pimp"), ("WImp", "wimp"))
        if not local_scf:
            impurity_outputs += (("GLoc", "gloc"), ("WLoc", "wloc"), ("SigFLoc", "sigfdc"))
        try:
            with h5py.File(hdf5file, "r") as handle:
                if group not in handle:
                    return 0
                if local_scf and not isinstance(handle[group], h5py.Group):
                    raise ValueError(f"{group}: restart checkpoint is not an HDF5 group")
                if local_scf:
                    itermax = min(itermax, handle[group].attrs.get("last_complete_iteration", itermax))
                last = 0
                for iteration in range(1, int(itermax) + 1):
                    paths = [
                        f"{group}/G/gkf.{iteration}",
                        f"{group}/G/mu.{iteration}",
                    ]
                    if group != "dmft":
                        paths.append(f"{group}/W/wkf.{iteration}")
                    if not local_scf:
                        paths.extend((
                            f"{group}/SigH/sigh_mixed.k.{iteration}",
                            f"{group}/SigF/sigf_mixed.k.{iteration}",
                        ))
                    for key in keys:
                        paths.extend(
                            f"{group}/{subgroup}/{stem}.{iteration}.{key}"
                            for subgroup, stem in impurity_outputs
                        )
                        if local_scf:
                            # These local projections belong to the input of this iteration.
                            paths.append(f"{group}/GLoc/gloc.{iteration - 1}.{key}")
                            if group == "edmft":
                                paths.extend((
                                    f"{group}/WLoc/wloc.{iteration - 1}.{key}",
                                    f"{group}/BWeiss/bweiss.{iteration}.{key}_correlated",
                                ))
                    if not all(path in handle and isinstance(handle[path], h5py.Dataset)
                               for path in paths):
                        break
                    last = iteration
                return last
        except OSError as exc:
            if local_scf:
                raise
            logger.warning("[restart] cannot inspect %s: %s", hdf5file, exc)
            return 0

    @staticmethod
    def AlignMixingHistory(hdf5file, group, keys, resume_iter):
        """Keep histories at the resume point; reset only torn components."""
        saved_folds = {}
        if group in ("dmft", "edmft"):
            saved_folds = {
                "sighimp": ("SigHImp", "sighimp", ""),
                "sigimp": ("SigCImp", "sigimp", ""),
            }
            if group == "edmft":
                saved_folds.update({
                    "pimp": ("PImp", "pimp", ""),
                    "bweiss": ("BWeiss", "bweiss", "_correlated"),
                })
            components = {str(key): saved_folds for key in keys}
        else:
            components = {
                "global": ("sigh", "sigf", "siggwc", "pol"),
                **{str(key): (
                    "sigfdc", "siggwcdc", "pdc", "bweiss",
                    "sighimp", "sigfimp", "sigimp", "pimp",
                ) for key in keys},
            }
        actions = {}
        with h5py.File(hdf5file, "a") as handle:
            for key, names in components.items():
                for name in names:
                    path = f"{group}/Mixing/{key}/{name}"
                    component = handle.get(path)
                    last_iter = None if component is None else component.attrs.get("last_iter")
                    snapshot_name = f"last.{resume_iter}"
                    snapshot = None if component is None else component.get(snapshot_name)
                    has_snapshot = isinstance(snapshot, h5py.Dataset)
                    fold = snapshot if has_snapshot else None
                    if fold is None and name in saved_folds:
                        subgroup, stem, suffix = saved_folds[name]
                        saved = handle.get(f"{group}/{subgroup}/{stem}.{resume_iter}.{key}{suffix}")
                        if isinstance(saved, h5py.Dataset):
                            fold = saved
                    if component is None and fold is None:
                        action = "absent"
                    elif (component is not None and "last" in component and last_iter is not None
                          and int(last_iter) == resume_iter
                          and (fold is None or np.array_equal(component["last"][()], fold[()]))):
                        action = "kept"
                    elif fold is not None:
                        if component is None:
                            component = IO.Group(handle, group, "Mixing", key, name)
                        value = fold[()]
                        IO._write_mixing_dataset(component, "last", value)
                        if not has_snapshot:
                            IO._write_mixing_dataset(component, snapshot_name, value)
                        component.attrs["last_iter"] = resume_iter
                        component.attrs["shape"] = np.asarray(value.shape, dtype=np.int64)
                        for child in list(component):
                            if (child.startswith("last.") and child[5:].isdigit()
                                    and int(child[5:]) > resume_iter):
                                del component[child]
                        for history in ("input_history", "residual_history"):
                            if history in component:
                                del component[history]
                            component.require_group(history)
                        component.attrs["num_history"] = 0
                        component.attrs["next_slot"] = 0
                        action = "rewound"
                    elif "last" not in component:
                        action = "absent"
                    else:
                        IO._reset_mixing_component(component)
                        for attr in ("last_iter", "num_history", "next_slot", "shape"):
                            component.attrs.pop(attr, None)
                        action = "reset"
                    actions[f"{key}/{name}"] = action
                    log = logger.warning if action == "reset" else logger.info
                    log("[restart] mixing %s last_iter=%s action=%s%s", path,
                        last_iter, action,
                        "; next iteration will pass UNMIXED" if action == "reset" else "")
        return actions

    @staticmethod
    def MixComponent(
        hdf5file: str,
        group: str,
        key,
        component: str,
        value,
        iter: int,
        mix: float,
        method: str,
        npulay: int,
        mixer,
        seed=None,
    ) -> np.ndarray:
        """Mix using persisted history or an explicit first-iteration seed."""
        if hdf5file is None:
            raise ValueError("MixComponent requires hdf5file")
        if group is None:
            raise ValueError("MixComponent requires group")
        if key is None:
            raise ValueError("MixComponent requires key")
        if component is None:
            raise ValueError("MixComponent requires component")
        if mixer is None:
            raise ValueError("MixComponent requires mixer")
        if iter is None:
            raise ValueError("MixComponent requires iter")
        if int(iter) <= 0:
            raise ValueError("iter must be positive")
        if mix is None:
            raise ValueError("MixComponent requires mix")
        if not (0.0 < float(mix) <= 1.0):
            raise ValueError("mix must satisfy 0 < mix <= 1")

        method = str(method).lower()
        if method not in {"linear", "pulay"}:
            raise ValueError(f"Unknown mixing method: {method}")

        npulay = int(npulay)
        if npulay < 1:
            raise ValueError("npulay must be positive")

        fnew = IO._as_mixing_array(component, value)
        shape = tuple(fnew.shape)
        initial = fnew
        if int(iter) == 1 and seed is not None:
            fold = IO._as_mixing_array(f"{component} seed", seed)
            if fold.shape != shape:
                raise ValueError(
                    f"{component} seed shape mismatch: expected {shape}, got {fold.shape}"
                )
            initial = mixer(method="linear", mix=float(mix), fnew=fnew, fold=fold)

        # After the first iteration the file must already hold the mixing
        # history.  Mode "a" would otherwise create an empty one and every call
        # would silently fall through to the reset branch below, returning the
        # input unmixed -- which is exactly how a relative hdf5file combined
        # with a per-iteration os.chdir used to disable mixing entirely.
        if int(iter) > 1 and not os.path.exists(hdf5file):
            raise ValueError(
                f"MixComponent: hdf5file does not exist at iter={int(iter)}: "
                f"{hdf5file!r} (cwd={os.getcwd()!r}). The mixing history would "
                f"be lost; pass an absolute path."
            )

        with h5py.File(hdf5file, "a") as handle:
            comp_group = IO.Group(handle, group, "Mixing", key, component)
            comp_group.attrs["method"] = method
            comp_group.attrs["npulay"] = npulay
            # Mark this component before Pulay can overwrite a history slot.
            comp_group.attrs["last_iter"] = int(iter)

            if int(iter) == 1 or "last" not in comp_group:
                if int(iter) != 1:
                    logger.warning(
                        f"[mixing] {key}/{component} iter={int(iter)}: no stored "
                        f"'last' in {hdf5file!r}; resetting history and passing "
                        f"the input through UNMIXED"
                    )
                elif seed is not None:
                    logger.info(
                        f"[mixing] {key}/{component} iter=1: seeded linear "
                        f"mix={float(mix)} applied; history reset"
                    )
                else:
                    logger.info(
                        f"[mixing] {key}/{component} iter=1: history reset "
                        f"(first iteration is never mixed)"
                    )
                IO._reset_mixing_component(comp_group)
                IO._write_mixing_attrs(
                    comp_group,
                    shape=shape,
                    iter=int(iter),
                    num_history=0,
                    next_slot=0,
                )
                IO._write_mixing_last(comp_group, initial, iter, npulay)
                return initial.copy(order="F")

            stored_shape = tuple(int(x) for x in comp_group.attrs.get("shape", []))
            if stored_shape and stored_shape != shape:
                raise ValueError(
                    f"{component} shape mismatch: HDF5 has {stored_shape}, got {shape}"
                )

            fold = np.asarray(comp_group["last"][()], dtype=np.complex128)
            if fold.shape != shape:
                raise ValueError(
                    f"{component} last shape mismatch: expected {shape}, got {fold.shape}"
                )

            if method == "linear":
                mixed = mixer(method=method, mix=float(mix), fnew=fnew, fold=fold)
                IO._write_mixing_attrs(comp_group, shape=shape, iter=int(iter))
                IO._write_mixing_last(comp_group, mixed, iter, npulay)
                logger.info(
                    f"[mixing] {key}/{component} iter={int(iter)}: linear "
                    f"mix={float(mix)} applied"
                )
                return mixed

            residual = np.asfortranarray(fnew - fold)
            IO._append_mixing_history(
                comp_group,
                fold=fold,
                residual=residual,
                npulay=npulay,
            )
            inputs, residuals = IO._read_mixing_history(comp_group, npulay=npulay)
            mixed = mixer(
                method=method,
                mix=float(mix),
                fnew=fnew,
                fold=fold,
                inputs=inputs,
                residuals=residuals,
            )
            IO._write_mixing_attrs(comp_group, shape=shape, iter=int(iter))
            IO._write_mixing_last(comp_group, mixed, iter, npulay)
            logger.info(
                f"[mixing] {key}/{component} iter={int(iter)}: pulay "
                f"mix={float(mix)} applied with num_history="
                f"{int(comp_group.attrs.get('num_history', 0))}/{npulay}"
            )
            return mixed

    @staticmethod
    def ReadProjectionCache(hdf5file, group, subgroup, name, expected_shape=None):
        """Read a causal-projection cache dataset; never raises.

        Returns ``None`` when the file, group, or dataset is missing, or when
        the stored shape does not match ``expected_shape`` (a restart with a
        different orbital count or DLR rank leaves stale caches behind; those
        are ignored with a warning, mirroring FullGWEDMFT's optional reads).
        """
        if hdf5file is None or group is None or subgroup is None or name is None:
            return None
        if not os.path.exists(hdf5file):
            return None
        try:
            with h5py.File(hdf5file, "r") as handle:
                path = f"{group}/{subgroup}/{name}"
                if path not in handle:
                    return None
                arr = np.asarray(handle[path][()], dtype=np.complex128)
        except OSError:
            return None
        if expected_shape is not None and arr.shape != tuple(expected_shape):
            logger.warning(
                f"[causal-cache] {group}/{subgroup}/{name} shape={arr.shape} "
                f"expected={tuple(expected_shape)}: ignored_shape_mismatch"
            )
            return None
        return np.asfortranarray(arr)

    @staticmethod
    def WriteProjectionCache(hdf5file, group, subgroup, name, value) -> None:
        """Write a causal-projection cache dataset; no-op without a target."""
        if hdf5file is None or group is None or subgroup is None or name is None:
            return
        with h5py.File(hdf5file, "a") as handle:
            cache_group = IO.Group(handle, group, subgroup)
            IO.CreateDataset(
                cache_group, name, np.asarray(value, dtype=np.complex128)
            )

    @staticmethod
    def OverwriteMixingLast(hdf5file, group, key, component, value) -> None:
        """Replace only the mixing history's ``last`` dataset.

        Used after a post-mixing causal projection so the next iteration's
        ``fold`` (and the residuals derived from it) are based on the value the
        run actually consumed.  ``input_history``/``residual_history`` and the
        component attrs are left untouched.
        """
        if hdf5file is None or group is None or key is None or component is None:
            return
        with h5py.File(hdf5file, "a") as handle:
            comp_group = IO.Group(handle, group, "Mixing", key, component)
            if "last_iter" not in comp_group.attrs:
                raise ValueError(f"{key}/{component}: no last_iter for projected mixing value")
            IO._write_mixing_last(
                comp_group, IO._as_mixing_array(component, value),
                int(comp_group.attrs["last_iter"]),
            )

    @staticmethod
    def _as_mixing_array(component: str, value) -> np.ndarray:
        arr = np.asarray(value, dtype=np.complex128)
        if arr.size == 0:
            raise ValueError(f"{component} must be non-empty")
        if not np.all(np.isfinite(arr.real)) or not np.all(np.isfinite(arr.imag)):
            raise ValueError(f"{component} contains non-finite values")
        return np.asfortranarray(arr)

    @staticmethod
    def _write_mixing_dataset(group, name: str, data) -> None:
        IO.CreateDataset(group, name, np.asarray(data, dtype=np.complex128))

    @staticmethod
    def _write_mixing_last(comp_group, value, iteration, npulay=None) -> None:
        IO._write_mixing_dataset(comp_group, "last", value)
        IO._write_mixing_dataset(comp_group, f"last.{int(iteration)}", value)
        if npulay is not None:
            snapshots = sorted(
                (int(name[5:]), name) for name in comp_group
                if name.startswith("last.") and name[5:].isdigit()
            )
            for _, name in snapshots[:-max(2, int(npulay))]:
                del comp_group[name]

    @staticmethod
    def _write_mixing_attrs(
        comp_group,
        shape: tuple,
        iter: int,
        num_history: int = None,
        next_slot: int = None,
    ) -> None:
        comp_group.attrs["shape"] = np.asarray(shape, dtype=np.int64)
        comp_group.attrs["last_iter"] = int(iter)
        if num_history is not None:
            comp_group.attrs["num_history"] = int(num_history)
        if next_slot is not None:
            comp_group.attrs["next_slot"] = int(next_slot)

    @staticmethod
    def _reset_mixing_component(comp_group) -> None:
        for name in list(comp_group):
            if name in ("last", "input_history", "residual_history") or (
                name.startswith("last.") and name[5:].isdigit()
            ):
                del comp_group[name]
        comp_group.require_group("input_history")
        comp_group.require_group("residual_history")

    @staticmethod
    def _append_mixing_history(
        comp_group,
        fold: np.ndarray,
        residual: np.ndarray,
        npulay: int,
    ) -> None:
        input_group = comp_group.require_group("input_history")
        residual_group = comp_group.require_group("residual_history")

        num_history = int(comp_group.attrs.get("num_history", 0))
        next_slot = int(comp_group.attrs.get("next_slot", 0))
        slot = next_slot % int(npulay)
        slot_name = str(slot)

        IO._write_mixing_dataset(input_group, slot_name, fold)
        IO._write_mixing_dataset(residual_group, slot_name, residual)

        comp_group.attrs["num_history"] = min(num_history + 1, int(npulay))
        comp_group.attrs["next_slot"] = (slot + 1) % int(npulay)

    @staticmethod
    def _read_mixing_history(comp_group, npulay: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
        num_history = int(comp_group.attrs.get("num_history", 0))
        next_slot = int(comp_group.attrs.get("next_slot", 0))
        if num_history <= 0:
            return [], []

        npulay = int(npulay)
        if num_history < npulay:
            slots = list(range(num_history))
        else:
            slots = list(range(next_slot, npulay)) + list(range(0, next_slot))

        input_group = comp_group["input_history"]
        residual_group = comp_group["residual_history"]
        inputs = []
        residuals = []
        for slot in slots:
            slot_name = str(slot)
            if slot_name not in input_group or slot_name not in residual_group:
                continue
            inputs.append(np.asarray(input_group[slot_name][()], dtype=np.complex128))
            residuals.append(np.asarray(residual_group[slot_name][()], dtype=np.complex128))

        return inputs, residuals
