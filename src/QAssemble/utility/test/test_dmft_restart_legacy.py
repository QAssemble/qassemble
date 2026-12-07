"""Safety checks for the human-invoked legacy restart certification."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import h5py
import numpy as np
import pytest

from QAssemble.utility.Bare import Bare
from QAssemble.utility.DLR import DLR
from QAssemble.utility.HDF5 import IO


_SCRIPT = Path(__file__).resolve().parents[4] / "scripts/certify_legacy_dmft_restart.py"
_SPEC = spec_from_file_location("certify_legacy_dmft_restart", _SCRIPT)
certifier = module_from_spec(_SPEC)
_SPEC.loader.exec_module(certifier)


@pytest.fixture
def archives(tmp_path):
    checkpoint, sibling = tmp_path / "copy.h5", tmp_path / "sibling.h5"
    log = tmp_path / "slurm.out"
    log.write_text(f"QASSEMBLE_SOURCE=/archive/QAssemble SHA={certifier.LEGACY_SHA} METHOD=dmft\n")
    dlr = DLR({"beta": 20, "cutoff": 20, "eps": 1e-12})
    h0 = np.full((1, 1, 1, 1), 0.3, dtype=np.complex128)
    g0 = Bare.FLatFreq(dlr.omega, h0)
    gimp_raw = (1.0 / (1j * dlr.MatsubaraFermionUniform() - 0.3))[None, None, None, :]
    gimp = dlr.MatsubaraUniformGrid2DLR(
        dlr.MatsubaraAddNegativeFrequency(gimp_raw), highzero=True, m1=np.ones((1, 1, 1)),
    )
    for method, path in (("dmft", checkpoint), ("gw+edmft", sibling)):
        with h5py.File(path, "w") as file:
            c = file.require_group("input/Control")
            c["Method"], c["Prefix"], c["beta"], c["MatsubaraCutOff"] = (
                method, "archive_0213c56", 20, 20)
            for section in ("Crystal", "Hamiltonian", "Impurity"):
                file.require_group(f"input/{section}")
            file["init/H0/h0k"] = h0
            file["init/G0/g0kf"] = g0
            if method == "gw+edmft":
                IO.WriteBasisFingerprint(file, "gwedmft", dlr)
                continue
            file["dmft/G/gkf.1"] = g0
            file["dmft/G/mu.1"] = 0.0
            file["dmft/GImp/gimp.1.1"] = gimp
            file["dmft/GImp/gimp.1.1_uniform"] = gimp_raw
            file["dmft/SigHImp/sighimp.1.1"] = np.zeros((1, 1, 1))
            file["dmft/SigFImp/sigfimp.1.1"] = np.zeros((1, 1, 1))
            file["dmft/SigCImp/sigimp.1.1"] = np.zeros_like(gimp)
            file["dmft/SigCImp/sigimp.1.1_uniform"] = np.zeros_like(gimp_raw)
    return checkpoint, sibling, log, dlr


def test_default_dry_run_and_explicit_apply(archives):
    checkpoint, sibling, log, dlr = archives
    initial = checkpoint.read_bytes()
    report = certifier.certify(checkpoint, sibling, log)
    assert report["checkpoint_iteration"] == 1
    assert report["applied"] is False
    assert checkpoint.read_bytes() == initial
    report = certifier.certify(checkpoint, sibling, log, apply=True)
    assert report["applied"] is True
    with h5py.File(checkpoint, "r") as file:
        IO.CheckBasisFingerprint(file, "dmft", dlr)
        assert not file["input"].attrs
    with pytest.raises(ValueError, match="already has a fingerprint"):
        certifier.certify(checkpoint, sibling, log, apply=True)


@pytest.mark.parametrize("damage, message", [
    ("source", "source log must certify"),
    ("fingerprint", "mismatched DLR basis fingerprint"),
    ("witness", "max \\|difference\\|"),
])
def test_refused_legacy_copy_stays_unmodified(archives, damage, message):
    checkpoint, sibling, log, _ = archives
    if damage == "source":
        log.write_text("QASSEMBLE_SOURCE=/archive/QAssemble SHA=" + "0"*40 + " METHOD=dmft\n")
    elif damage == "fingerprint":
        with h5py.File(sibling, "r+") as ref:
            ref["gwedmft"].attrs["basis_fingerprint"] = "{}"
    else:
        with h5py.File(checkpoint, "r+") as file:
            dset = file["dmft/GImp/gimp.1.1"]
            dset[...] = dset[()] + 0.01
    before = checkpoint.read_bytes()
    with pytest.raises((ValueError, RuntimeError), match=message):
        certifier.certify(checkpoint, sibling, log, apply=True)
    assert checkpoint.read_bytes() == before
