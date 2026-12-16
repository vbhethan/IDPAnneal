"""Keep salt labels, prior controls and protein atom order consistent in module 5.

The temperature workflow rounded output keys to integers and varied the
prior variance. Salt scans can include fractional mM and vary the prior
mean at fixed variance. Sampling and backmapping share the same conversion
from physical concentrations to the controls saved by ThermoMaps.

Reference building and structure export also need the same protein atom
order even when the source trajectories contain different numbers of ions.
Keeping these helpers together avoids duplicating those choices across scripts.
"""
import os
from pathlib import Path
import sys

import numpy as np

# Use the same loader and model definitions for the shell wrappers and direct CLI runs.
_pkg = Path(os.environ.get("TM_PKG_DIR", Path(__file__).resolve().parents[1] /
                           "learning_thermodynamics/tm/thermodynamic-maps"))
sys.path[:0] = [str(_pkg / "src"), str(_pkg / "runfile")]


def salt_label(salt):
    """Match module 3's S_<mM> labels without rounding fractional mM."""
    salt = float(salt)
    if not np.isfinite(salt) or salt < 0:
        raise ValueError("Added NaCl must be finite and nonnegative (mM)")
    return "0" if salt == 0 else np.format_float_positional(salt, trim="-")


def sample_conditions(metadata, requested=None):
    """Reconstruct the training transform independently of the sampling grid."""
    from tm.core.loader import scale_salt

    if metadata.get("condition") != "salt_concentration":
        raise ValueError("Expected salt-conditioned ThermoMaps run_metadata.pt")
    training = np.asarray(metadata["training_salts_mM"], dtype=float)
    salts = training if requested is None else np.asarray(requested, dtype=float)
    if not len(salts) or len(np.unique(salts)) != len(salts):
        raise ValueError("Provide a nonempty list of unique NaCl concentrations in mM")
    variance = float(metadata["fixed_prior_variance"])
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("Expected a positive fixed_prior_variance")
    means = scale_salt(salts, training.min(), training.max(),
                       metadata["salt_tilt_min"], metadata["salt_tilt_max"])
    return [dict(salt_mM=float(s), mean=float(m), variance=variance)
            for s, m in zip(salts, means)]


def load_protein(traj, topology, selection):
    """Match the NetCDF atom subset before dropping ions, as in AMINO."""
    import mdtraj as md

    full = md.load(topology).topology
    saved = full.subset(full.select(selection))
    return md.load(traj, top=saved, atom_indices=saved.select("protein"))
