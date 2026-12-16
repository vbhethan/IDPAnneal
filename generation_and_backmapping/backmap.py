"""
backmap.py  --  module 5 (generation_and_backmapping)

Latent-space nearest-neighbour backmapping. For each TM-generated IB point, find the nearest training-MD reference frame in the
SHARED standardized SPIB latent space (within a distance cutoff), and adopt that
real frame's properties. Produces idpanneal_<seed>.pkl in FORMAT 2:
    Dict[salt_mM][prop]
with the same property names as the reference (rg, e2e, asph, dssp, spib1,
spib2, spib_label) plus:
    eps   the acceptance distance in latent space (backmapping error) per frame

The nearest-neighbour search uses the saved ThermoMaps training scaler.

Optionally (--emit-structures) the matched reference frames are pulled from the
source MD trajectories (via the reference's _traj/_top/_frame provenance) and
written as one structure trajectory per concentration.
"""

import os
import json
from pathlib import Path
import pickle
import argparse
import numpy as np
from collections import defaultdict

from salt_scan import load_protein, salt_label, sample_conditions


def coordinate_channel(target):
    target = np.asarray(target)
    if target.ndim == 2:
        return target
    if target.ndim == 3:
        return target[:, 0, :]
    raise ValueError(f"unexpected generated target shape: {target.shape}")


def load_generated(samples_dir, metadata):
    """Read only the completed sampling run, in numeric batch order."""
    root = Path(samples_dir)
    index = json.loads((root / "samples.json").read_text())
    if not index.get("complete"):
        raise ValueError("Sampling is incomplete")
    salts = [c["salt_mM"] for c in index["conditions"]]
    if (any(index[k] != metadata[k] for k in ("seed", "temperature_K", "file_prefix"))
            or index["conditions"] != sample_conditions(metadata, salts)):
        raise ValueError("Samples disagree with the salt-conditioned model metadata")
    generated = {}
    for salt in salts:
        folder = root / f"S_{salt_label(salt)}"
        batches = []
        for i in range(index["num_batches"]):
            with np.load(folder / f"samples_idx={i}.npz", allow_pickle=False) as data:
                batches.append(coordinate_channel(data["target"]))
        generated[salt] = np.concatenate(batches)
        if generated[salt].shape != (index["num_samples"], 2):
            raise ValueError(f"Expected {index['num_samples']} two-dimensional samples in {folder}")
    return generated


def training_reference(reference, metadata):
    """Restrict the pooled search to trajectories retained by this seed."""
    selected = {}
    for entry in metadata["trajectories"]:
        salt, center = entry["salt_mM"], entry["center"]
        d = reference.get(salt, {}).get(center)
        if (d is None or d.get("_temperature_K") != metadata["temperature_K"]
                or d.get("_spib_prefix") != metadata["file_prefix"]
                or d.get("_spib_traj") != entry["traj"]):
            raise ValueError(f"Rebuild training.pkl: reference mismatch at {salt} mM, center {center}")
        selected.setdefault(salt, {})[center] = d
    return selected


def pool_reference(reference):
    """Flatten the format-1 reference into pooled per-frame arrays + provenance.
    Returns the stacked latents (as stored), the per-property pooled arrays, and the
    source provenance per pooled frame."""
    lat, props, prov = [], defaultdict(list), []
    prop_keys = None
    for salt in sorted(reference):
        for center in sorted(reference[salt]):
            d = reference[salt][center]
            n = len(d["spib1"])
            lat.append(np.stack([d["spib1"], d["spib2"]], axis=1))
            if prop_keys is None:
                prop_keys = [k for k in d if not k.startswith("_")]
            for k in prop_keys:
                props[k].append(np.asarray(d[k])[:n])
            sel = d.get("_top_selection")
            for fi in range(n):
                prov.append((d["_traj"], d["_top"], sel, int(d["_frame"][fi]), salt, center))
    latents = np.concatenate(lat)
    pooled = {}
    for k in prop_keys:
        parts = props[k]
        pooled[k] = (np.concatenate(parts) if np.asarray(parts[0]).ndim == 1
                     else np.concatenate(parts, axis=0))
    return latents, pooled, prov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--samples-dir", required=True, help="sample_tm output (S_<mM>/)")
    ap.add_argument("--reference", required=True, help="training.pkl")
    ap.add_argument("--metadata", required=True,
                    help="TM run_metadata.pt; its latent_mean/latent_std say what "
                         "space the generated samples are in (they are z-scored)")
    ap.add_argument("--out", required=True, help="idpanneal_<seed>.pkl")
    ap.add_argument("--emit-structures", action="store_true",
                    help="also write matched frames as a structure trajectory per salt")
    ap.add_argument("--emit-provenance", action="store_true",
                    help="write source salt, center and MD frame provenance in pickle row order")
    ap.add_argument("--structures-dir", default=None)
    a = ap.parse_args()

    import yaml
    from scipy.spatial import cKDTree
    import torch
    cfg = yaml.safe_load(Path(a.config).read_text())
    a.emit_structures = a.emit_structures or cfg.get("emit_structures", False)
    max_dist = float(cfg.get("backmap_max_distance", 0.05))
    metadata = torch.load(a.metadata, weights_only=False, map_location="cpu")
    generated = load_generated(a.samples_dir, metadata)
    with open(a.reference, "rb") as fh:
        reference = training_reference(pickle.load(fh), metadata)
    ref_latents, pooled, prov = pool_reference(reference)

    # Undo the pooled reference scaler, then put the reference in the
    # checkpoint's exact coordinate system. This also handles a training subset.
    first = next(iter(next(iter(reference.values())).values()))
    raw = ref_latents.astype(float)
    if first["_standardized"]:
        scaler_path = os.path.splitext(a.reference)[0] + "_scaler.json"
        scaler = json.loads(Path(scaler_path).read_text())
        raw = raw * np.asarray(scaler["std"]) + np.asarray(scaler["mean"])
    ref_std = (raw - metadata["latent_mean"]) / metadata["latent_std"]
    tree = cKDTree(ref_std)
    print(f"[backmap] {len(generated)} concentrations, {len(ref_latents)} frames, cutoff {max_dist}")

    prop_keys = [k for k in pooled]
    out = {}
    emit = {}
    sdir = None
    if a.emit_structures or a.emit_provenance:
        sdir = a.structures_dir or os.path.join(
            os.path.dirname(os.path.abspath(a.out)), "backmapped_structures")
        os.makedirs(sdir, exist_ok=True)
    for salt, g in generated.items():
        label = f"S_{salt_label(salt)}"
        dist, idx = tree.query(g)
        accept = dist <= max_dist
        sel = idx[accept]
        entry = {k: (np.asarray(pooled[k])[sel]) for k in prop_keys}
        entry["eps"] = dist[accept]              # backmapping error (acceptance distance)
        out[salt] = entry
        if a.emit_structures:
            emit[label] = sel
        if a.emit_provenance:
            rows = [prov[i] for i in sel]
            np.savez(os.path.join(sdir, f"backmapped_{label}_prov.npz"),
                     traj=np.array([r[0] for r in rows], dtype=object),
                     top=np.array([r[1] for r in rows], dtype=object),
                     top_selection=np.array(
                         ["" if r[2] is None else r[2] for r in rows], dtype=object),
                     frame=np.array([r[3] for r in rows], dtype=int),
                     source_salt_mM=np.array([r[4] for r in rows], dtype=float),
                     center=np.array([r[5] for r in rows], dtype=int))
        print(f"[backmap] {label}: {accept.sum()}/{len(g)} accepted "
              f"(frac {accept.mean():.3f}, mean eps {dist[accept].mean():.3f})"
              if accept.any() else f"[backmap] {label}: 0 accepted (raise cutoff)")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "wb") as fh:
        pickle.dump(out, fh)
    print(f"[backmap] wrote {a.out} (format 2, {len(out)} concentrations)")

    # optional: pull matched frames from source MD into a structure trajectory
    if a.emit_structures:
        for label, sel in emit.items():
            if not len(sel):
                continue
            by_traj = defaultdict(list)
            for row, pooled_i in enumerate(sel):
                tf, tp, tsel, frame, _, _ = prov[pooled_i]
                by_traj[tf, tp, tsel].append((row, frame))
            # Load each source once and scatter coordinates back into sample order.
            full = None
            for (tf, tp, tsel), matches in by_traj.items():
                t = load_protein(tf, tp, tsel)
                if full is None:
                    import mdtraj as md
                    full = md.Trajectory(np.empty((len(sel), t.n_atoms, 3), dtype=np.float32),
                                         t.topology)
                rows, frames = np.asarray(matches).T
                full.xyz[rows] = t.xyz[frames]
            full.save_dcd(os.path.join(sdir, f"backmapped_{label}.dcd"))
            full[0].save_pdb(os.path.join(sdir, f"backmapped_{label}_top.pdb"))
            print(f"[backmap] structures {label}: {full.n_frames} frames -> {sdir}")


if __name__ == "__main__":
    main()
