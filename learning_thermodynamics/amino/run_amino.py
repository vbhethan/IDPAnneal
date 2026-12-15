"""
run_amino.py  --  module 4 (learning_thermodynamics) AMINO stage.

Pipeline (matches the IN notebook, driven by config/amino.yaml):
  1. discover MD trajectories from module 3 (runs/<sys>/<rid>/multitemp_aamd/
     rep_<i>/S_<mM>/traj_train.nc) using prep_tasks.tsv.
  2. CA (or CB) pairwise distance features.
  3. CV filter: pooled over all (center,salt), using a STRIDED subset
     (~cv_frames_per_traj per trajectory) so the CV pass is cheap; two modes:
       cv_mode=threshold  -> keep CV >= cv_threshold (fixed)
       cv_mode=target     -> auto-solve threshold to ~cv_target (short sys keep all)
  4. write COLVAR .dat files (scaled 0..1) per (center,salt) over ALL frames.
  5. AMINO (vendored) on those COLVAR files -> selected order parameters.
  6. optional correlation pruning (ignore_correlated_feats).
  7. SPIB prep: write scaled colvar .npy per (center,salt) + feature dicts.

Outputs -> runs/<sys>/<rid>/learning_thermodynamics/amino/
"""

import os
import sys
from pathlib import Path
import pickle
import argparse
from itertools import combinations
import numpy as np
import mdtraj as md

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from amino import AMINO
from amino.colvar import Colvar


# --------------------------------------------------------------------------- #
# trajectory discovery + loading (module-3 layout)
# --------------------------------------------------------------------------- #
def discover(mt_dir, traj_glob, salts=None):
    """Use module 3's exact directory labels, including fractional mM."""
    root = Path(mt_dir)
    wanted = {float(c) for c in salts or []}
    paths = {}
    for row in (root / "prep_tasks.tsv").read_text().splitlines():
        center, salt = row.split()
        if wanted and float(salt) not in wanted:
            continue
        directory = root / f"rep_{center}" / f"S_{salt}"
        files = sorted(directory.glob(traj_glob))
        if not files:
            raise FileNotFoundError(
                f"Missing {directory / traj_glob}. Run join_trajectories.sh --train first.")
        paths[int(center), salt] = [str(path) for path in files]
    missing = wanted - {float(c) for _, c in paths}
    if missing or not paths:
        raise ValueError(f"No campaign tasks for requested concentrations (mM): {sorted(missing)}")
    return paths


def load_traj(trajs, topology, keep_frames, selection="not water"):
    """Match the NetCDF atom order first, then retain only the protein."""
    directory = Path(trajs[0]).parent
    full = md.load(str(directory / topology)).topology
    saved = full.subset(full.select(selection))
    protein = saved.select("protein")
    if not len(protein):
        raise ValueError(f"No protein atoms in {directory / topology}")
    t = md.load(trajs, top=saved, atom_indices=protein)
    if t.unitcell_vectors is not None:
        t = t.make_molecules_whole()
    ca = t.topology.select("name CA")
    t = t.superpose(t, 0, atom_indices=ca)
    if keep_frames is not None:
        t = t[:keep_frames]
    return t


# --------------------------------------------------------------------------- #
# features
# --------------------------------------------------------------------------- #
def repr_atoms(top, atom_type):
    if atom_type == "CA":
        return top.select("name CA")
    # CB, CA for glycine
    ati = []
    for i, res in enumerate(top.residues):
        if str(res)[:3] == "GLY":
            ati.append(top.select(f"name CA and resid {i}")[0])
        else:
            ati.append(top.select(f"name CB and resid {i}")[0])
    return np.array(ati)


def dist_features(traj, atom_type, pairs=None):
    if pairs is None:
        at = repr_atoms(traj.topology, atom_type)
        pairs = np.array(list(combinations(at, 2)))
    return md.compute_distances(traj, atom_pairs=pairs), pairs


# --------------------------------------------------------------------------- #
# CV selection
# --------------------------------------------------------------------------- #
def cv_select(cat, mode, cv_threshold, cv_target):
    mean = cat.mean(0); std = cat.std(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.where(mean != 0, std / mean, np.nan)
    navail = int(np.sum(~np.isnan(cv)))
    if mode == "threshold":
        if cv_threshold is None:
            raise SystemExit("ERROR: cv_mode=threshold needs cv_threshold set in the "
                             "config (inspect the CV histogram in the picking notebook "
                             "first, or use cv_mode=target).")
        keep = np.where((~np.isnan(cv)) & (cv >= cv_threshold))[0]
        print(f"[cv] mode=threshold cv>={cv_threshold}: keeps {len(keep)}/{navail}")
        return keep, float(cv_threshold), cv
    if navail <= cv_target:
        keep = np.where(~np.isnan(cv))[0]
        print(f"[cv] mode=target: available ({navail}) <= target; keep all {len(keep)}")
        return keep, 0.0, cv
    order = np.argsort(cv)[::-1]
    keep = np.sort(order[:cv_target])
    thr = float(cv[order[cv_target - 1]])
    print(f"[cv] mode=target {cv_target}: thr={thr:.3f} keeps {len(keep)}/{navail}")
    return keep, thr, cv


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mt-dir", default=None, help="MD dir (overrides data_dir in config)")
    ap.add_argument("--out-dir", default=None, help="output dir (overrides out_dir in config)")
    ap.add_argument("--config", required=True)
    a = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(a.config))
    mt_dir = a.mt_dir or cfg.get("data_dir")
    if not mt_dir:
        raise SystemExit("ERROR: set data_dir in the config or pass --mt-dir")
    out_dir = a.out_dir or cfg.get("out_dir")
    if not out_dir:
        raise SystemExit("ERROR: set out_dir in the config or pass --out-dir")
    os.makedirs(out_dir, exist_ok=True)
    atom_type = cfg.get("atom_type", "CA")
    selection = cfg.get("selection", "not water")
    if cfg.get("temps"):
        raise ValueError("Replace temps with salt_concentrations (mM) in amino.yaml")
    sim = yaml.safe_load((Path(mt_dir) / "sim.used.yaml").read_text())
    temperature = sim["temperature"]
    paths = discover(mt_dir, cfg.get("traj_glob", "traj_train.nc"), cfg.get("salt_concentrations"))
    salts = sorted({c for _, c in paths}, key=float)
    reps = sorted({i for i, _ in paths})
    print(f"[discover] {temperature} K, added NaCl (mM)={salts}, centers={reps}")

    # ---- frame budget: keep_ns -> frames. module-3 .nc saves every 0.05*freq_save
    # steps = every 0.05 ns, so 200 ns -> 4000 frames. Expose as keep_frames.
    if cfg.get("keep_frames") is not None:
        keep_frames = int(cfg["keep_frames"])
        print(f"[frames] keep_frames={keep_frames} (explicit)")
    else:
        keep_ns = cfg.get("keep_ns", 200)
        frames_per_ns = cfg.get("frames_per_ns", 20)
        keep_frames = int(keep_ns * frames_per_ns)
        print(f"[frames] keep_frames={keep_frames} (= {keep_ns} ns x {frames_per_ns} frames/ns)")
    cv_fpt = cfg.get("cv_frames_per_traj", 1000)

    # Load each trajectory once: the stages below (CV filter, COLVAR write,
    # correlation pruning, SPIB scaling, SPIB colvars) walk the same 60
    # trajectories, and re-reading them each time dominated the runtime.
    _traj_cache = {}
    _cache_on = bool(cfg.get("cache_trajs", True))
    reference_atoms = None

    def get_traj(i, salt):
        nonlocal reference_atoms
        key = (i, salt)
        if key in _traj_cache:
            return _traj_cache[key]
        t = load_traj(paths[key], cfg.get("topology", "system.gro"), keep_frames, selection)
        # All later passes reuse the first trajectory's protein atom indices.
        atoms = [(a.residue.index, a.residue.name, a.name) for a in t.topology.atoms]
        if reference_atoms is None:
            reference_atoms = atoms
        elif atoms != reference_atoms:
            raise ValueError(f"Protein atom order differs in {paths[key][0]}")
        if _cache_on:
            _traj_cache[key] = t
        return t

    # ---- PASS 1: CV-filter using STRIDED frames (cheap) ----
    # stride chosen per-trajectory so each contributes ~cv_fpt frames
    pairs = None
    cv_blocks = []
    for i, salt in paths:
        # peek length to pick stride giving ~cv_fpt frames
        t_full = get_traj(i, salt)
        stride = max(1, t_full.n_frames // cv_fpt)
        t = t_full[::stride]
        d, pairs = dist_features(t, atom_type, pairs)
        cv_blocks.append(d)
    cat = np.concatenate(cv_blocks)
    print(f"[cv-pass] pooled {cat.shape[0]} strided frames, {cat.shape[1]} pairs")
    keep_idx, thr, cv = cv_select(cat, cfg.get("cv_mode", "target"),
                                  cfg.get("cv_threshold", None),
                                  cfg.get("cv_target", 500))
    sel_pairs = pairs[keep_idx]
    headers = [f"f{k}" for k in range(len(keep_idx))]
    print(f"[cv] selected {len(keep_idx)} features")

    # scaling from the strided CV pass (min/range over selected features)
    sel_cat = cat[:, keep_idx]
    min_all = sel_cat.min(0); max_all = sel_cat.max(0); range_all = max_all - min_all
    range_all[range_all == 0] = 1.0

    af = out_dir
    np.save(f"{af}/min_all.npy", min_all)
    np.save(f"{af}/max_all.npy", max_all)
    np.save(f"{af}/range_all.npy", range_all)
    selected_features = {k: {"cov": float(cv[keep_idx[k]]),
                             "pair": [int(sel_pairs[k][0]), int(sel_pairs[k][1])]}
                         for k in range(len(keep_idx))}
    with open(f"{af}/coeffvar_selected_features.pkl", "wb") as fi:
        pickle.dump(selected_features, fi)

    # ---- write COLVAR .dat over ALL frames (AMINO uses all frames) ----
    colvar_files = []
    scaled_blocks = []          # the same data AMINO reads, kept in memory
    for i, salt in paths:
        t = get_traj(i, salt)                                         # ALL frames
        d, _ = dist_features(t, atom_type, sel_pairs)
        scaled = (d - min_all) / range_all
        scaled_blocks.append(scaled)
        fn = f"{af}/{i}_S_{salt}.dat"
        np.savetxt(fn, scaled, fmt="%2.5f",
                   header=f"{' '.join(headers)}", comments="#! FIELDS ")
        colvar_files.append(fn)
    print(f"[colvar] wrote {len(colvar_files)} COLVAR files (all frames)")

    # ---- AMINO (all frames via the COLVAR files) ----
    _akw = dict(n=int(cfg.get("amino_n", 100)),
                bins=int(cfg.get("amino_bins", 50)),
                kde_bandwidth=float(cfg.get("amino_kde_bandwidth", 0.02)),
                verbose=True)
    if cfg.get("amino_from_file", False):
        # parse the .dat files back (the original path, kept for comparison)
        amino = AMINO.from_file(colvar_files, **_akw)
    else:
        # the arrays are already in memory; Colvar._data is (features, frames)
        amino = AMINO.from_colvar(
            Colvar(header=headers, data=np.concatenate(scaled_blocks, axis=0).T),
            **_akw)
    result = amino.result
    print(f"[amino] selected {len(result)} order parameters: {result}")

    amino_sel = {fn: {"pair": selected_features[int(fn[1:])]["pair"]} for fn in result}

    # How these indices were produced. Anything that recomputes the features
    # -- build_reference.py --project-spib -- has to match it exactly: a
    # different topology orders the atoms differently, and a different
    # superposition changes the long-range distances.
    import json as _json
    prov = {
        "topology": cfg.get("topology", "system.gro"),
        "selection": selection,
        "feature_selection": "protein",
        "temperature_K": temperature,
        "salt_mM": [float(c) for c in salts],
        "atom_type": atom_type,
        "make_molecules_whole": True,
        "superpose": "own_frame_0",
    }
    with open(f"{af}/amino_provenance.json", "w") as fi:
        _json.dump(prov, fi, indent=1)
    print(f"[amino] wrote {af}/amino_provenance.json: {prov}")
    amino_pairs = np.array([amino_sel[k]["pair"] for k in amino_sel])

    # ---- optional correlation pruning ----
    if cfg.get("ignore_correlated_feats", False):
        feats = []
        for i, salt in paths:
            t = get_traj(i, salt)
            feats.append(md.compute_distances(t, atom_pairs=amino_pairs))
        feats = np.concatenate(feats)
        C = np.abs(np.corrcoef(feats.T))
        thr_c = cfg.get("corr_threshold", 0.9)
        keys = list(amino_sel.keys()); drop = set()
        for xi, yi in zip(*np.where(C >= thr_c)):
            if xi < yi and keys[yi] not in drop:
                drop.add(keys[yi])
        amino_sel = {k: v for k, v in amino_sel.items() if k not in drop}
        amino_pairs = np.array([amino_sel[k]["pair"] for k in amino_sel])
        print(f"[corr] pruned {len(drop)} correlated (>|{thr_c}|) -> {len(amino_sel)} kept")

    # ---- SPIB prep: scaled colvar .npy per (center,salt) + feature dicts ----
    spib_blocks = []
    for i, salt in paths:
        t = get_traj(i, salt)
        spib_blocks.append(md.compute_distances(t, atom_pairs=amino_pairs))
    allf = np.concatenate(spib_blocks)
    smin = allf.min(0); smax = allf.max(0); srange = smax - smin; srange[srange == 0] = 1.0
    spib_dir = os.path.join(out_dir, "spib_inputs")
    os.makedirs(spib_dir, exist_ok=True)
    np.save(f"{spib_dir}/min_all.npy", smin)
    np.save(f"{spib_dir}/max_all.npy", smax)
    np.save(f"{spib_dir}/range_all.npy", srange)
    with open(f"{spib_dir}/amino_selected_features.pkl", "wb") as fi:
        pickle.dump(amino_sel, fi)
    for i, salt in paths:
        t = get_traj(i, salt)
        d = md.compute_distances(t, atom_pairs=amino_pairs)
        np.save(f"{spib_dir}/colvar_{i}_S_{salt}.npy", (d - smin) / srange)
    print(f"[spib] wrote {len(paths)} scaled colvar .npy -> {spib_dir}")

    # summary
    with open(f"{af}/amino_summary.txt", "w") as fh:
        fh.write(f"temperature_K {temperature}\nsalt_mM {salts}\ncenters {reps}\n")
        fh.write(f"cv_mode {cfg.get('cv_mode')} threshold {thr} -> {len(keep_idx)} features\n")
        fh.write(f"amino_n {cfg.get('amino_n')} -> {len(result)} OPs; "
                 f"after corr-prune {len(amino_sel)}\n")
    print(f"[done] AMINO stage complete -> {out_dir}")


if __name__ == "__main__":
    main()
