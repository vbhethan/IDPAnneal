"""
analyze_spib.py  --  module 4 (learning_thermodynamics) SPIB analysis.

Reads a trained SPIB run (the SPIB/ output dir from prep_spib.py + SPIB training)
and produces:
  1. IB-space scatter: initial labels vs converged labels + free energy (-log H)
  2. converged states colored by actual state id (with legend)
  3. the number of non-zero (occupied) SPIB states
  4. per-salt free-energy subplots in the IB space

Inputs come from the SPIB output dir:
    SPIB/<prefix>_traj<k>_mean_representation0.npy   per-traj 2D IB representation
    SPIB/<prefix>_traj<k>_labels0.npy                per-traj converged one-hot labels
    pca_labels/labels_<k>_pca.npy                    initial one-hot labels
    tm_manifest.json                                 added NaCl (mM) per trajectory
"""

import json
import os
import re
import glob
import argparse
import configparser
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def find_prefix(spib_dir, dt_select=None, beta_select=None):
    """Find the SPIB output prefix (Unweighted_d=..._learn=..._) in spib_dir.

    A parameter scan writes every run into this one directory, so dt_select
    picks the prefix carrying t=<dt_select>."""
    hits = sorted(glob.glob(os.path.join(spib_dir, "*_z_mean_encoder_weight0.npy")))
    if not hits:
        raise FileNotFoundError(f"no SPIB output (*_z_mean_encoder_weight0.npy) in {spib_dir}")
    if dt_select is not None:
        want = f"_t={int(dt_select)}_"
        picked = [h for h in hits if want in os.path.basename(h)]
        if not picked:
            avail = sorted({re.search(r"_t=(\d+)_", os.path.basename(h)).group(1)
                            for h in hits if re.search(r"_t=(\d+)_", os.path.basename(h))})
            raise FileNotFoundError(
                f"no SPIB output for dt={int(dt_select)} in {spib_dir}; have dt={avail}")
        hits = picked
    if beta_select is not None:
        want = f"_b={beta_select}_"
        picked = [h for h in hits if want in os.path.basename(h)]
        if not picked:
            avail = sorted({re.search(r"_b=([^_]+)_", os.path.basename(h)).group(1)
                            for h in hits if re.search(r"_b=([^_]+)_", os.path.basename(h))})
            raise FileNotFoundError(
                f"no SPIB output for beta={beta_select} in {spib_dir}; have beta={avail}")
        hits = picked
    if len(hits) > 1:
        found = sorted({re.search(r"_t=(\d+)_", os.path.basename(h)).group(1)
                        for h in hits if re.search(r"_t=(\d+)_", os.path.basename(h))})
        print(f"[analyze] WARNING {len(hits)} runs match in {spib_dir}; "
              f"using {os.path.basename(hits[0])} -- pass --dt-select / --beta-select")
    base = os.path.basename(hits[0])
    return os.path.join(spib_dir, base[: -len("z_mean_encoder_weight0.npy")])


def salts_from_manifest(spib_out):
    """Check the trajectory mapping against the exact files used for training."""
    with open(os.path.join(spib_out, "tm_manifest.json")) as fh:
        manifest = json.load(fh)
    if manifest.get("condition") != "salt_concentration":
        raise ValueError("Expected a salt scan manifest. Re-run SPIB preparation.")
    cfg = configparser.ConfigParser(allow_no_value=True)
    cfg.read(os.path.join(spib_out, "config.ini"))
    paths = cfg.get("Data", "traj_data").strip("[]").split(",")
    entries = sorted(manifest["trajectories"], key=lambda e: e["traj"])
    if len(entries) != len(paths) or any(
        e["traj"] != k or e["file"] != os.path.basename(paths[k].strip())
        for k, e in enumerate(entries)
    ):
        raise ValueError("tm_manifest.json does not match config.ini trajectory order")
    return np.array([e["salt_mM"] for e in entries], dtype=float)


def spib_color(onehot):
    """Map one-hot labels to a compact 0..K-1 color index (stable, sorted)."""
    c = np.where(onehot == 1)[1]
    sets = sorted(set(c.tolist()))
    d = {s: i for i, s in enumerate(sets)}
    return np.array([d[x] for x in c])


def free_energy(x, y, bins=100):
    h, xe, ye = np.histogram2d(x, y, bins=bins)
    xe = (xe[:-1] + xe[1:]) / 2
    ye = (ye[:-1] + ye[1:]) / 2
    with np.errstate(divide="ignore"):  # empty histogram bins have infinite free energy
        f = -np.log(h)
    f -= np.min(f)
    return xe, ye, f


def project_starts(starts_glob, ref_topology, ref_selection, features_pkl,
                   scaling_dir, prefix, atom_type="CA"):
    """Project start PDBs into the SPIB IB space.

    AMINO stored its selected features as atom-index pairs into the reference
    trajectory subset (ref_topology + ref_selection). We map each pair atom ->
    its order-position among the subset's
    CA atoms, then compute the same CA-CA distances on each start PDB (which has
    the same CA residues in order), scale with AMINO's min/range, and apply the
    SPIB linear encoder (weight + bias) to get 2D IB coordinates.
    """
    import pickle, glob as _glob
    import mdtraj as _md
    # reference subset topology AMINO indexed into
    full = _md.load(ref_topology)
    sub = full.atom_slice(full.topology.select(ref_selection))
    ca_list = list(sub.topology.select("name %s" % atom_type))   # ordered CA atom indices
    ca_pos = {ai: k for k, ai in enumerate(ca_list)}             # atom index -> CA order position

    feats = pickle.load(open(features_pkl, "rb"))
    # ordered feature keys f0..f(N-1) so columns match the colvars/scaling
    keys = list(feats)   # NATIVE dict order = AMINO result order = colvar column order
    # (do NOT sort: colvar columns follow amino.result order, not f-number order)
    capairs = []
    for k in keys:
        ai, aj = feats[k]["pair"]
        if ai not in ca_pos or aj not in ca_pos:
            raise ValueError(f"feature {k} atoms {ai},{aj} are not {atom_type} atoms")
        capairs.append((ca_pos[ai], ca_pos[aj]))            # CA-order indices

    min_all = np.load(os.path.join(scaling_dir, "min_all.npy"))
    range_all = np.load(os.path.join(scaling_dir, "range_all.npy"))
    if len(min_all) != len(keys):
        raise SystemExit(f"ERROR: scaling has {len(min_all)} features but AMINO has "
                         f"{len(keys)}. Point --scaling-dir at the AMINO-selected "
                         f"scaling (the spib_inputs/ dir), not the CV-selected one.")
    W = np.load(f"{prefix}z_mean_encoder_weight0.npy")       # (d, n_features)
    b = np.load(f"{prefix}z_mean_encoder_bias0.npy")         # (d,)

    pts = []
    for pdb in sorted(_glob.glob(starts_glob),
                      key=lambda p: int(re.search(r"rep_(\d+)", p).group(1))
                      if re.search(r"rep_(\d+)", p) else 0):
        t = _md.load(pdb)
        ca = t.topology.select("protein and name %s" % atom_type)        # this PDB's CAs, in order
        pairs = np.array([[ca[i], ca[j]] for (i, j) in capairs])
        d = _md.compute_distances(t, pairs)[0]               # (n_features,) nm
        x = (d - min_all) / range_all
        z = x @ W.T + b                                      # (d,)
        pts.append(z[:2])
    return np.array(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spib-out", required=True,
                    help="SPIB output dir (holds SPIB/, pca_labels/, config.ini)")
    ap.add_argument("--dt-frames", type=float, default=100,
                    help="lag in frames (for titles; ns = dt*0.05)")
    ap.add_argument("--beta-select", default=None,
                    help="with a beta scan in one SPIB/ dir, analyse this beta; "
                         "pass it as the filename spells it (SPIB formats it with "
                         "%.4f, so 1e-4 is '0.0001'). Outputs gain _b<beta>.")
    ap.add_argument("--dt-select", type=int, default=None,
                    help="with a dt scan in one SPIB/ dir, analyse the run with "
                         "this lag (frames); outputs are suffixed _t<dt>")
    ap.add_argument("--bins", type=int, default=100)
    ap.add_argument("--starts-pdb-glob", default=None,
                    help="glob for start PDBs to project as origins, e.g. "
                         "'/path/rep_*/S_*/system.gro' (replaces per-traj first frames)")
    ap.add_argument("--starts-topology", default=None,
                    help="reference topology AMINO indexed into (the same file "
                         "AMINO's `topology` config key names)")
    ap.add_argument("--starts-selection", default="protein",
                    help="selection AMINO used on the reference topology")
    ap.add_argument("--amino-features", default=None,
                    help="amino_selected_features.pkl (the AMINO-selected pairs)")
    ap.add_argument("--scaling-dir", default=None,
                    help="dir with min_all.npy / range_all.npy (AMINO output)")
    a = ap.parse_args()

    spib_dir = os.path.join(a.spib_out, "SPIB")
    labels_dir = os.path.join(a.spib_out, "pca_labels")
    prefix = find_prefix(spib_dir, a.dt_select, a.beta_select)
    # keep each run's figures when several lags share one directory
    sfx = f"_t{a.dt_select}" if a.dt_select is not None else ""
    if a.beta_select is not None:
        sfx += f"_b{a.beta_select}"
    if a.dt_select is not None and a.dt_frames == 100:
        a.dt_frames = a.dt_select        # titles follow the selected run
    salts = salts_from_manifest(a.spib_out)
    n_traj = len(salts)
    dt_ns = a.dt_frames * 0.05
    print(f"[analyze] {n_traj} trajectories, NaCl (mM)={np.unique(salts).tolist()}, dt={dt_ns} ns")

    # load per-traj representation + converged labels + initial labels
    lspace_all, spib_labels_all, init_labels_all, start_pts, traj_salt = [], [], [], [], []
    for ii in range(n_traj):
        lspace = np.load(f"{prefix}traj{ii}_mean_representation0.npy")
        sp = np.load(f"{prefix}traj{ii}_labels0.npy")
        init = np.load(os.path.join(labels_dir, f"labels_{ii}_pca.npy"))
        lspace_all.append(lspace)
        spib_labels_all.append(sp)
        init_labels_all.append(init)
        start_pts.append(lspace[0, :])
        traj_salt.append(np.full(lspace.shape[0], salts[ii]))
    lspace_all = np.concatenate(lspace_all)
    spib_labels_all = np.concatenate(spib_labels_all)
    init_labels_all = np.concatenate(init_labels_all)
    traj_salt = np.concatenate(traj_salt)

    # ---- state count (the stop-line result) ----
    n_spib_labels = int(np.count_nonzero(spib_labels_all.sum(axis=0)))
    print(f"[analyze] Total non-zero states: {n_spib_labels}")
    with open(os.path.join(a.spib_out, f"state_count{sfx}.txt"), "w") as fh:
        fh.write(f"non_zero_states {n_spib_labels}\n")

    # ---- project start PDBs into IB space (optional) ----
    start_proj = None
    if a.starts_pdb_glob:
        if not (a.starts_topology and a.amino_features):
            raise SystemExit("ERROR: --starts-pdb-glob needs --starts-topology "
                             "and --amino-features")
        # scaling lives beside the AMINO-selected features (spib_inputs/); default
        # to that dir so the scaling always matches the selected features.
        scaling_dir = a.scaling_dir or os.path.dirname(os.path.abspath(a.amino_features))
        start_proj = project_starts(a.starts_pdb_glob, a.starts_topology,
                                    a.starts_selection, a.amino_features,
                                    scaling_dir, prefix)
        print(f"[analyze] projected {len(start_proj)} start structures into IB space")

    # ---- plot 1: initial vs converged labels + free energy ----
    ca = spib_color(spib_labels_all)
    ca_init = spib_color(init_labels_all)
    xe, ye, f = free_energy(lspace_all[:, 0], lspace_all[:, 1], a.bins)
    mx = np.max(f[f != np.inf]); lvls = np.arange(0, mx, 0.8)

    fig = plt.figure(figsize=(12, 3))
    ax = plt.subplot(1, 3, 1)
    sc = ax.scatter(lspace_all[:, 0], lspace_all[:, 1], s=5, c=ca_init, cmap="viridis", alpha=0.4)
    plt.colorbar(sc, ax=ax, label="Initial labels"); ax.set_title(f"dt = {dt_ns} ns")
    ax.set_xlabel("$IB_1$"); ax.set_ylabel("$IB_2$")
    ax = plt.subplot(1, 3, 2)
    sc = ax.scatter(lspace_all[:, 0], lspace_all[:, 1], s=5, c=ca, cmap="plasma", alpha=0.4)
    # origins: projected start PDBs (cluster-center starts) if provided, else per-traj first frames
    if start_proj is not None:
        marks = start_proj
    else:
        marks = np.array(start_pts)
    for p in marks:                                   # all markers the same color
        ax.plot(p[0], p[1], "*", mfc="r", ms=12, mec="k", mew=0.8)
    plt.colorbar(sc, ax=ax, label="Converged labels"); ax.set_title(f"dt = {dt_ns} ns"); ax.set_xlabel("$IB_1$")
    ax = plt.subplot(1, 3, 3)
    cf = ax.contourf(xe, ye, f.T, levels=lvls, cmap="plasma")
    plt.colorbar(cf, ax=ax, label="-log(H)")
    ax.contour(xe, ye, f.T, colors="w", levels=lvls, linewidths=0.2)
    ax.set_xlabel("$IB_1$"); ax.set_title(f"dt = {dt_ns} ns")
    plt.subplots_adjust(wspace=0.5)
    plt.savefig(os.path.join(a.spib_out, f"ib_space_labels_fe{sfx}.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # ---- plot 2: converged states by actual state id + legend ----
    state_ids = np.where(spib_labels_all == 1)[1]
    states = np.unique(state_ids)
    cmap = matplotlib.colormaps["tab20"]
    norm = matplotlib.colors.Normalize(vmin=0, vmax=max(len(states) - 1, 1))
    s2c = {s: cmap(norm(i)) for i, s in enumerate(states)}
    fig = plt.figure(figsize=(8, 6))
    ax = plt.subplot(1, 1, 1)
    ax.contour(xe, ye, f.T, colors="k", levels=lvls, linewidths=0.8)
    ax.scatter(lspace_all[:, 0], lspace_all[:, 1], s=5,
               c=np.array([s2c[s] for s in state_ids]), alpha=0.8)
    for s in states:
        ax.scatter([], [], color=s2c[s], label=f"State {s}")
    ax.legend(title="States", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.set_xlabel("$IB_1$"); ax.set_ylabel("$IB_2$"); ax.set_title(f"dt = {dt_ns} ns")
    plt.savefig(os.path.join(a.spib_out, f"ib_space_states{sfx}.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # ---- plot 3: per-salt free-energy subplots ----
    usalts = np.unique(salts)
    n = len(usalts); ncol = min(3, n); nrow = int(np.ceil(n / ncol))
    # shared bin edges from the full IB space so subplots are comparable
    _, bx = np.histogram(lspace_all[:, 0], bins=a.bins)
    _, by = np.histogram(lspace_all[:, 1], bins=a.bins)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.2 * nrow), squeeze=False)
    for k, salt in enumerate(usalts):
        ax = axes[k // ncol][k % ncol]
        m = traj_salt == salt
        xx, yy, surface = free_energy(lspace_all[m, 0], lspace_all[m, 1], bins=[bx, by])
        lv = np.arange(0, surface[np.isfinite(surface)].max(), 0.8)
        if len(lv) < 2:
            ax.set_title(f"{salt:g} mM (sparse)"); ax.axis("off"); continue
        cf = ax.contourf(xx, yy, surface.T, levels=lv, cmap="plasma")
        ax.contour(xx, yy, surface.T, colors="w", levels=lv, linewidths=0.2)
        ax.set_title(f"{salt:g} mM"); ax.set_xlabel("$IB_1$")
        if k % ncol == 0:
            ax.set_ylabel("$IB_2$")
    for k in range(n, nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    fig.suptitle(f"Free energy by added NaCl concentration  (dt = {dt_ns} ns)")
    plt.tight_layout()
    plt.savefig(os.path.join(a.spib_out, f"free_energy_per_salt{sfx}.png"), dpi=200, bbox_inches="tight")
    plt.close()

    print(f"[analyze] wrote: state_count{sfx}.txt, ib_space_labels_fe{sfx}.png, "
          f"ib_space_states{sfx}.png, free_energy_per_salt{sfx}.png -> {a.spib_out}")


if __name__ == "__main__":
    main()
