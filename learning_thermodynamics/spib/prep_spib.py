"""
prep_spib.py  --  module 4 (learning_thermodynamics) SPIB preparation.

Reads AMINO's selected-order-parameter colvars (colvar_<i>_S_<mM>.npy, produced by
the AMINO stage), generates SPIB's initial state labels via PCA + KMeans, and
writes a ready-to-run config.ini pointing at the colvars + labels.

This is the SPIB-specific prep (moved out of the AMINO stage). AMINO owns "which
order parameters + their values"; SPIB owns labels + config + training.

Inputs (from the AMINO stage output dir):
    colvar_<i>_S_<mM>.npy        scaled selected-OP time series per (center, salt)
Outputs (into the SPIB output dir):
    pca_labels/labels_<n>_pca.npy   one-hot initial state labels (one per traj)
    config.ini                       auto-filled from discovered colvars
    (training results land in SPIB_*/ when test_model_advanced.py runs)
"""

import os
import json
import re
from pathlib import Path
import argparse
import configparser
import numpy as np


def discover_colvars(amino_dir, salts=None):
    """Build the config and manifest from one numerically ordered input list."""
    root = Path(amino_dir)
    if root.name == "spib_inputs":
        root = root.parent
    provenance = json.loads((root / "amino_provenance.json").read_text())
    available = set(provenance["salt_mM"])
    wanted = set(salts or available)
    if not wanted or not wanted <= available:
        raise ValueError(f"Check salt_concentrations against AMINO salts (mM): {sorted(available)}")

    inputs = root / "spib_inputs"
    if not inputs.is_dir():
        inputs = root
    parsed = {}
    for path in inputs.glob("colvar_*_S_*.npy"):
        match = re.fullmatch(r"colvar_(\d+)_S_(\d+(?:\.\d+)?)\.npy", path.name)
        if not match:
            raise ValueError(f"Unexpected AMINO filename: {path}")
        center, salt = int(match[1]), float(match[2])
        if salt not in wanted:
            continue
        if (salt, center) in parsed:
            raise ValueError(f"Duplicate AMINO input for center {center}, {salt} mM")
        parsed[salt, center] = path
    missing = wanted - {salt for salt, _ in parsed}
    if missing:
        raise FileNotFoundError(f"No AMINO colvars for {sorted(missing)} mM in {inputs}")

    entries = [
        {"traj": k, "center": center, "salt_mM": salt, "file": path.name}
        for k, ((salt, center), path) in enumerate(sorted(parsed.items()))
    ]
    paths = [inputs / entry["file"] for entry in entries]
    return paths, {"condition": "salt_concentration",
                   "temperature_K": provenance["temperature_K"],
                   "spib_prefix": None, "trajectories": entries}


def pca_kmeans_labels(colvar_list, n_comp=50, num_init_labels=100, seed=42):
    """PCA -> KMeans on the pooled colvars; return one-hot initial labels per
    trajectory (matches the spib_prep notebook)."""
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    pooled = np.concatenate(colvar_list)
    n_comp = min(n_comp, pooled.shape[1])
    pca = PCA(n_components=n_comp).fit(pooled)
    proj = pca.transform(pooled)
    km = KMeans(n_clusters=num_init_labels, random_state=seed, n_init=10).fit(proj)
    onehot = np.eye(num_init_labels, dtype=np.int8)[km.labels_]
    # split back per trajectory
    labels, start = [], 0
    for tr in colvar_list:
        stop = start + tr.shape[0]
        labels.append(onehot[start:stop, :])
        start = stop
    return labels, pca, proj


def write_config(template, out_ini, colvar_paths, label_paths, overrides):
    """Fill the config template: data lists + any Model/Training overrides."""
    cfg = configparser.ConfigParser(allow_no_value=True)
    cfg.optionxform = str
    cfg.read(template)
    cfg.set("Data", "traj_data", "[" + ",".join(colvar_paths) + "]")
    cfg.set("Data", "initial_labels", "[" + ",".join(label_paths) + "]")
    for (sec, key), val in overrides.items():
        if cfg.has_section(sec):
            cfg.set(sec, key, val)
    with open(out_ini, "w") as fh:
        cfg.write(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="spib.yaml")
    ap.add_argument("--amino-dir", default=None, help="AMINO colvar dir (overrides config)")
    ap.add_argument("--out-dir", default=None, help="SPIB output dir (overrides config)")
    ap.add_argument("--dt", default=None, help="override the config's lag; writes dt=[DT]")
    ap.add_argument("--beta", default=None, help="override the config's beta; writes beta=[BETA]")
    ap.add_argument("--labels-from", default=None,
                    help="reuse the pca_labels/ in this dir instead of recomputing them "
                         "(screening sub-dirs share one label set)")
    a = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(Path(a.config).read_text())
    amino_dir = a.amino_dir or cfg.get("amino_colvar_dir")
    out_dir = a.out_dir or cfg.get("out_dir")
    if not amino_dir or not out_dir:
        raise SystemExit("ERROR: set amino_colvar_dir and out_dir (config or CLI)")
    os.makedirs(out_dir, exist_ok=True)

    if cfg.get("temps") or cfg.get("pressures"):
        raise ValueError("Use salt_concentrations (mM) in spib.yaml instead of temps or pressures")
    colvar_paths, manifest = discover_colvars(amino_dir, cfg.get("salt_concentrations"))
    salts = sorted({entry["salt_mM"] for entry in manifest["trajectories"]})
    print(f"[spib-prep] {len(colvar_paths)} colvars at {manifest['temperature_K']} K, NaCl (mM)={salts}")

    # Initial state labels: compute them (PCA + KMeans), or reuse a shared set.
    # Lags in a screening scan share one label set, so --labels-from points each
    # scan sub-dir at the base run's pca_labels/ instead of recomputing them.
    if a.labels_from:
        src = os.path.abspath(a.labels_from)
        shared = json.loads((Path(src).parent / "tm_manifest.json").read_text())
        if any(shared.get(k) != manifest[k] for k in ("condition", "temperature_K", "trajectories")):
            raise ValueError("Shared PCA labels and current AMINO inputs have different conditions or ordering")
        label_paths = [os.path.join(src, f"labels_{n}_pca.npy")
                       for n in range(len(colvar_paths))]
        missing = [p for p in label_paths if not os.path.isfile(p)]
        if missing:
            raise SystemExit(f"ERROR: --labels-from {src} is missing {len(missing)} "
                             f"label file(s), e.g. {os.path.basename(missing[0])}")
        link = os.path.join(out_dir, "pca_labels")
        if not os.path.exists(link):
            os.symlink(src, link)       # analyze_spib.py reads pca_labels/ from the run dir
        print(f"[spib-prep] reusing {len(label_paths)} labels from {src}")
    else:
        colvar_list = [np.load(p) for p in colvar_paths]
        print(f"[spib-prep] colvar shapes: {colvar_list[0].shape} ... x{len(colvar_list)}")
        labels, pca, proj = pca_kmeans_labels(
            colvar_list,
            n_comp=int(cfg.get("pca_n_comp", 50)),
            num_init_labels=int(cfg.get("num_init_labels", 100)),
            seed=int(cfg.get("random_seed", 42)))
        labels_dir = os.path.join(out_dir, "pca_labels")
        os.makedirs(labels_dir, exist_ok=True)
        label_paths = []
        for n, lab in enumerate(labels):
            p = os.path.join(labels_dir, f"labels_{n}_pca.npy")
            np.save(p, lab)
            label_paths.append(p)
        print(f"[spib-prep] wrote {len(label_paths)} PCA-KMeans label files "
              f"({cfg.get('num_init_labels', 100)} initial states)")

    # auto-generate config.ini (absolute paths so SPIB can run from anywhere)
    template = cfg.get("config_template",
                       os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "config.ini.template"))
    overrides = {}
    sp = cfg.get("spib", {})
    for key in ("dt", "d", "encoder_type", "neuron_num1", "neuron_num2"):
        if key in sp:
            overrides[("Model Parameters", key)] = str(sp[key])
    for key in ("batch_size", "beta", "learning_rate", "threshold", "patience",
                "refinements", "lr_scheduler_step_size", "lr_scheduler_gamma",
                "log_interval"):
        if key in sp:
            overrides[("Training Parameters", key)] = str(sp[key])
    for key in ("seed", "UpdateLabel", "SaveTrajResults"):
        if key in sp:
            overrides[("Other Controls", key)] = str(sp[key])
    if a.dt is not None:
        overrides[("Model Parameters", "dt")] = f"[{a.dt}]"
    if a.beta is not None:
        overrides[("Training Parameters", "beta")] = f"[{a.beta}]"
    out_ini = os.path.join(out_dir, "config.ini")
    write_config(template, out_ini,
                 [os.path.abspath(p) for p in colvar_paths],
                 [os.path.abspath(p) for p in label_paths], overrides)
    print(f"[spib-prep] wrote config.ini -> {out_ini}")

    # Each screening directory can be analysed independently of the base run.
    manifest_path = Path(out_dir) / "tm_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[spib-prep] wrote {manifest_path}")
    print(f"[spib-prep] done. Next: run SPIB with  test_model_advanced.py -config {out_ini}")


if __name__ == "__main__":
    main()
