"""
build_reference.py  --  module 5 (generation_and_backmapping)

Builds the backmapping reference (training.pkl) in FORMAT 1:
    Dict[salt_mM][idx][prop]
where salt_mM is the added NaCl concentration, idx is the cluster-center index
and prop holds per-frame, frame-aligned arrays:
    rg        radius of gyration (nm)                 md.compute_rg
    e2e       end-to-end CA(first)-CA(last) distance  md.compute_distances
    asph      asphericity                             md.asphericity
    spib1/2   SPIB latent, STANDARDIZED by the training reference's pooled
              mean and std (written to <out>_scaler.json); --raw-latents
              stores them unscaled
    dssp      per-residue 8-state DSSP codes          md.compute_dssp(simplified=False)
              shape (n_frames, n_residues); fractions (hel/beta/coil/alpha_hel)
              are derived downstream from these raw codes
    spib1     SPIB latent coordinate 1                (from SPIB representations)
    spib2     SPIB latent coordinate 2
    spib_label  global SPIB state index per frame     spib_labels_unique(labels)
    _traj     provenance: source trajectory file      (internal; for structure output)
    _frame    provenance: frame index in that traj    (internal; for structure output)

Combines MD-derived observables (rg/e2e/asph/dssp from module-3 trajectories)
with SPIB-derived latents + labels (from the SPIB stage output), frame-aligned.
The _traj/_frame provenance lets backmap.py optionally pull the exact matched
frames back out as a structure trajectory.
"""

import os
import glob
import json
import pickle
import argparse
from pathlib import Path

import numpy as np

from salt_scan import load_protein, salt_label


# ------------------------- user's helper functions (verbatim) -------------------------
def spib_labels_unique(spib_labels):
    """Global SPIB state index per frame, preserved across trajectories
    (the column index of the one-hot label, i.e. the original 100-label index)."""
    c_array = np.where(spib_labels == 1)[1]
    color_array = [col for col in c_array]
    return color_array
# -------------------------------------------------------------------------------------



# ------------------- trained-SPIB projection (for --project-spib / validation) -------------------
# Projects NEW MD (not part of SPIB training) through the SPIB model trained on
# the training MD, so validation.pkl lives in the SAME latent space as training.pkl.

def _relu(x):
    return np.maximum(0, x)


def load_spib_model(prefix, checkpoint=None, device="cpu"):
    """Load the trained SPIB encoder (.npy) + decoder (from the checkpoint
    state_dict). prefix is the SPIB output prefix; checkpoint defaults to
    <prefix>cpt0/IB_final_cpt.pt."""
    import torch
    import glob as _glob
    if checkpoint is None:
        # the checkpoint dir is "<prefix without trailing _>cpt0" (SPIB drops the
        # trailing underscore before cpt0). Try that, then a couple of fallbacks.
        cands = [f"{prefix.rstrip('_')}cpt0/IB_final_cpt.pt",
                 f"{prefix}cpt0/IB_final_cpt.pt"]
        cands += _glob.glob(f"{prefix.rstrip('_')}*cpt0/IB_final_cpt.pt")
        checkpoint = next((c for c in cands if os.path.isfile(c)), cands[0])
    enc_w = np.load(prefix + "z_mean_encoder_weight0.npy")
    enc_b = np.load(prefix + "z_mean_encoder_bias0.npy")
    sd = torch.load(checkpoint, map_location=device, weights_only=False)["state_dict"]
    dec_idx = sorted({int(k.split(".")[1]) for k in sd
                      if k.startswith("decoder.") and k.endswith(".weight")})
    dec = [(sd[f"decoder.{i}.weight"].cpu().numpy(),
            sd[f"decoder.{i}.bias"].cpu().numpy()) for i in dec_idx]
    return {"enc_w": enc_w, "enc_b": enc_b, "dec": dec}


def colvar_to_latent(colvar, model):
    """colvar features -> SPIB latent (encoder_mean): z = x @ W.T + b."""
    return np.asarray(colvar) @ model["enc_w"].T + model["enc_b"]


def spib_labels_from_latent(z, model):
    """SPIB state label per frame: run the decoder MLP (ReLU between Linear
    layers), argmax over the logits (the 100-state space)."""
    h = np.asarray(z)
    dec = model["dec"]
    for i, (W, b) in enumerate(dec):
        h = h @ W.T + b
        if i < len(dec) - 1:
            h = _relu(h)
    return np.argmax(h, axis=1)


def amino_colvar_on_traj(t, features_pkl, scaling_dir):
    """Recompute AMINO features on a protein-only trajectory in training order.

    The NetCDF still includes ions. load_protein removes them before this
    step, just as AMINO does before saving atom pairs. The old code mapped
    atom indices through their positions in a CA list. Using the saved
    indices directly also supports CB pairs with CA substituted for glycine.
    """
    import mdtraj as md
    with open(features_pkl, "rb") as fh:
        feats = pickle.load(fh)
    pairs = np.array([feature["pair"] for feature in feats.values()])
    d = md.compute_distances(t, pairs)
    mn = np.load(os.path.join(scaling_dir, "min_all.npy"))
    rg = np.load(os.path.join(scaling_dir, "range_all.npy"))
    return (d - mn) / rg
# -------------------------------------------------------------------------------------------------


def load_tm_manifest(spib_dir):
    """Read the SPIB tm_manifest.json: the trajectory-to-salt and center mapping."""
    with open(os.path.join(spib_dir, "tm_manifest.json")) as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or data.get("condition") != "salt_concentration":
        raise ValueError("Expected a salt_concentration SPIB manifest")
    return data


def spib_prefix(spib_subdir, select=None):
    """The SPIB output prefix in spib_subdir.

    A lag or beta scan writes every run into this one directory, so `select`
    (any unique substring of the filename, e.g. "b=0.0001" or "t=60_b=0.0001")
    names the one to read. Picking the wrong run builds the reference in a
    different latent space than the model was trained in."""
    hits = sorted(glob.glob(os.path.join(spib_subdir, "*_z_mean_encoder_weight0.npy")))
    if not hits:
        raise FileNotFoundError(f"no SPIB output in {spib_subdir}")
    if select:
        hits = [h for h in hits if select in os.path.basename(h)]
        if not hits:
            raise SystemExit(f"ERROR: no SPIB run matching {select!r} in {spib_subdir}")
    if len(hits) > 1:
        names = "\n  ".join(os.path.basename(h).replace("_z_mean_encoder_weight0.npy", "")
                            for h in hits)
        raise SystemExit(
            f"ERROR: {len(hits)} SPIB runs in {spib_subdir}:\n  {names}\n"
            f"Set spib_prefix in the config (or --spib-prefix) to the one the "
            f"model was trained on, e.g. spib_prefix: \"b=0.0001\"")
    return hits[0][: -len("z_mean_encoder_weight0.npy")]


def _n_frames(path, top=None):
    """Frame count of a .nc without loading coordinates when possible."""
    try:
        from netCDF4 import Dataset
        with Dataset(path) as nc:
            return int(nc.dimensions["frame"].size)
    except Exception:
        import mdtraj as _md
        return int(_md.load(path, top=top).n_frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="generation.yaml")
    ap.add_argument("--spib-dir", default=None, help="SPIB output dir (overrides config)")
    ap.add_argument("--md-root", default=None, help="MD trajectories root (overrides config)")
    ap.add_argument("--out", default=None, help="output training.pkl (overrides config)")
    ap.add_argument("--scaler-from", default=None,
                    help="a training reference whose scaler to reuse (the "
                         "pickle; its _scaler.json is read beside it). "
                         "Required with --validation.")
    ap.add_argument("--skip-provenance-check", action="store_true",
                    help="project even when amino_provenance.json disagrees "
                         "with the configured topology/selection (the latents "
                         "will not match what the encoder was trained on)")
    ap.add_argument("--raw-latents", action="store_true",
                    help="store spib1/spib2 unstandardized (the old behaviour)")
    ap.add_argument("--spib-prefix", default=None,
                    help="which SPIB run to read when the dir holds several "
                         "(any unique substring, e.g. 'b=0.0001'); overrides "
                         "spib_prefix in the config")
    ap.add_argument("--validation", action="store_true",
                    help="build a validation reference: implies --project-spib and "
                         "keep_frames=null (the whole trajectory). Use --hold-out-training "
                         "(or skip_frames in the config) to exclude the training window.")
    ap.add_argument("--hold-out-training", action="store_true",
                    help="with --validation, build from the frames AFTER the training "
                         "window: per cell, skip the first len(traj_train.nc) frames of "
                         "traj_joined.nc, so validation.pkl shares no frames with training.pkl.")
    ap.add_argument("--project-spib", action="store_true",
                    help="project NEW MD through the trained SPIB (for validation.pkl): "
                         "compute AMINO OPs, scale by training min/range, apply the "
                         "trained encoder+decoder for spib1/spib2/spib_label. Without "
                         "this, SPIB latents are read from the SPIB output (training.pkl).")
    a = ap.parse_args()

    import yaml
    import mdtraj as md
    cfg = yaml.safe_load(Path(a.config).read_text())
    spib_dir = a.spib_dir or cfg["spib_dir"]
    md_root = a.md_root or cfg["md_root"]
    out = a.out or cfg.get("reference_out", os.path.join(spib_dir, "training.pkl"))
    if cfg.get("md_layout", "framework") != "framework":
        raise ValueError("Salt scans require the framework rep_<center>/S_<mM> layout")
    top_selection = cfg.get("md_selection", "not water")    # subset topology to match stripped traj
    prot_selection = cfg.get("protein_selection", "protein")
    traj_name = cfg.get("traj_name", "traj_train.nc")
    if a.validation:
        traj_name = cfg.get("validation_traj_name", "traj_joined.nc")
    top_name = cfg.get("topology", "system.gro")
    keep_frames = cfg.get("keep_frames")                    # cap per traj (align w/ SPIB)
    if a.validation:
        a.project_spib = True
        keep_frames = None                                  # whole trajectory
        print("[ref] --validation: project-spib on, keep_frames ignored")
    skip_frames = cfg.get("skip_frames") or 0               # drop leading frames (held-out tail)
    rg_atoms = str(cfg.get("rg_atoms", "all")).upper()      # all | CA (clustering uses CA)
    if rg_atoms not in ("ALL", "CA"):
        raise SystemExit(f"ERROR: rg_atoms must be 'all' or 'CA', got {rg_atoms!r}")
    if not a.raw_latents and (a.validation or a.project_spib) \
            and not a.scaler_from:
        raise SystemExit(
            "ERROR: --validation / --project-spib needs --scaler-from "
            "<training.pkl> so the projected coordinates share the training "
            "coordinate system (or --raw-latents to store them unstandardized)")

    scan = load_tm_manifest(spib_dir)
    manifest = scan["trajectories"]
    prefix = spib_prefix(os.path.join(spib_dir, "SPIB"),
                         a.spib_prefix or cfg.get("spib_prefix"))
    if scan.get("spib_prefix") not in (None, os.path.basename(prefix)):
        raise ValueError("SPIB prefix disagrees with tm_manifest.json")
    print(f"[ref] {len(manifest)} trajectories at {scan['temperature_K']} K"
          + (f"; skip_frames={skip_frames}" if skip_frames else "")
          + f"; rg_atoms={rg_atoms}"
          + (f"; keep_frames={keep_frames}" if keep_frames else "")
          + (" [project-spib: trained-SPIB projection]" if a.project_spib else ""))

    # for --project-spib: load the trained SPIB model + AMINO features + training scaling
    spib_model = features_pkl = scaling_dir = None
    if a.project_spib:
        spib_model = load_spib_model(prefix)
        # the AMINO features + scaling live in the AMINO colvar dir, which SPIB's
        # config.ini points at (traj_data = <amino_colvar_dir>/colvar_<i>_S_<mM>.npy).
        # Config keys override; else derive from config.ini; else fall back.
        amino_colvar_dir = None
        cfgini = os.path.join(spib_dir, "config.ini")
        if os.path.isfile(cfgini):
            import configparser
            cp = configparser.ConfigParser(allow_no_value=True); cp.optionxform = str
            cp.read(cfgini)
            raw = cp.get("Data", "traj_data", fallback="").replace("[", "").replace("]", "")
            first = raw.split(",")[0].strip()
            if first:
                amino_colvar_dir = os.path.dirname(first)
        features_pkl = cfg.get("amino_features") or (
            os.path.join(amino_colvar_dir, "amino_selected_features.pkl")
            if amino_colvar_dir else
            os.path.join(spib_dir, "spib_inputs", "amino_selected_features.pkl"))
        scaling_dir = cfg.get("amino_scaling_dir") or (
            amino_colvar_dir or os.path.join(spib_dir, "spib_inputs"))
        print(f"[ref] trained SPIB loaded (decoder {len(spib_model['dec'])} layers); "
              f"features={os.path.basename(features_pkl)}")

        # What AMINO did, if it recorded it. The feature indices are indices
        # into that topology, computed after that preprocessing, so a
        # mismatch here means the projection would feed the encoder features
        # it was never trained on -- which looks plausible and is wrong.
        _prov_path = os.path.join(os.path.dirname(features_pkl),
                                  "amino_provenance.json")
        if not os.path.isfile(_prov_path):
            _prov_path = os.path.join(os.path.dirname(features_pkl), "..", "amino_provenance.json")
        if os.path.isfile(_prov_path):
            import json as _json
            with open(_prov_path) as _fh:
                _prov = _json.load(_fh)
            print(f"[ref] AMINO provenance: {_prov}")
            _mismatch = []
            if _prov.get("feature_selection") != "protein":
                _mismatch.append("expected protein-only AMINO feature indices")
            if _prov.get("topology") not in (None, top_name):
                _mismatch.append(f"topology {_prov['topology']!r} "
                                 f"vs configured {top_name!r}")
            if _prov.get("selection") not in (None, top_selection):
                _mismatch.append(f"selection {_prov['selection']!r} "
                                 f"vs configured {top_selection!r}")
            if _prov.get("superpose") not in (None, "own_frame_0"):
                _mismatch.append(f"superpose {_prov['superpose']!r}, which "
                                 f"this projection does not reproduce")
            if _mismatch and a.skip_provenance_check:
                print("[ref] WARNING: provenance mismatch, continuing anyway:")
                for _m in _mismatch:
                    print(f"[ref]   {_m}")
                _mismatch = []
            if _mismatch:
                raise SystemExit(
                    "ERROR: the AMINO features were computed differently "
                    "from how this projection would compute them:\n  "
                    + "\n  ".join(_mismatch)
                    + "\nThe projected latents would be wrong. Fix the "
                      "config to match, or pass --skip-provenance-check if "
                      "you are certain.")
        else:
            print("[ref] no amino_provenance.json beside the features; "
                  "assuming the AMINO defaults (system.gro, not water, "
                  "whole + superpose on frame 0)")

    reference = {}
    atom_order = None
    for e in manifest:
        k, center, salt = e["traj"], e["center"], float(e["salt_mM"])
        if center in reference.get(salt, {}):
            raise ValueError(f"Duplicate center {center} at {salt} mM")
        # A non-strict TM run may have excluded missing representations.
        # Backmapping verifies that every trajectory retained by the seed exists.
        if not a.project_spib and not os.path.isfile(f"{prefix}traj{k}_mean_representation0.npy"):
            print(f"[ref] WARNING skipping missing SPIB representation for trajectory {k}")
            continue
        # The manifest identifies one self-contained directory per center and salt.
        # A shared topology can have the wrong ion count, and concatenating raw
        # restart segments can duplicate frames and break alignment with SPIB.
        directory = Path(md_root) / f"rep_{center}" / f"S_{salt_label(salt)}"
        traj_f = str(directory / traj_name)
        top_f = str(directory / top_name)
        cell_skip = int(skip_frames)
        if a.hold_out_training:
            cell_skip = max(cell_skip, _n_frames(str(directory / "traj_train.nc")))
        if not os.path.isfile(traj_f) or not os.path.isfile(top_f):
            if a.validation:
                print(f"[ref] WARNING missing validation MD in {directory}")
                continue
            raise FileNotFoundError(f"Expected {traj_name} and {top_name} in {directory}")
        t_sub = load_protein(traj_f, top_f, top_selection)
        atoms = [(atom.residue.index, atom.residue.name, atom.name) for atom in t_sub.topology.atoms]
        if atom_order is not None and atoms != atom_order:
            raise ValueError(f"Protein atom order differs in {top_f}")
        atom_order = atoms
        nf = t_sub.n_frames
        if cell_skip:
            if nf <= cell_skip:
                print(f"[ref] WARNING skip (only {nf} frames, skip="
                      f"{cell_skip}): {traj_f}")
                continue
            t_sub = t_sub[cell_skip:]
            nf = t_sub.n_frames
        if keep_frames is not None:
            nf = min(nf, int(keep_frames))
            t_sub = t_sub[:nf]

        if a.project_spib:
            # trained-SPIB projection: AMINO OPs -> training scaling -> encoder/decoder
            #
            # The same preprocessing run_amino.py applied before computing
            # the colvars SPIB trained on: molecules made whole, then the
            # trajectory superposed on its OWN frame 0. Without it the
            # features are not the ones the encoder was trained on.
            if t_sub.unitcell_vectors is not None:
                t_sub = t_sub.make_molecules_whole()
            _ca = t_sub.topology.select("name CA")
            if len(_ca):
                t_sub = t_sub.superpose(t_sub, 0, atom_indices=_ca)
            colvar = amino_colvar_on_traj(t_sub, features_pkl, scaling_dir)
            z = colvar_to_latent(colvar, spib_model)
            spib1spib2 = z
            spib_label = np.asarray(spib_labels_from_latent(z, spib_model))
        else:
            # training.pkl: read SPIB's own representations + labels for this traj
            spib1spib2 = np.load(f"{prefix}traj{k}_mean_representation0.npy")
            labels = np.load(f"{prefix}traj{k}_labels0.npy")
            spib_label = np.asarray(spib_labels_unique(labels))[cell_skip:]
            spib1spib2 = spib1spib2[cell_skip:]
            if not len(spib1spib2) or spib1spib2.shape[1] != 2:
                raise ValueError(f"Expected nonempty 2D SPIB representations for trajectory {k}")

        # protein-only for rg/dssp/e2e
        t = t_sub.atom_slice(t_sub.topology.select(prot_selection))
        # align frame counts (use the min); warn on mismatch
        n = min(t.n_frames, len(spib1spib2), len(spib_label))
        if not (t.n_frames == len(spib1spib2) == len(spib_label)):
            print(f"[ref] NOTE NaCl={salt} mM center={center}: frame counts differ "
                  f"(MD {t.n_frames}, spib {len(spib1spib2)}, labels {len(spib_label)}) "
                  f"-> using first {n}")
        t = t[:n]
        rg = md.compute_rg(t.atom_slice(t.topology.select("name CA"))
                           if rg_atoms == "CA" else t)
        asph = md.asphericity(t)
        ca = t.topology.select("name CA")
        e2e = md.compute_distances(t, [[ca[0], ca[-1]]])[:, 0] if len(ca) >= 2 else np.full(n, np.nan)
        dssp = md.compute_dssp(t, simplified=False)          # (n, n_res) 8-state codes

        reference.setdefault(salt, {})[center] = {
            "rg": rg[:n], "e2e": e2e[:n], "asph": asph[:n],
            "dssp": dssp[:n],
            "spib1": spib1spib2[:n, 0], "spib2": spib1spib2[:n, 1],
            "spib_label": spib_label[:n],
            "_traj": traj_f, "_top": top_f, "_top_selection": top_selection,
            "_frame": np.arange(n) + cell_skip,
            "_temperature_K": scan["temperature_K"], "_spib_prefix": os.path.basename(prefix),
            "_spib_traj": k, "_standardized": not a.raw_latents,
        }
        print(f"[ref] NaCl={salt} mM center={center}: {n} frames")

    # ---- standardize the latents -----------------------------------------
    # The scaler is the TRAINING reference's pooled mean and std. A
    # validation reference reuses it instead of computing its own: two
    # scalers would put the two ensembles in two coordinate systems while
    # labelling both SPIB_1 and SPIB_2.
    if not reference:
        raise ValueError("No reference trajectories available")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    if not a.raw_latents:
        if a.scaler_from:
            sp = os.path.splitext(a.scaler_from)[0] + "_scaler.json"
            if not os.path.isfile(sp):
                raise SystemExit(
                    f"ERROR: no scaler at {sp}. Build the training reference "
                    f"first, or pass --raw-latents.")
            with open(sp) as fh:
                sc = json.load(fh)
            mean, std = np.asarray(sc["mean"]), np.asarray(sc["std"])
            print(f"[ref] scaler from {os.path.basename(sp)}: "
                  f"mean {mean.round(4)} std {std.round(4)}")
        elif a.validation or a.project_spib:
            raise SystemExit(
                "ERROR: --validation needs --scaler-from <training.pkl> so the "
                "projected coordinates share the training coordinate system "
                "(or --raw-latents to store them unstandardized)")
        else:
            pooled = np.concatenate([
                np.column_stack([reference[T][c]["spib1"],
                                 reference[T][c]["spib2"]])
                for T in reference for c in reference[T]])
            mean, std = pooled.mean(axis=0, dtype=np.float64), pooled.std(axis=0, dtype=np.float64)
            std[std == 0] = 1.0
            print(f"[ref] scaler from this reference: "
                  f"mean {mean.round(4)} std {std.round(4)}")
        for T in reference:
            for c in reference[T]:
                e = reference[T][c]
                for i, key in enumerate(("spib1", "spib2")):
                    e[key] = ((np.asarray(e[key], dtype=np.float64) - mean[i])
                              / std[i]).astype(np.float32)
        sp_out = os.path.splitext(out)[0] + "_scaler.json"
        with open(sp_out, "w") as fh:
            json.dump({"mean": mean.tolist(), "std": std.tolist(),
                       "source": os.path.basename(a.scaler_from)
                       if a.scaler_from else "self"}, fh, indent=1)
        print(f"[ref] wrote {sp_out}")

    with open(out, "wb") as fh:
        pickle.dump(reference, fh)
    nsalt = len(reference); ntraj = sum(len(v) for v in reference.values())
    print(f"[ref] wrote {out}  ({nsalt} concentrations, {ntraj} trajectories, format 1)")


if __name__ == "__main__":
    main()
