"""Exercise salt-conditioned sampling and protein backmapping with synthetic MD."""
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch

import mdtraj as md
import numpy as np
import torch

from salt_scan import sample_conditions, salt_label
import train_tm
import sample_tm
import build_reference
import backmap


def run(module, *args):
    with patch("sys.argv", [module.__name__, *map(str, args)]):
        module.main()


class SaltGeneration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.cfg = root / "generation.yaml"
        self.cfg.write_text("backmap_max_distance: 0.01\n")
        self.spib = root / "SPIB"
        self.spib.mkdir()
        self.samples = root / "samples"
        self.reference = root / "training.pkl"
        self.meta = root / "run_metadata.pt"
        self.manifest = root / "tm_manifest.json"
        self.xyz = {}
        self.latents = {}
        entries = []
        for k, salt in enumerate([0, 12.5]):
            folder = root / "rep_3" / f"S_{salt}"
            folder.mkdir(parents=True)
            top = md.Topology()
            chain = top.add_chain()
            for _ in range(4):
                res = top.add_residue("ALA", chain)
                for name, elem in zip(["N", "CA", "C", "O"], "NCCO"):
                    top.add_atom(name, md.element.get_by_symbol(elem), res)
            top.add_atom("O", md.element.oxygen, top.add_residue("HOH", chain))
            if salt:
                for element in [md.element.sodium, md.element.chlorine]:
                    name = element.symbol.upper()
                    top.add_atom(name, element, top.add_residue(name, chain))
            rng = np.random.default_rng(k)
            t = md.Trajectory(rng.random((8, top.n_atoms, 3)), top)
            self.xyz[salt] = t.xyz[:, :16]
            t[0].save_gro(str(folder / "system.gro"))
            t.atom_slice(top.select("not water")).save_netcdf(str(folder / "traj_train.nc"))
            entries.append(dict(traj=k, center=3, salt_mM=salt))
            self.latents[salt] = rng.normal(size=(8, 2)) + k * 5
            np.save(self.spib / f"test_traj{k}_mean_representation0.npy", self.latents[salt])
            np.save(self.spib / f"test_traj{k}_labels0.npy", np.eye(2)[np.arange(8) % 2])
        np.save(self.spib / "test_z_mean_encoder_weight0.npy", np.eye(2))
        self.manifest.write_text(json.dumps(dict(condition="salt_concentration", temperature_K=298.5,
                                                 spib_prefix="test_", trajectories=entries)))

    def test_pipeline(self):
        root = self.root
        run(build_reference, "--config", self.cfg, "--spib-dir", root, "--md-root", root,
            "--out", self.reference)
        run(train_tm, "--manifest", self.manifest, "--data-dir", self.spib,
            "--file-prefix", "test_", "--model-dir", root, "--output-dir", root,
            "--epochs", 1, "--train-batch-size", 8, "--model-dim", 16,
            "--diffusion-timesteps", 10, "--fixed-prior-variance", 0.7,
            "--salt-tilt-min", -2, "--salt-tilt-max", 4)
        meta = torch.load(self.meta, map_location="cpu", weights_only=False)
        self.assertEqual([c["mean"] for c in sample_conditions(meta)], [-2, 4])
        run(sample_tm, "--metadata", self.meta, "--model-dir", root,
            "--sample-salts", 6.25, 6.35, "--output-dir", self.samples,
            "--num-samples", 3, "--sample-batch-size", 2)
        index = json.loads((self.samples / "samples.json").read_text())
        self.assertEqual(index["conditions"][0], dict(salt_mM=6.25, mean=1, variance=0.7))
        generated = backmap.load_generated(self.samples, meta)
        self.assertEqual(list(generated), [6.25, 6.35])
        self.assertTrue(np.isfinite(generated[6.25]).all())

        # Force interleaved nearest neighbours from both ion counts.
        matches = [(0, 2), (12.5, 5), (0, 6)]
        raw = np.stack([self.latents[s][i] for s, i in matches])
        z = (raw - meta["latent_mean"]) / meta["latent_std"]
        folder = self.samples / "S_6.25"
        for i, batch in enumerate([z[:2], z[2:], z]):  # stale third batch is ignored
            np.savez(folder / f"samples_idx={i}.npz", target=batch)
        run(backmap, "--config", self.cfg, "--samples-dir", self.samples,
            "--metadata", self.meta, "--reference", self.reference,
            "--out", root / "out.pkl", "--emit-structures", "--emit-provenance")
        result = pickle.loads((root / "out.pkl").read_bytes())
        self.assertEqual(set(result), {6.25, 6.35})
        np.testing.assert_allclose(result[6.25]["eps"], 0, atol=1e-5)
        prefix = root / "backmapped_structures/backmapped_S_6.25"
        with np.load(f"{prefix}_prov.npz") as prov:
            np.testing.assert_array_equal(prov["source_salt_mM"], [0, 12.5, 0])
            np.testing.assert_array_equal(prov["frame"], [2, 5, 6])
        frames = md.load(f"{prefix}.dcd", top=f"{prefix}_top.pdb")
        np.testing.assert_allclose(frames.xyz, [self.xyz[s][i] for s, i in matches], atol=1e-5)

    def test_held_out_projection(self):
        root = self.root
        args = ["--config", self.cfg, "--spib-dir", root, "--md-root", root]
        run(build_reference, *args, "--out", self.reference)
        inputs = root / "spib_inputs"
        inputs.mkdir()
        (root / "amino_provenance.json").write_text('{"feature_selection":"protein"}')
        (root / "config.ini").write_text(f"[Data]\ntraj_data = [{inputs}/colvar_3_S_0.npy]\n")
        features = {"f0": {"pair": [1, 5]}, "f1": {"pair": [5, 9]}}
        (inputs / "amino_selected_features.pkl").write_bytes(pickle.dumps(features))
        np.save(inputs / "min_all.npy", np.zeros(2))
        np.save(inputs / "range_all.npy", np.ones(2))
        np.save(self.spib / "test_z_mean_encoder_bias0.npy", np.zeros(2))
        checkpoint = self.spib / "testcpt0"
        checkpoint.mkdir()
        torch.save({"state_dict": {"decoder.0.weight": torch.eye(2),
                                   "decoder.0.bias": torch.zeros(2)}}, checkpoint / "IB_final_cpt.pt")
        for folder in (root / "rep_3").iterdir():
            top = md.load(str(folder / "system.gro")).topology
            t = md.load(str(folder / "traj_train.nc"), top=top.subset(top.select("not water")))
            t.join(t[:2], check_topology=False).save_netcdf(str(folder / "traj_joined.nc"))
        run(build_reference, *args, "--out", root / "validation.pkl", "--validation",
            "--hold-out-training", "--scaler-from", self.reference)
        validation = pickle.loads((root / "validation.pkl").read_bytes())
        scaler = json.loads((root / "training_scaler.json").read_text())
        for salt, xyz in self.xyz.items():
            entry = validation[salt][3]
            np.testing.assert_array_equal(entry["_frame"], [8, 9])
            expected = np.linalg.norm(xyz[:2, 1] - xyz[:2, 5], axis=1)
            raw = entry["spib1"] * scaler["std"][0] + scaler["mean"][0]
            np.testing.assert_allclose(raw, expected, atol=1e-5)

    def test_single_concentration(self):
        meta = dict(condition="salt_concentration", training_salts_mM=[0],
                    fixed_prior_variance=1., salt_tilt_min=-1., salt_tilt_max=1.)
        self.assertEqual(sample_conditions(meta)[0]["mean"], 0.)
        for invalid in ([1], [0, 0], [-1]):
            with self.assertRaises(ValueError):
                sample_conditions(meta, invalid)
        self.assertEqual(salt_label(50.), "50")
        self.assertEqual(salt_label(0.0000001), "0.0000001")


if __name__ == "__main__":
    unittest.main()
