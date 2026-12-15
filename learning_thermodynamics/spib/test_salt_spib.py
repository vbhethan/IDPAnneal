"""Exercise SPIB preparation and analysis with synthetic AMINO output."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import analyze_spib
import prep_spib


class SaltSPIB(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.inputs = self.root / "spib_inputs"
        self.inputs.mkdir()
        self.out = self.root / "spib"
        self.cfg = self.root / "spib.yaml"
        self.cfg.write_text("num_init_labels: 3\npca_n_comp: 2\n")
        provenance = {"temperature_K": 298.5, "salt_mM": [100, 0, 12.5]}
        (self.root / "amino_provenance.json").write_text(json.dumps(provenance))
        rng = np.random.default_rng(21)
        for salt in (100, 0, 12.5):
            for center in (10, 2):
                data = rng.normal(size=(150 + center, 3))
                np.save(self.inputs / f"colvar_{center}_S_{salt}.npy", data)
        # A previous run can leave unrelated files in the same directory.
        for suffix in ("300", "S_50"):
            np.save(self.inputs / f"colvar_2_{suffix}.npy", np.zeros((1, 3)))

    def prepare(self, out, *extra):
        args = ["prep_spib.py", "--config", str(self.cfg), "--amino-dir", str(self.root),
                "--out-dir", str(out), *extra]
        with patch("sys.argv", args):
            prep_spib.main()

    def test_screening_and_analysis(self):
        self.prepare(self.out)
        screen = self.out / "screening_dt/dt_10"
        self.prepare(screen, "--dt", "10", "--labels-from", str(self.out / "pca_labels"))
        manifest = json.loads((screen / "tm_manifest.json").read_text())
        self.assertEqual(manifest["temperature_K"], 298.5)
        self.assertEqual(manifest["condition"], "salt_concentration")
        entries = manifest["trajectories"]
        self.assertEqual([(e["salt_mM"], e["center"]) for e in entries],
                         [(s, i) for s in (0, 12.5, 100) for i in (2, 10)])
        np.testing.assert_array_equal(analyze_spib.salts_from_manifest(screen),
                                      [0, 0, 12.5, 12.5, 100, 100])
        # Stand in for GPU training with two-dimensional model outputs.
        model = screen / "SPIB"
        model.mkdir()
        np.save(model / "test_z_mean_encoder_weight0.npy", np.eye(2))
        for k, entry in enumerate(entries):
            labels = np.load(screen / f"pca_labels/labels_{k}_pca.npy")
            data = np.load(self.inputs / entry["file"])
            self.assertEqual(len(labels), len(data))
            np.save(model / f"test_traj{k}_mean_representation0.npy", data[:, :2])
            np.save(model / f"test_traj{k}_labels0.npy", labels)
        with patch("sys.argv", ["analyze_spib.py", "--spib-out", str(screen), "--bins", "10"]):
            analyze_spib.main()
        self.assertTrue((screen / "free_energy_per_salt.png").is_file())
        entries[0]["file"] = entries[1]["file"]
        (screen / "tm_manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "trajectory order"):
            analyze_spib.salts_from_manifest(screen)

    def test_changed_subset_cannot_reuse_labels(self):
        self.prepare(self.out)
        self.cfg.write_text("salt_concentrations: [12.5]\n")
        with self.assertRaisesRegex(ValueError, "Shared PCA labels"):
            self.prepare(self.out / "screening_beta/beta_0.01", "--beta", "0.01",
                         "--labels-from", str(self.out / "pca_labels"))

    def test_subset_and_missing_salt(self):
        paths, _ = prep_spib.discover_colvars(self.inputs, [12.5, 0])
        self.assertEqual([p.name for p in paths],
                         [f"colvar_{i}_S_{s}.npy" for s in (0, 12.5) for i in (2, 10)])
        with self.assertRaises(ValueError):
            prep_spib.discover_colvars(self.root, [50])
        for path in self.inputs.glob("*_S_100.npy"):
            path.unlink()
        with self.assertRaises(FileNotFoundError):
            prep_spib.discover_colvars(self.root)


if __name__ == "__main__":
    unittest.main()
