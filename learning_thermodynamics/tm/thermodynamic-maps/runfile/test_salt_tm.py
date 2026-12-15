"""Run from thermodynamic-maps with PYTHONPATH=src python runfile/test_salt_tm.py."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train_tm
from tm.core.loader import NumpyTrajectoryDataset, scale_salt


class SaltTraining(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "tm_manifest.json"
        entries = []
        for k, salt in enumerate([0, 12.5, 100, 12.5]):
            source = f"colvar_{k}_S_{salt}.npy"
            entries.append(dict(traj=k, center=k, salt_mM=salt, file=source))
            # Even if present, the AMINO input must never replace the SPIB output.
            np.save(self.root / source, np.zeros((20, 5)))
            data = np.random.default_rng(k).normal(size=(8, 2))
            np.save(self.root / f"test_traj{k}_mean_representation0.npy", data)
        self.manifest = dict(condition="salt_concentration", temperature_K=298.5,
                             spib_prefix="test_", trajectories=entries[::-1])
        self.path.write_text(json.dumps(self.manifest))

    def dataset(self, **kwargs):
        return NumpyTrajectoryDataset.from_manifest(
            self.path, self.root, "test_", "_mean_representation0.npy", **kwargs)

    def test_controls_and_sample_moments(self):
        data = self.dataset(fixed_prior_variance=2., salt_tilt_min=-2., salt_tilt_max=2.)
        self.assertEqual(data.data_shape, [1, 3, 2])
        np.testing.assert_allclose(data.pressures, np.repeat([-2, -1.5, 2, -1.5], 8))
        prior = train_tm.GlobalEquilibriumHarmonicPrior(
            shape=data.data_shape, channels_info={"coordinate": [0], "fluctuation": [1], "mean": [2]})
        torch.manual_seed(42)
        for i, expected in [(0, -2.), (8, -1.5), (16, 2.)]:
            _, variance, mean, state = data[i]
            np.testing.assert_allclose(state[1], 2.)
            np.testing.assert_allclose(state[2], expected)
            samples = prior.sample(5000, pressures=mean, temperatures=variance)[:, 0]
            self.assertAlmostEqual(samples.mean().item(), expected, delta=0.07)
            self.assertAlmostEqual(samples.var().item(), 2., delta=0.12)

    def test_missing_and_single_salt(self):
        (self.root / "test_traj2_mean_representation0.npy").unlink()
        with self.assertRaises(FileNotFoundError):
            self.dataset()
        data = self.dataset(strict=False)
        np.testing.assert_array_equal(data.metadata()["training_salts_mM"], [0, 12.5])
        np.testing.assert_array_equal(data.pressures, np.repeat([-1, 1, 1], 8))
        (self.root / "test_traj0_mean_representation0.npy").unlink()
        np.testing.assert_array_equal(self.dataset(strict=False).pressures, 0.)
        with self.assertRaises(ValueError):
            scale_salt(25., 12.5, 12.5)

    def test_invalid_controls(self):
        for kwargs in (dict(fixed_prior_variance=0), dict(salt_tilt_min=2)):
            with self.assertRaises(ValueError):
                self.dataset(**kwargs)
        del self.manifest["trajectories"][0]["salt_mM"]
        self.path.write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, "salt_mM"):
            self.dataset()

    def test_training_handoff(self):
        root = str(self.root)
        args = ["train_tm", "--manifest", str(self.path), "--file-prefix", "test_",
                "--data-dir", root, "--model-dir", root, "--output-dir", root,
                "--epochs", "1", "--train-batch-size", "8", "--model-dim", "16",
                "--diffusion-timesteps", "10", "--fixed-prior-variance", "0.75",
                "--salt-tilt-min", "-3", "--salt-tilt-max", "2"]
        with patch("sys.argv", args):
            train_tm.main()
        self.assertTrue((self.root / "model_latest.pt").is_file())
        meta = torch.load(self.root / "run_metadata.pt", weights_only=False)
        self.assertEqual(meta["temperature_K"], 298.5)
        self.assertEqual(meta["fixed_prior_variance"], 0.75)
        self.assertEqual(meta["condition"], "salt_concentration")
        salts = meta["training_salts_mM"]
        np.testing.assert_array_equal(salts, [0, 12.5, 100])
        mapped = scale_salt(salts, min(salts), max(salts), meta["salt_tilt_min"], meta["salt_tilt_max"])
        np.testing.assert_allclose(mapped, [-3, -2.375, 2])


if __name__ == "__main__":
    unittest.main()
