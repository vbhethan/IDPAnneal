"""Regression tests for the module 3 to AMINO handoff."""
import tempfile
import unittest
from pathlib import Path

import mdtraj as md
import numpy as np

from run_amino import discover, dist_features, load_traj


class SaltInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "prep_tasks.tsv").write_text("3\t0\n3\t12.5\n")
        for salt, ions in [("0", 0), ("12.5", 2)]:
            folder = self.root / "rep_3" / f"S_{salt}"
            folder.mkdir(parents=True)
            top = md.Topology()
            chain = top.add_chain()
            for name in ("ALA", "GLY", "ALA"):
                res = top.add_residue(name, chain)
                top.add_atom("CA", md.element.carbon, res)
                if name != "GLY":
                    top.add_atom("CB", md.element.carbon, res)
            top.add_atom("O", md.element.oxygen, top.add_residue("HOH", chain))
            for element in (md.element.sodium, md.element.chlorine)[:ions]:
                name = element.symbol.upper()
                top.add_atom(name, element, top.add_residue(name, chain))
            xyz = np.random.default_rng(42).random((3, 8, 3))[:, :top.n_atoms]
            traj = md.Trajectory(xyz, top)
            traj[0].save_gro(str(folder / "system.gro"))
            traj.atom_slice(top.select("not water")).save_netcdf(str(folder / "traj_train.nc"))

    def test_protein_features_are_independent_of_ions(self):
        paths = discover(self.root, "traj_train.nc")
        self.assertEqual(list(paths), [(3, "0"), (3, "12.5")])
        a, b = [load_traj(files, "system.gro", 2) for files in paths.values()]
        self.assertEqual(a.xyz.shape, (2, 5, 3))
        np.testing.assert_allclose(a.xyz, b.xyz, atol=1e-6)
        for mode in ("CA", "CB"):
            d, pairs = dist_features(a, mode)
            self.assertEqual(d.shape, (2, 3))
            np.testing.assert_allclose(d, dist_features(b, mode, pairs)[0], atol=1e-6)

    def test_missing_window_and_subset(self):
        (self.root / "rep_3/S_0/traj_train.nc").unlink()
        with self.assertRaises(FileNotFoundError):
            discover(self.root, "traj_train.nc")
        self.assertEqual(list(discover(self.root, "traj_train.nc", [12.5])), [(3, "12.5")])


if __name__ == "__main__":
    unittest.main()
