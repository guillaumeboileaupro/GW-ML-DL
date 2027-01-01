# SPDX-License-Identifier: GPL-3.0-only
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from gw_ml_dl import evaluation_evidence


class EvidenceTests(unittest.TestCase):
    def test_command_and_files(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)/"evidence"
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(evaluation_evidence.main([str(out), "--seed", "3"]), 0)
            evidence = json.loads((out/"evidence.json").read_text())
            self.assertEqual(json.loads(stdout.getvalue()), evidence)
            self.assertEqual(evidence["qualification"], "numerical fixture")
            self.assertEqual(set(evidence["files_sha256"]), {"evaluation.npz"})
            self.assertEqual({p.name for p in out.iterdir()},
                             set(evidence["files_sha256"]) | {"evidence.json"})
            for name, digest in evidence["files_sha256"].items():
                self.assertEqual(hashlib.sha256((out/name).read_bytes()).hexdigest(), digest)
            first = {p.name: p.read_bytes() for p in out.iterdir()}
            evaluation_evidence.write(Path(root)/"again", 3)
            self.assertEqual(first, {p.name: p.read_bytes()
                                     for p in (Path(root)/"again").iterdir()})
            with self.assertRaises(FileExistsError):
                evaluation_evidence.write(out, 3)

    def test_seeds_and_transfer_shift(self):
        for seed in range(5):
            evidence = evaluation_evidence.build(seed)[1]
            self.assertTrue(evidence["passed"], seed)
            full = evidence["measurements"]["metrics"]["full"]["shift"]
            self.assertLess(max(m["coverage_90"] for m in full.values()), .5)
            # A posterior that is too narrow does not have uniform ranks.
            self.assertGreater(evidence["measurements"]["narrow_posterior_rank_chi_square"],
                               evaluation_evidence.CHI_SQUARE_4)
        for seed in (-1, 1.5, True, 2**53):
            with self.assertRaises(ValueError):
                evaluation_evidence.build(seed)

    def test_undercoverage_is_reported(self):
        real = evaluation_evidence.calibration_radius
        with mock.patch.object(evaluation_evidence, "calibration_radius",
                               lambda *args: .5*real(*args)):
            evidence = evaluation_evidence.build(1)[1]
        self.assertFalse(evidence["passed"])
        self.assertFalse(evidence["checks"]["full_coverage_max_standard_errors"]["passed"])


if __name__ == "__main__":
    unittest.main()
