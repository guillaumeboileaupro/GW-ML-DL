# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import replace
import json
import unittest

from gw_ml_dl.contracts import DatasetSplit
from gw_ml_dl.splits import SplitManifest, SplitSample, fit_on_train


def samples():
    """Two correlated windows per realization, one universe per partition."""
    return tuple(SplitSample(f"{partition}-{window}", f"u-{partition}", f"c-{partition}",
                             f"r-{partition}", partition)
                 for partition in ("train", "validation", "test") for window in range(2))


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.manifest = SplitManifest(samples())

    def test_partitions_and_admission_groups(self):
        self.assertEqual(self.manifest.sample_ids("train"), ("train-0", "train-1"))
        self.assertEqual(self.manifest.realization_split(),
                         DatasetSplit(("r-train",), ("r-validation",), ("r-test",)))

    def test_overlap_at_each_level(self):
        rows = samples()
        for level in ("universe", "catalog", "realization"):
            for source, target in ((0, 2), (0, 4), (2, 4)):
                changed = list(rows)
                changed[target] = replace(rows[target], **{level: getattr(rows[source], level)})
                with self.subTest(level=level, target=target), \
                        self.assertRaisesRegex(ValueError, level):
                    SplitManifest(tuple(changed))

    def test_correlated_windows_cannot_be_separated(self):
        rows = samples()
        with self.assertRaises(ValueError):
            SplitManifest((*rows[:1], replace(rows[1], partition="test"), *rows[2:]))

    def test_inapplicable_levels(self):
        noise = tuple(replace(s, universe=None, catalog=None) for s in samples())
        self.assertEqual(SplitManifest(noise).sample_ids("test"), ("test-0", "test-1"))
        for level in ("universe", "catalog"):
            partial = (replace(samples()[0], **{level: None}), *samples()[1:])
            with self.assertRaisesRegex(ValueError, "only part"):
                SplitManifest(partial)

    def test_round_trip_and_digest(self):
        text = self.manifest.to_json()
        restored = SplitManifest.from_json(text)
        self.assertEqual(set(restored.samples), set(self.manifest.samples))
        self.assertEqual(restored.sha256, self.manifest.sha256)
        self.assertEqual(SplitManifest(samples()[::-1]).sha256, self.manifest.sha256)
        renamed = SplitManifest((replace(samples()[0], sample_id="other"), *samples()[1:]))
        self.assertNotEqual(renamed.sha256, self.manifest.sha256)

    def test_invalid_json(self):
        def edited(change):
            data = json.loads(self.manifest.to_json())
            change(data)
            return json.dumps(data)

        for change in (lambda d: d.update(schema="gw-ml-dl/split-manifest/2"),
                       lambda d: d.update(extra=1), lambda d: d.pop("schema"),
                       lambda d: d["samples"][0].pop("universe"),
                       lambda d: d["samples"][0].update(note="x"),
                       lambda d: d["samples"][0].update(realization=3),
                       lambda d: d["samples"][0].update(universe="u-train"),
                       lambda d: d.update(samples=[])):
            with self.assertRaises(ValueError):
                SplitManifest.from_json(edited(change))
        for text in ("[]", "not json"):
            with self.assertRaises(ValueError):
                SplitManifest.from_json(text)

    def test_invalid_samples(self):
        valid = samples()[0]
        for change in ({"sample_id": " "}, {"realization": ""}, {"realization": None},
                       {"universe": ""}, {"catalog": 1}, {"partition": "holdout"}):
            with self.subTest(change), self.assertRaises(ValueError):
                replace(valid, **change)
        with self.assertRaises(ValueError):
            SplitManifest((valid, *samples()))
        with self.assertRaises(ValueError):
            SplitManifest(samples()[:4])
        with self.assertRaises(ValueError):
            self.manifest.sample_ids("all")


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.manifest = SplitManifest(samples())

    def test_training_statistics(self):
        mean = fit_on_train(self.manifest, ("train-1", "train-0"), (1., 3.),
                            lambda rows: sum(rows)/len(rows))
        self.assertEqual(mean, 2)

    def test_rejection_happens_before_fit(self):
        def unexpected(rows):
            self.fail("fit must not run")

        for ids, rows in ((("train-0", "test-0"), (1., 100.)),
                          (("validation-0",), (1.,)), (("unknown",), (1.,)),
                          (("train-0", "train-0"), (1., 1.)),
                          (("train-0",), (1., 2.)), ((), ())):
            with self.subTest(ids), self.assertRaises(ValueError):
                fit_on_train(self.manifest, ids, rows, unexpected)

    def test_scikit_learn_scaler(self):
        try:
            import numpy as np
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            self.skipTest("optional scikit-learn adapter")
        scaler = fit_on_train(self.manifest, self.manifest.sample_ids("train"),
                              np.array([[1., 10.], [3., 30.]]), StandardScaler().fit)
        np.testing.assert_allclose(scaler.mean_, [2, 20], rtol=1e-15)
        np.testing.assert_allclose(scaler.scale_, [1, 10], rtol=1e-15)
        # Held-out rows use training statistics and keep their offset.
        np.testing.assert_allclose(scaler.transform([[102., 20.]]), [[100, 0]], rtol=1e-15)


if __name__ == "__main__":
    unittest.main()
