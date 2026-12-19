"""Run with python -m unittest discover -s scripts from the repo root."""
import unittest
from unittest.mock import patch

import numpy as np

from audit_v2 import COUNTS, FAMILIES, split_ids
from fracture_metrics import adjusted_rand, fragments, scores
from validate_rules import fixed_groups, radius_groups, summarize


class SplitTests(unittest.TestCase):
    def setUp(self):
        families = [family for family, n in COUNTS.items() for _ in range(n)]
        self.shapes = [dict(id=i, md5=str(i), family=f) for i, f in enumerate(families)]

    def test_coverage_and_order(self):
        ids = split_ids(self.shapes)
        self.assertEqual(ids, split_ids(self.shapes[::-1]))
        self.assertEqual([len(ids[k]) for k in ("train", "validation", "test")], [1200, 300, 500])
        self.assertEqual(sorted(sum(ids.values(), [])), list(range(2000)))

    def test_duplicate_mesh_or_id(self):
        for key in ("id", "md5"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                split_ids(self.shapes[:-1] + [dict(self.shapes[-1], **{key: self.shapes[0][key]})])

    def test_family_leak(self):
        with patch.dict(FAMILIES, test=("arch", "beam", "wall")), self.assertRaises(ValueError):
            split_ids(self.shapes)


class MetricTests(unittest.TestCase):
    def test_connected_components_by_volume(self):
        links = np.array([[0, 1], [1, 2], [2, 3]])
        cut = np.array([[False, True, False], [False]*3, [True]*3])
        actual = fragments(links, cut, np.array([1., 2., 3., 4.]))
        np.testing.assert_array_equal(actual, [[1, 1, 0, 0], [0]*4, [3, 2, 1, 0]])

    def test_alternate_path_and_tie(self):
        links = np.array([[0, 1], [1, 2], [0, 2]])
        actual = fragments(links, np.array([[True, False, False], [True]*3]), np.ones(3))
        np.testing.assert_array_equal(actual, [[0, 0, 0], [0, 1, 2]])

    def test_ari_permutation_opposing_and_degenerate(self):
        a = np.array([[0, 0, 1, 1]]*2 + [[0]*4, [0, 1, 2, 3]])
        b = np.array([[1, 1, 0, 0], [0, 1, 0, 1], [0]*4, [3, 2, 1, 0]])
        np.testing.assert_allclose(adjusted_rand(a, b), [1, -.5, 1, 1])

    def test_volume_and_micro_f1(self):
        truth = np.array([[0, 0, 1, 1], [0]*4])
        pred = np.array([[0, 0, 1, 2], [0]*4])
        links = np.array([[0, 1], [1, 2], [2, 3]])
        stats = scores(truth, pred, links, np.array([6., 3., 2., 1.]))
        result = summarize(dict(cases=2, **{k: v.sum() for k, v in stats.items()}))
        self.assertAlmostEqual(result["f1"], 2/3)
        self.assertAlmostEqual(result["count_mae"], .5)
        self.assertAlmostEqual(result["accuracy"], 5/6)
        pred[0] = [0, 0, 0, 1]
        np.testing.assert_allclose(scores(truth, pred, links, np.array([6., 3., 2., 1.]))["iou"],
                                   [1/3, 1])

    def test_radius_tracks_hit_and_strength(self):
        xyz = np.arange(10.)[:, None]
        groups = radius_groups(xyz, np.ones(10), xyz[[0, -1]], np.array([.1, .3]))
        np.testing.assert_array_equal((groups != 0).sum(axis=1), [1, 3, 1, 3])
        np.testing.assert_array_equal(groups[:2], groups[2:, ::-1])
        self.assertEqual(len(np.unique(fixed_groups(xyz))), 6)


if __name__ == "__main__":
    unittest.main()
