"""Phase 2 pilot tests, including optional CUDA parity. No release files required."""
import argparse
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rift_model import Shape, LinkModel
from train_pilot import schedule, evaluate_shape, experiment_args, pilot_dir, predict
from validate_rules import verified_ids


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(42)
        self.model = LinkModel().eval()
        self.data = {
            "cell_centroid": np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]], np.float32),
            "cell_volume": np.array([2., 1., 3.], np.float32),
            "links": np.array([[0, 1], [1, 2]], np.int16),
            "link_area": np.array([.4, .3], np.float32),
            "hit_point": np.eye(50, 3, dtype=np.float32),
            "strength": np.arange(1, 7, dtype=np.float32)*.02,
            "link_broken": np.zeros((50, 6, 2), bool),
            "cell_fragment": np.zeros((50, 6, 3), np.int16),
        }
        self.data["link_broken"][1, 2, 1] = True
        self.data["cell_fragment"][1, 2, 2] = 1
        with patch("rift_model.np.load") as load:
            load.return_value.__enter__.return_value = self.data
            self.g = Shape(0)
        self.rows = torch.tensor([8, 98])

    def test_device_outputs_stay_separate(self):
        self.assertEqual(pilot_dir("cpu").name, "phase2_pilot")
        self.assertNotEqual(pilot_dir("cuda"), pilot_dir("cpu"))

    def test_weight_and_output_stay_paired(self):
        for weight in (1, 2):
            with patch("sys.argv", ["train_pilot", "--pos-weight", str(weight), "--smoke"]):
                args, out = experiment_args(argparse.ArgumentParser())
                self.assertEqual(args.pos_weight, weight)
                self.assertEqual(out.name, f"weight_{weight}_cpu_smoke")
            folder = pilot_dir("cpu").with_name(f"weight_{weight}_cpu")
            with patch("train_pilot.POS_WEIGHT", float(weight)), \
                    patch("train_pilot.pilot_dir", return_value=folder), patch("sys.argv", ["-c"]):
                args, out = experiment_args(argparse.ArgumentParser())
                self.assertEqual(args.pos_weight, weight)
                self.assertEqual(out, folder)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_matches_cpu_and_backpropagates(self):
        with patch("rift_model.np.load") as load:
            load.return_value.__enter__.return_value = self.data
            gpu = Shape(0, "cuda")
        model = LinkModel().to("cuda")
        model.load_state_dict(self.model.state_dict())
        expected = predict(self.model, self.g, False)
        actual = predict(model, gpu, False)
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        inputs = gpu.inputs(self.rows)
        self.assertTrue(all(x.is_cuda for x in inputs))
        model(*inputs).mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))

    def test_index_and_no_outcome_input(self):
        inputs = self.g.inputs(self.rows)
        self.assertEqual(self.g.target[self.rows].tolist(), [[False, True], [False, False]])
        torch.testing.assert_close(inputs[-1], torch.tensor([.06, .06]))
        torch.testing.assert_close(inputs[-2][0], torch.tensor([0., 1., 0.]))
        before = self.model(*inputs)
        self.g.target.logical_not_()
        self.g.truth.fill(1)
        torch.testing.assert_close(self.model(*self.g.inputs(self.rows)), before)

    def test_undirected_and_node_permutation(self):
        xyz, vol, links, area, adj, hits, power = self.g.inputs(self.rows)
        expected = self.model(xyz, vol, links, area, adj, hits, power)
        torch.testing.assert_close(adj.sum(1), torch.ones(3))
        torch.testing.assert_close(self.model(xyz, vol, links.flip(1), area, adj, hits, power),
                                   expected)
        order = torch.tensor([2, 0, 1])
        permuted = self.model(xyz[order], vol[order], order.argsort()[links], area,
                              adj[order][:, order], hits, power)
        torch.testing.assert_close(permuted, expected)

    def test_control_inputs_and_mlp(self):
        logits = self.model(*self.g.inputs(torch.tensor([0, 10]), blind=True))
        torch.testing.assert_close(logits[0], logits[1])
        mlp = LinkModel(depth=0)
        original = mlp(*self.g.inputs(self.rows))
        self.g.adj.zero_()
        torch.testing.assert_close(mlp(*self.g.inputs(self.rows)), original)

    def test_redundant_cut(self):
        # On a triangle a single predicted cut cannot detach a cell.
        self.g.links = torch.tensor([[0, 1], [1, 2], [0, 2]])
        self.g.target = torch.zeros(300, 3, dtype=torch.bool)
        self.g.truth.fill(0)
        stats = evaluate_shape(lambda *args: torch.tensor([[1., -1., -1.]]), self.g, True)
        self.assertEqual(stats["raw_predicted"], 300)
        self.assertEqual(stats["fp"], 0)
        self.assertEqual(stats["ari"], 300)

    def test_balanced_schedule_and_sealed_test(self):
        with self.assertRaises(ValueError):
            verified_ids("test")
        seen = set()
        for batches in schedule([4, 7, 9]):
            self.assertEqual(sorted(i for i, _ in batches), [4, 7, 9])
            for i, rows in batches:
                self.assertEqual((rows % 6).tolist(), list(range(6)))
                for row in rows.tolist():
                    self.assertTrue(0 <= row < 300)
                    self.assertNotIn((i, row), seen)
                    seen.add((i, row))


if __name__ == "__main__":
    unittest.main()
