"""Checks for the night experiments. Run: python -m unittest scripts/test_night.py (needs the dataset)."""
import unittest

import numpy as np
import torch

import fracture_metrics
from audit_v2 import DATA
from big_model import DEFAULTS, BigModel
from night_model import score
from night_train import Data, read_config
from ship_model import HitPart, ShapePart


class NightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = Data("cpu", limit=3)
        torch.manual_seed(0)
        cls.model = BigModel(DEFAULTS).eval()

    def test_scores_match_numpy(self):
        """The GPU scorer must agree with the project's own metrics, including on noisy cuts."""
        for k in range(len(self.data.ids)):
            with np.load(DATA / "samples_v2" / f"{self.data.ids[k]:05d}.npz") as d:
                links, volume = d["links"], d["cell_volume"].astype(float)
                truth, broken = d["cell_fragment"].reshape(300, -1), d["link_broken"].reshape(300, -1)
            for flip in (0, .02, .3):
                cut = broken ^ (np.random.default_rng(k).random(broken.shape) < flip)
                want = fracture_metrics.scores(truth, fracture_metrics.fragments(links, cut, volume), links, volume)
                got = score(torch.as_tensor(links.astype(np.int64)).expand(300, -1, 2),
                            torch.ones(300, len(links), dtype=torch.bool), torch.as_tensor(cut),
                            torch.as_tensor(volume).expand(300, -1), torch.as_tensor(truth.astype(np.int64)))
                for key in ("ari", "iou", "count_error", "tp", "fp", "fn"):
                    np.testing.assert_allclose(got[key].numpy(), want[key], atol=1e-9, err_msg=f"{key} flip {flip}")

    def run_model(self, k, rows, change=None):
        g = self.data.graph(torch.tensor([k]))
        hits, strength, _ = self.data.impacts(torch.tensor([k]), rows[None], g)
        with torch.no_grad():
            return self.model(change(dict(g)) if change else g, hits, strength)

    def test_link_direction_does_not_matter(self):
        rows = torch.arange(0, 300, 40)
        a, b = (self.run_model(0, rows, c)["link"] for c in (None, lambda g: dict(g, links=g["links"].flip(-1))))
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)

    def test_padding_does_not_matter(self):
        """A shape gives the same answer alone and next to a shape with more links."""
        count, rows = self.data.mask.sum(1), torch.arange(0, 300, 50)
        k = int(count.argmin())
        both = torch.tensor([k, int(count.argmax())])
        g = self.data.graph(both)
        with torch.no_grad():
            hits, strength, _ = self.data.impacts(both, rows.expand(2, -1), g)
            together = self.model(g, hits, strength)["link"][0, :, :int(count[k])]
        torch.testing.assert_close(together, self.run_model(k, rows)["link"][0], atol=1e-4, rtol=1e-4)

    def test_shipped_halves_equal_the_model(self):
        """ship_model.py splits the network in two. Together they must give the same answer."""
        g = self.data.graph(torch.tensor([0]))
        hits, strength, _ = self.data.impacts(torch.tensor([0]), torch.tensor([[7]]), g)
        with torch.no_grad():
            cell, link, pair = self.model.inputs(g, hits, strength)
            got = HitPart(self.model)(cell[0, 0], link[0, 0], ShapePart(self.model)(pair[0]), g["adj"][0], *g["links"][0].T)[0]
            torch.testing.assert_close(got, self.model(g, hits, strength)["link"][0, 0], atol=1e-4, rtol=1e-4)

    def test_queue_refuses_anything_but_settings(self):
        for bad in (dict(name="../x"), dict(name="a", code="print(1)"), dict(name="a", width="24"), dict(name="a", rule=1)):
            with self.assertRaises(ValueError):
                read_config(bad)
        self.assertEqual(read_config(dict(name="a", lr=1))[1]["lr"], 1.)


if __name__ == "__main__":
    unittest.main()
