"""Checks for the night experiments. Run: python -m unittest scripts/test_night.py (needs the dataset)."""
import unittest

import numpy as np
import torch

import fracture_metrics
from audit_v2 import DATA
from night_model import DEFAULTS, NightModel, random_turns, score
from night_train import Data, read_config

EVERYTHING = dict(DEFAULTS, rule=True, geo=True, elastic=True, pool=True, attention=True, body=1., pair=1.)


class NightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = Data("cpu", limit=3)
        cls.data.add_stiffness()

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

    def run_model(self, cfg, k, rows, change=None, turn=None):
        torch.manual_seed(0)
        model = NightModel(cfg).eval()
        k = torch.tensor([k])
        g = self.data.graph(k, cfg["attention"])
        hits, strength, _ = self.data.impacts(k, rows[None])
        if change:
            g = change(dict(g))
        with torch.no_grad():
            return model(g, hits, strength, turn)

    def test_link_direction_does_not_matter(self):
        rows = torch.arange(0, 300, 40)
        a = self.run_model(EVERYTHING, 0, rows)["link"]
        b = self.run_model(EVERYTHING, 0, rows, lambda g: dict(g, links=g["links"].flip(-1)))["link"]
        torch.testing.assert_close(a, b)

    def test_turning_the_object_does_not_matter_without_direction(self):
        rows = torch.arange(0, 300, 40)
        turn = random_turns(1, "cpu")
        torch.testing.assert_close(turn[0] @ turn[0].T, torch.eye(3))
        cfg = dict(EVERYTHING, direction="none")
        torch.testing.assert_close(self.run_model(cfg, 0, rows)["link"], self.run_model(cfg, 0, rows, turn=turn)["link"])

    def test_padding_does_not_matter(self):
        """A shape gives the same answer alone and next to a shape with more links."""
        cfg, rows = EVERYTHING, torch.arange(0, 300, 50)
        count = self.data.mask.sum(1)
        k = int(count.argmin())
        torch.manual_seed(0)
        model = NightModel(cfg).eval()
        both = torch.tensor([k, int(count.argmax())])
        with torch.no_grad():
            hits, strength, _ = self.data.impacts(both, rows.expand(2, -1))
            together = model(self.data.graph(both, True), hits, strength)["link"][0, :, :int(count[k])]
        torch.testing.assert_close(together, self.run_model(cfg, k, rows)["link"][0], atol=2e-5, rtol=1e-4)

    def test_relative_model_ignores_object_scale(self):
        """Growing the whole object, hit included, must not change the answer."""
        cfg, rows, k = dict(DEFAULTS, rule=True, geo=True, pool=True, direction="none", relative=True, body=1.), torch.arange(0, 300, 40), torch.tensor([0])
        torch.manual_seed(0)
        model = NightModel(cfg).eval()
        g = self.data.graph(k)
        hits, strength, _ = self.data.impacts(k, rows[None])
        big = dict(g, xyz=g["xyz"] * 2, volume=g["volume"] * 8, area=g["area"] * 4, area_mean=g["area_mean"] * 4)
        with torch.no_grad():
            torch.testing.assert_close(model(g, hits, strength)["link"], model(big, hits * 2, strength)["link"], atol=1e-4, rtol=1e-4)

    def test_queue_refuses_anything_but_settings(self):
        for bad in (dict(name="../x"), dict(name="a", code="print(1)"), dict(name="a", width="24"), dict(name="a", rule=1)):
            with self.assertRaises(ValueError):
                read_config(bad)
        self.assertEqual(read_config(dict(name="a", lr=1))[1]["lr"], 1.)


if __name__ == "__main__":
    unittest.main()
