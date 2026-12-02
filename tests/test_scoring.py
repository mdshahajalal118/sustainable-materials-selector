"""Tests for carbon, cost and ranking. Run with:  python -m unittest discover tests"""
import unittest

import pandas as pd

from smselect.data import COMPONENTS
from smselect.scoring import embodied_carbon, material_cost, rank, topsis

FACTORS = {
    "embodied_carbon_kgco2e_per_kg": {c: 0.0 for c in COMPONENTS} | {"cement": 1.0, "slag": 0.1},
    "unit_cost_usd_per_kg": {c: 0.0 for c in COMPONENTS} | {"cement": 0.2, "water": 0.01},
}


def mixes(**rows):
    base = {c: 0.0 for c in COMPONENTS}
    return pd.DataFrame([base | r for r in rows.values()], index=list(rows))


class CarbonAndCost(unittest.TestCase):
    def test_carbon_is_mass_times_factor(self):
        m = mixes(a={"cement": 300, "slag": 100}, b={"cement": 200})
        c = embodied_carbon(m, FACTORS)
        self.assertAlmostEqual(c["a"], 300 * 1.0 + 100 * 0.1)
        self.assertAlmostEqual(c["b"], 200.0)

    def test_cost_is_mass_times_price(self):
        m = mixes(a={"cement": 300, "water": 180})
        self.assertAlmostEqual(material_cost(m, FACTORS)["a"], 300 * 0.2 + 180 * 0.01)

    def test_replacing_cement_with_slag_lowers_carbon(self):
        m = mixes(plain={"cement": 400}, blended={"cement": 200, "slag": 200})
        c = embodied_carbon(m, FACTORS)
        self.assertLess(c["blended"], c["plain"])


class Topsis(unittest.TestCase):
    def test_option_best_on_every_criterion_scores_one(self):
        t = pd.DataFrame({"good": [10.0, 5.0], "bad": [1.0, 4.0]}, index=["best", "worst"])
        s = topsis(t, {"good": 1, "bad": 1}, {"good": True, "bad": False})
        self.assertAlmostEqual(s["best"], 1.0)
        self.assertAlmostEqual(s["worst"], 0.0)

    def test_weights_change_the_winner(self):
        t = pd.DataFrame({"reliability": [0.99, 0.91], "carbon": [350.0, 200.0]}, index=["strong", "green"])
        direction = {"reliability": True, "carbon": False}
        self.assertGreater(topsis(t, {"reliability": 0, "carbon": 1}, direction)["green"],
                           topsis(t, {"reliability": 0, "carbon": 1}, direction)["strong"])
        self.assertGreater(topsis(t, {"reliability": 1, "carbon": 0}, direction)["strong"],
                           topsis(t, {"reliability": 1, "carbon": 0}, direction)["green"])

    def test_negative_weight_is_rejected(self):
        t = pd.DataFrame({"x": [1.0, 2.0]})
        with self.assertRaises(ValueError):
            topsis(t, {"x": -1}, {"x": True})


class Ranking(unittest.TestCase):
    def setUp(self):
        self.results = pd.DataFrame({
            "mix_id": ["ok_green", "ok_plain", "too_weak", "extrapolated"],
            "reliability": [0.95, 0.99, 0.40, 0.99],
            "carbon_kgco2e_m3": [200.0, 350.0, 150.0, 100.0],
            "cost_usd_m3": [100.0, 98.0, 90.0, 80.0],
            "outside_training_range": ["", "", "", "fly_ash"],
        })
        self.weights = {"reliability": 1, "carbon_kgco2e_m3": 1, "cost_usd_m3": 1}

    def test_unreliable_and_extrapolated_mixes_are_not_ranked(self):
        out = rank(self.results, self.weights, min_reliability=0.90).set_index("mix_id")
        self.assertFalse(out.loc["too_weak", "eligible"])
        self.assertFalse(out.loc["extrapolated", "eligible"])
        self.assertTrue(pd.isna(out.loc["too_weak", "score"]))
        self.assertTrue(pd.isna(out.loc["extrapolated", "rank"]))

    def test_eligible_mixes_are_ranked_from_one(self):
        out = rank(self.results, self.weights, min_reliability=0.90)
        self.assertEqual(sorted(out["rank"].dropna()), [1.0, 2.0])
        self.assertEqual(out.iloc[0]["mix_id"], "ok_green")


if __name__ == "__main__":
    unittest.main()
