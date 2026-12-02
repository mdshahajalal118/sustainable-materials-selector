"""Tests for data loading and the strength model. Run with:  python -m unittest discover tests"""
import unittest

import numpy as np
import pandas as pd

from smselect.data import FEATURES, TARGET, load_training_data, out_of_range
from smselect.model import StrengthModel, mix_groups, reliability


class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_training_data()

    def test_dataset_has_expected_shape(self):
        self.assertEqual(len(self.df), 1030)
        self.assertEqual(list(self.df.columns), FEATURES + [TARGET])
        self.assertFalse(self.df.isna().any().any())

    def test_same_mix_at_different_ages_shares_a_group(self):
        groups = mix_groups(self.df)
        self.assertLess(len(np.unique(groups)), len(self.df))
        first = self.df.iloc[[0]]
        same = (self.df[FEATURES[:-1]] == first[FEATURES[:-1]].iloc[0]).all(axis=1)
        self.assertEqual(len(np.unique(groups[same.to_numpy()])), 1)

    def test_out_of_range_is_flagged(self):
        inside = self.df[FEATURES].median().to_frame().T
        outside = inside.copy()
        outside["fly_ash"] = self.df["fly_ash"].max() + 50
        self.assertEqual(out_of_range(inside, self.df), [""])
        self.assertEqual(out_of_range(outside, self.df), ["fly_ash"])


class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_training_data()
        cls.model = StrengthModel(calibration_folds=3).fit(cls.df)

    def test_band_is_ordered_and_widened(self):
        p = self.model.predict(self.df.head(50))
        self.assertTrue((p["q10"] <= p["q50"]).all())
        self.assertTrue((p["q50"] <= p["q90"]).all())
        self.assertGreater(self.model.band_widening_mpa, 0)

    def test_strength_rises_with_age(self):
        mix = self.df[FEATURES].median().to_frame().T
        young, old = mix.copy(), mix.copy()
        young["age_days"], old["age_days"] = 3, 28
        self.assertLess(self.model.predict(young)["q50"].iloc[0], self.model.predict(old)["q50"].iloc[0])

    def test_reliability_falls_as_requirement_rises(self):
        p = self.model.predict(self.df[FEATURES].median().to_frame().T)
        low, high = reliability(p, 10.0).iloc[0], reliability(p, 60.0).iloc[0]
        self.assertGreater(low, high)
        self.assertTrue(0.0 <= high <= low <= 1.0)

    def test_reliability_is_half_at_the_median(self):
        p = pd.DataFrame({"q10": [20.0], "q50": [30.0], "q90": [40.0]})
        self.assertAlmostEqual(reliability(p, 30.0).iloc[0], 0.5)


if __name__ == "__main__":
    unittest.main()
