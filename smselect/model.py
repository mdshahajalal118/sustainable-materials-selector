"""Strength prediction with an uncertainty band.

Three gradient-boosting models are trained on the same data, one for each of the
10th, 50th and 90th percentiles of compressive strength. The middle model gives
the expected strength; the outer two give a band that should contain about 80%
of real results.
"""
import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

from .data import COMPONENTS, FEATURES, TARGET

QUANTILES = (0.10, 0.50, 0.90)
# Distance between the 10th and 90th percentiles of a normal distribution, in standard deviations.
_Z_SPAN = norm.ppf(0.90) - norm.ppf(0.10)


def mix_groups(df):
    """One group number per distinct mix composition.

    The data set contains the same mix tested at several ages. Those rows must stay
    together when the data are split, otherwise a model is tested on a mix it has
    already seen at another age and looks more accurate than it is.
    """
    return df.groupby(COMPONENTS, sort=False).ngroup().to_numpy()


class StrengthModel:
    """Quantile models for compressive strength, with a calibrated band."""

    def __init__(self, random_state=0, calibration_folds=5):
        self.random_state = random_state
        self.calibration_folds = calibration_folds
        self.models = {}
        self.band_widening_mpa = 0.0

    def _fit_quantiles(self, df):
        X, y = df[FEATURES], df[TARGET]
        models = {}
        for q in QUANTILES:
            m = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=400, learning_rate=0.06,
                max_leaf_nodes=15, min_samples_leaf=10, random_state=self.random_state,
            )
            models[q] = m.fit(X, y)
        return models

    @staticmethod
    def _raw_predict(models, X):
        raw = np.column_stack([models[q].predict(X[FEATURES]) for q in QUANTILES])
        raw.sort(axis=1)  # quantile models are fitted separately and can cross
        return raw

    def fit(self, df):
        """Fit the three quantile models, then calibrate the width of the band.

        Quantile models fitted on a small data set give bands that are too narrow
        on mixes they have not seen. To correct this, each mix is predicted by
        models that were trained without that mix at any age (grouped K-fold), and
        the band is widened by the amount needed for 80% of those held-out results
        to fall inside it (conformalized quantile regression, Romano et al., 2019).
        """
        if self.calibration_folds and self.calibration_folds > 1:
            kf = GroupKFold(n_splits=self.calibration_folds)
            scores = np.empty(len(df))
            for train_idx, cal_idx in kf.split(df, groups=mix_groups(df)):
                raw = self._raw_predict(self._fit_quantiles(df.iloc[train_idx]), df.iloc[cal_idx])
                y = df.iloc[cal_idx][TARGET].to_numpy()
                scores[cal_idx] = np.maximum(raw[:, 0] - y, y - raw[:, 2])
            level = min(1.0, (QUANTILES[2] - QUANTILES[0]) * (1 + 1 / len(df)))
            self.band_widening_mpa = float(np.quantile(scores, level))
        self.models = self._fit_quantiles(df)
        return self

    def predict(self, X):
        """Return a DataFrame with columns q10, q50, q90 (MPa) after band calibration."""
        raw = self._raw_predict(self.models, X)
        raw[:, 0] -= self.band_widening_mpa
        raw[:, 2] += self.band_widening_mpa
        raw[:, 1] = np.clip(raw[:, 1], raw[:, 0], raw[:, 2])
        return pd.DataFrame(raw, columns=["q10", "q50", "q90"], index=X.index)

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


def reliability(pred, required_mpa):
    """Estimated probability that strength meets the required value.

    The 10-90% band is converted to a standard deviation assuming a normal
    distribution around the median prediction. This is an approximation of the
    model's own uncertainty, not a code-defined structural reliability index.
    """
    sigma = np.maximum((pred["q90"] - pred["q10"]) / _Z_SPAN, 1e-6)
    return pd.Series(norm.cdf((pred["q50"] - required_mpa) / sigma), index=pred.index)


def cross_validate(df, folds=5, random_state=0):
    """Grouped K-fold check: every mix is predicted by a model that never saw that
    mix composition at any age. Reports accuracy and how often real results fall
    inside the band."""
    kf = GroupKFold(n_splits=folds)
    y_true, q10, q50, q90 = [], [], [], []
    for train_idx, test_idx in kf.split(df, groups=mix_groups(df)):
        model = StrengthModel(random_state).fit(df.iloc[train_idx])
        p = model.predict(df.iloc[test_idx])
        y_true.append(df.iloc[test_idx][TARGET].to_numpy())
        q10.append(p["q10"].to_numpy()); q50.append(p["q50"].to_numpy()); q90.append(p["q90"].to_numpy())
    y_true, q10, q50, q90 = map(np.concatenate, (y_true, q10, q50, q90))
    return {
        "folds": folds,
        "rows": int(len(y_true)),
        "distinct_mixes": int(len(np.unique(mix_groups(df)))),
        "r2": float(r2_score(y_true, q50)),
        "mae_mpa": float(mean_absolute_error(y_true, q50)),
        "rmse_mpa": float(np.sqrt(np.mean((y_true - q50) ** 2))),
        "band_coverage": float(np.mean((y_true >= q10) & (y_true <= q90))),
        "band_target": 0.80,
        "mean_band_width_mpa": float(np.mean(q90 - q10)),
    }
