"""Embodied carbon, cost and multi-criteria ranking of candidate mixes."""
import numpy as np
import pandas as pd
import yaml

from .data import COMPONENTS


def load_factors(path):
    """Read carbon factors (kg CO2e per kg) and unit costs (USD per kg) from a YAML file."""
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for section in ("embodied_carbon_kgco2e_per_kg", "unit_cost_usd_per_kg"):
        missing = [c for c in COMPONENTS if c not in cfg.get(section, {})]
        if missing:
            raise ValueError(f"{section} is missing: {missing}")
    return cfg


def embodied_carbon(mixes, factors):
    """kg CO2e per m3 of concrete: sum of each component's mass times its carbon factor."""
    f = factors["embodied_carbon_kgco2e_per_kg"]
    return sum(mixes[c] * float(f[c]) for c in COMPONENTS)


def material_cost(mixes, factors):
    """USD per m3 of concrete: sum of each component's mass times its unit price."""
    f = factors["unit_cost_usd_per_kg"]
    return sum(mixes[c] * float(f[c]) for c in COMPONENTS)


def topsis(table, weights, benefit):
    """TOPSIS closeness score between 0 (worst) and 1 (best) for each row.

    table   : DataFrame of criteria, one row per option.
    weights : dict of column -> weight; weights are rescaled to sum to 1.
    benefit : dict of column -> True if larger is better, False if smaller is better.
    """
    cols = list(weights)
    w = np.array([weights[c] for c in cols], dtype=float)
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError("Weights must be non-negative and not all zero.")
    w = w / w.sum()
    X = table[cols].to_numpy(dtype=float)
    norms = np.sqrt((X ** 2).sum(axis=0))
    norms[norms == 0] = 1.0
    V = X / norms * w
    is_benefit = np.array([benefit[c] for c in cols])
    best = np.where(is_benefit, V.max(axis=0), V.min(axis=0))
    worst = np.where(is_benefit, V.min(axis=0), V.max(axis=0))
    d_best = np.sqrt(((V - best) ** 2).sum(axis=1))
    d_worst = np.sqrt(((V - worst) ** 2).sum(axis=1))
    denom = d_best + d_worst
    score = np.divide(d_worst, denom, out=np.full(len(X), 0.5), where=denom > 0)
    return pd.Series(score, index=table.index)


def rank(results, weights, min_reliability=0.90):
    """Rank mixes. A mix is eligible only if its reliability meets the minimum and
    all of its inputs lie inside the range of the training data.

    Adds 'eligible', 'score' and 'rank' columns. Ineligible mixes get no score.
    """
    out = results.copy()
    out["eligible"] = (out["reliability"] >= min_reliability) & (out["outside_training_range"] == "")
    out["score"] = np.nan
    ok = out[out["eligible"]]
    if len(ok) >= 2:
        out.loc[ok.index, "score"] = topsis(
            ok, weights, {"reliability": True, "carbon_kgco2e_m3": False, "cost_usd_m3": False}
        )
    elif len(ok) == 1:
        out.loc[ok.index, "score"] = 1.0
    out["rank"] = out["score"].rank(ascending=False, method="min")
    return out.sort_values(["eligible", "score"], ascending=[False, False]).reset_index(drop=True)
