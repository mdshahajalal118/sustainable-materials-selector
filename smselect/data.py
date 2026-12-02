"""Loading and checking mix-design data.

All quantities are per cubic metre of concrete. Component amounts are in kg/m3,
age is in days and compressive strength is in MPa.
"""
from pathlib import Path

import pandas as pd

# Canonical column names used everywhere in the package.
COMPONENTS = [
    "cement",
    "slag",
    "fly_ash",
    "water",
    "superplasticizer",
    "coarse_aggregate",
    "fine_aggregate",
]
FEATURES = COMPONENTS + ["age_days"]
TARGET = "strength_mpa"

# Column names as published in the UCI "Concrete Compressive Strength" file.
_UCI_COLUMNS = {
    "Cement": "cement",
    "Blast Furnace Slag": "slag",
    "Fly Ash": "fly_ash",
    "Water": "water",
    "Superplasticizer": "superplasticizer",
    "Coarse Aggregate": "coarse_aggregate",
    "Fine Aggregate": "fine_aggregate",
    "Age": "age_days",
    "Concrete compressive strength": TARGET,
}

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data" / "raw" / "concrete_data.csv"


def load_training_data(path=DEFAULT_DATA):
    """Read the UCI concrete file and return a DataFrame with canonical column names."""
    df = pd.read_csv(path).rename(columns=_UCI_COLUMNS)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Training data is missing columns: {missing}")
    df = df[FEATURES + [TARGET]].astype(float)
    if df.isna().any().any():
        raise ValueError("Training data contains empty cells.")
    return df


def load_candidates(path):
    """Read candidate mixes. Needs a 'mix_id' column and one column per component.

    'age_days' is optional and defaults to 28, the usual age for specified strength.
    """
    df = pd.read_csv(path)
    if "mix_id" not in df.columns:
        raise ValueError("Candidate file needs a 'mix_id' column.")
    missing = [c for c in COMPONENTS if c not in df.columns]
    if missing:
        raise ValueError(f"Candidate file is missing columns: {missing}")
    if "age_days" not in df.columns:
        df["age_days"] = 28.0
    df[FEATURES] = df[FEATURES].astype(float)
    if (df[COMPONENTS] < 0).any().any():
        raise ValueError("Component amounts cannot be negative.")
    return df


def out_of_range(candidates, training):
    """For each candidate, list the inputs that fall outside the range of the training data.

    The model has no basis for a prediction outside the mixes it has seen, so these
    rows must be treated as unreliable.
    """
    lo, hi = training[FEATURES].min(), training[FEATURES].max()
    flags = []
    for _, row in candidates.iterrows():
        bad = [c for c in FEATURES if row[c] < lo[c] or row[c] > hi[c]]
        flags.append(", ".join(bad))
    return flags
