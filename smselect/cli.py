"""Command-line interface.

    python -m smselect.cli train
    python -m smselect.cli rank examples/candidate_mixes.csv --required-strength 30
"""
import argparse
import json
from pathlib import Path

from . import __version__
from .data import DEFAULT_DATA, load_candidates, load_training_data, out_of_range
from .model import StrengthModel, cross_validate, reliability
from .scoring import embodied_carbon, load_factors, material_cost, rank

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "results" / "strength_model.joblib"
METRICS_PATH = ROOT / "results" / "model_metrics.json"
FACTORS_PATH = ROOT / "config" / "factors.yaml"


def cmd_train(args):
    df = load_training_data(args.data)
    metrics = cross_validate(df, folds=args.folds)
    model = StrengthModel().fit(df)
    model.save(MODEL_PATH)
    metrics["band_widening_mpa"] = round(model.band_widening_mpa, 3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Trained on {len(df)} mixes from {Path(args.data).name}")
    print(f"{args.folds}-fold check: R2 = {metrics['r2']:.3f}, MAE = {metrics['mae_mpa']:.2f} MPa, RMSE = {metrics['rmse_mpa']:.2f} MPa")
    print(f"Real results inside the 10-90% band: {metrics['band_coverage']:.1%} (target 80%)")
    print(f"Model saved to {MODEL_PATH.relative_to(ROOT)}")


def cmd_rank(args):
    if not MODEL_PATH.exists():
        raise SystemExit("No trained model found. Run:  python -m smselect.cli train")
    model = StrengthModel.load(MODEL_PATH)
    training = load_training_data(args.data)
    mixes = load_candidates(args.candidates)
    factors = load_factors(args.factors)

    pred = model.predict(mixes)
    results = mixes[["mix_id"]].copy()
    results["strength_expected_mpa"] = pred["q50"].round(1)
    results["strength_low_mpa"] = pred["q10"].round(1)
    results["strength_high_mpa"] = pred["q90"].round(1)
    results["reliability"] = reliability(pred, args.required_strength).round(3)
    results["carbon_kgco2e_m3"] = embodied_carbon(mixes, factors).round(1)
    results["cost_usd_m3"] = material_cost(mixes, factors).round(2)
    results["outside_training_range"] = out_of_range(mixes, training)

    weights = {"reliability": args.w_reliability, "carbon_kgco2e_m3": args.w_carbon, "cost_usd_m3": args.w_cost}
    ranked = rank(results, weights, min_reliability=args.min_reliability)

    print(f"Required strength: {args.required_strength} MPa   Minimum reliability: {args.min_reliability:.0%}")
    print(f"Weights: reliability {args.w_reliability}, carbon {args.w_carbon}, cost {args.w_cost}\n")
    print(ranked.to_string(index=False))
    if args.out:
        ranked.to_csv(args.out, index=False)
        print(f"\nSaved to {args.out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="smselect", description="Rank concrete mixes on strength reliability, embodied carbon and cost.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train the strength model and report its accuracy")
    t.add_argument("--data", default=str(DEFAULT_DATA), help="training data CSV")
    t.add_argument("--folds", type=int, default=5)
    t.set_defaults(func=cmd_train)

    r = sub.add_parser("rank", help="rank candidate mixes")
    r.add_argument("candidates", help="CSV of candidate mixes (kg per m3)")
    r.add_argument("--required-strength", type=float, required=True, help="required compressive strength, MPa")
    r.add_argument("--min-reliability", type=float, default=0.90, help="minimum probability of meeting the required strength")
    r.add_argument("--w-reliability", type=float, default=1.0)
    r.add_argument("--w-carbon", type=float, default=1.0)
    r.add_argument("--w-cost", type=float, default=1.0)
    r.add_argument("--factors", default=str(FACTORS_PATH), help="YAML file of carbon factors and unit costs")
    r.add_argument("--data", default=str(DEFAULT_DATA), help="training data CSV, used for the range check")
    r.add_argument("--out", help="save the ranking to this CSV file")
    r.set_defaults(func=cmd_rank)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
