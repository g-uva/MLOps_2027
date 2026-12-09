"""Q1: compare epoch and per-step results for two identical configurations."""

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml


def compare(first, second):
    configs = [yaml.safe_load((p / "config.yaml").read_text()) for p in [first, second]]
    # Run name and output directory are identifiers, not model parameters.
    for config in configs:
        config.pop("experiment_name", None)
        config["training"].pop("save_dir", None)
    report = {"same_effective_configuration": configs[0] == configs[1]}
    for name in ["metrics.csv", "steps.csv"]:
        a, b = [pd.read_csv(p / name) for p in [first, second]]
        same_shape = a.shape == b.shape and list(a.columns) == list(b.columns)
        report[name] = {
            "identical": same_shape and a.equals(b),
            "maximum_absolute_difference": float((a - b).abs().max().max())
            if same_shape
            else None,
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(compare(args.first, args.second), indent=2)
    print(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n")
