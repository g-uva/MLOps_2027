"""Run the assignment experiments inside a Slurm compute allocation.
Training and selection use train/validation only. Test is opened after champion selection.
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml


def call(*args):
    print("RUN:", " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True)


def train(config, name, **overrides):
    cfg = yaml.safe_load(Path(config).read_text())
    cfg["experiment_name"] = name
    if os.environ.get("PCAM_STAGED_PATH"):
        cfg["data"]["source_data_path"] = cfg["data"].get(
            "source_data_path", cfg["data"]["data_path"]
        )
        cfg["data"]["data_path"] = os.environ["PCAM_STAGED_PATH"]
    cfg["seed"] = overrides.pop("seed", cfg["seed"])
    for key, value in overrides.items():
        section, option = key.split("__")
        cfg[section][option] = value
    run_root = Path(cfg["training"]["save_dir"])
    cfg_dir = Path("assignments/assignment_2/evidence/effective_configs")
    cfg_dir.mkdir(parents=True, exist_ok=True)
    path = cfg_dir / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    existing = sorted(run_root.glob(f"{name}-*/metrics.csv"))
    if existing:
        run = existing[-1].parent
        if (
            len(pd.read_csv(run / "metrics.csv")) == cfg["training"]["epochs"]
            and (run / "best_model.pt").exists()
        ):
            saved = yaml.safe_load((run / "config.yaml").read_text())
            compare = yaml.safe_load(yaml.safe_dump(cfg))
            for candidate in [saved, compare]:
                candidate["data"]["data_path"] = str(
                    Path(candidate["data"]["data_path"]).resolve()
                )
                candidate["training"]["device"] = "cuda"
            if saved == compare:
                return run
    call("experiments/train.py", "--config", path, "--device", "cuda")
    return sorted(run_root.glob(f"{name}-*/metrics.csv"))[-1].parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="assignments/assignment_2/config.yaml")
    parser.add_argument(
        "--suite-id",
        default=os.environ.get("SLURM_JOB_ID")
        or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S"),
    )
    args = parser.parse_args()
    evidence = Path("assignments/assignment_2/evidence")
    evidence.mkdir(parents=True, exist_ok=True)
    call(
        "scripts/pcam_audit.py",
        "--samples",
        1024,
        "--output",
        "assignments/assignment_1/evidence/eda",
    )
    seeds = [
        train(args.config, f"seed-{seed}-{args.suite_id}", seed=seed)
        for seed in [42, 43, 44]
    ]
    repeated = train(args.config, f"repeat-42-{args.suite_id}", seed=42)
    call(
        "assignments/assignment_2/q01_compare_reproducibility.py",
        seeds[0],
        repeated,
        "--output",
        evidence / "reproducibility.json",
    )
    call(
        "scripts/plotting/plot_results_csv.py",
        *seeds,
        "--output",
        evidence / "three_seeds",
    )
    call(
        "scripts/plotting/plot_results_csv.py",
        seeds[0],
        "--output",
        "assignments/assignment_1/evidence/training",
    )
    grid = []
    for index, (batch, rate, width) in enumerate(
        itertools.product([32, 128], [0.001, 0.01], [32, 64])
    ):
        grid.append(
            train(
                args.config,
                f"grid-{index}-{args.suite_id}",
                data__batch_size=batch,
                training__learning_rate=rate,
                model__hidden_units=[width, 32],
            )
        )
    call("scripts/plotting/summarize_sweep.py", *grid, "--output", evidence / "search")
    table = pd.read_csv(evidence / "search/sweep.csv")
    root = Path(yaml.safe_load(Path(args.config).read_text())["training"]["save_dir"])
    champion = root / table.iloc[0]["run"]
    # Never choose the model or threshold using test labels.
    call(
        "experiments/inference.py",
        "--checkpoint",
        champion / "best_model.pt",
        "--device",
        "cuda",
        "--split",
        "test",
        "--output",
        evidence / "champion_test.json",
    )
    call(
        "experiments/inference.py",
        "--checkpoint",
        champion / "best_model.pt",
        "--device",
        "cuda",
        "--split",
        "valid",
        "--output",
        evidence / "champion_valid.json",
    )
    call(
        "experiments/inference.py",
        "--checkpoint",
        champion / "best_model.pt",
        "--device",
        "cuda",
        "--index",
        0,
    )
    manifest = {
        "seeds": [str(p) for p in seeds],
        "repeat": str(repeated),
        "grid": [str(p) for p in grid],
        "champion": str(champion),
    }
    (evidence / "runs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    call("assignments/build_results.py")


if __name__ == "__main__":
    main()
