import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml


def main(args):
    rows = []
    for run in args.runs:
        config = yaml.safe_load((run / "config.yaml").read_text())
        metrics = pd.read_csv(run / "metrics.csv")
        best = metrics.loc[metrics.val_average_precision.idxmax()]
        rows.append(
            {
                "run": run.name,
                "seed": config["seed"],
                "batch_size": config["data"]["batch_size"],
                "learning_rate": config["training"]["learning_rate"],
                "first_hidden_width": config["model"]["hidden_units"][0],
                "val_average_precision": best.val_average_precision,
                "val_fbeta": best.val_fbeta,
                "val_loss": best.val_loss,
            }
        )
    table = pd.DataFrame(rows).sort_values("val_average_precision", ascending=False)
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "sweep.csv", index=False)
    columns = [
        "batch_size",
        "learning_rate",
        "first_hidden_width",
        "val_average_precision",
        "val_fbeta",
        "val_loss",
    ]
    correlation = table[columns].corr()
    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(correlation, vmin=-1, vmax=1, cmap="coolwarm")
    axis.set_xticks(range(len(columns)), columns, rotation=40, ha="right")
    axis.set_yticks(range(len(columns)), columns)
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(args.output / "sweep_correlation.png", dpi=140)
    print(table.to_string(index=False))
    print(
        "Mean validation metrics:",
        table[["val_average_precision", "val_fbeta"]].mean().to_dict(),
    )
    print("Best run:", table.iloc[0]["run"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Rank PCam runs on validation average precision"
    )
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    main(parser.parse_args())
