import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_runs(run_dirs, output):
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    step_fig, step_axis = plt.subplots(figsize=(8, 4))
    for run_dir in run_dirs:
        metrics = pd.read_csv(run_dir / "metrics.csv")
        steps = pd.read_csv(run_dir / "steps.csv")
        pr = pd.read_csv(run_dir / "validation_pr.csv")
        label = run_dir.name.split("-20")[0]
        axes[0, 0].plot(metrics.epoch, metrics.train_loss, label=f"{label} train")
        axes[0, 0].plot(
            metrics.epoch, metrics.val_loss, "--", label=f"{label} validation"
        )
        step_axis.plot(steps.index + 1, steps.loss, label=label)
        axes[0, 1].plot(steps.index + 1, steps.gradient_norm, label=label)
        axes[1, 0].plot(metrics.epoch, metrics.learning_rate, label=label)
        axes[1, 1].plot(pr.recall, pr.precision, label=label)
    for axis, xlabel, ylabel in zip(
        axes.flat,
        ["Epoch", "Update", "Epoch", "Recall"],
        ["Loss", "Global gradient norm", "Learning rate", "Precision"],
    ):
        axis.set(xlabel=xlabel, ylabel=ylabel)
        axis.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=140)
    plt.close(fig)
    step_axis.set(xlabel="Update", ylabel="Training batch loss")
    step_axis.legend()
    step_fig.tight_layout()
    step_fig.savefig(output / "batch_loss.png", dpi=140)
    plt.close(step_fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare PCam learning curves across runs"
    )
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plot_runs(args.run_dirs, args.output or args.run_dirs[0])
