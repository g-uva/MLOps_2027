import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
)

from ml_core.data.loader import make_dataloader
from ml_core.models import MLP
from ml_core.solver.trainer import evaluate


def plot_errors(dataset, labels, predictions, output):
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    mistakes = [
        ("False positive", np.flatnonzero((labels == 0) & predictions)),
        ("False negative", np.flatnonzero((labels == 1) & ~predictions)),
    ]
    for row, (label, indices) in zip(axes, mistakes):
        for axis in row:
            axis.set_axis_off()
        if len(indices) == 0:
            row[0].set_title(f"{label}: none")
        for axis, index in zip(row, indices[:5]):
            image, _ = dataset[int(index)]
            axis.imshow(image.permute(1, 2, 0).numpy())
            axis.set_title(f"{label}\nTile {index}", fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    config["training"]["device"] = args.device
    if args.data_path:
        config["data"]["data_path"] = args.data_path
    elif not Path(config["data"]["data_path"]).exists() and config["data"].get(
        "source_data_path"
    ):
        # Staged job memory is temporary; the original location is kept for replay.
        config["data"]["data_path"] = config["data"]["source_data_path"]
    model = MLP(config["data"]["input_shape"], **config["model"]).to(args.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    loader = make_dataloader(config, args.split)
    threshold = checkpoint["metrics"]["threshold"]
    if args.index is not None:
        image, target = loader.dataset[args.index]
        model.eval()
        with torch.inference_mode():
            probability = (
                model(image.unsqueeze(0).to(args.device)).softmax(dim=1)[0, 1].item()
            )
        print(
            json.dumps(
                {
                    "tile": args.index,
                    "label": target.item(),
                    "positive_probability": probability,
                    "prediction": int(probability >= threshold),
                }
            )
        )
        return
    loss, labels, scores, brightness = evaluate(
        model, loader, torch.nn.CrossEntropyLoss(), args.device
    )
    beta = config["training"]["fbeta_beta"]
    predictions = scores >= threshold
    precision, recall, _ = precision_recall_curve(labels, scores)
    baseline = np.full_like(labels, checkpoint["majority_class"])
    report = {
        "split": args.split,
        "samples": len(labels),
        "loss": loss,
        "average_precision": float(average_precision_score(labels, scores)),
        "pr_auc": float(auc(recall, precision)),
        "accuracy": float((predictions == labels).mean()),
        "majority_baseline_accuracy": float((baseline == labels).mean()),
        "majority_baseline_average_precision": float(labels.mean()),
        "validation_threshold": threshold,
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            labels, predictions, labels=[0, 1], output_dict=True, zero_division=0
        ),
        "fbeta": float(fbeta_score(labels, predictions, beta=beta, zero_division=0)),
        "default_threshold_classification_report": classification_report(
            labels, scores >= 0.5, labels=[0, 1], output_dict=True, zero_division=0
        ),
        "default_threshold_fbeta": float(
            fbeta_score(labels, scores >= 0.5, beta=beta, zero_division=0)
        ),
        "all_positive_baseline_fbeta": float(
            fbeta_score(labels, np.ones_like(labels), beta=beta, zero_division=0)
        ),
        "majority_baseline_fbeta": float(
            fbeta_score(labels, baseline, beta=beta, zero_division=0)
        ),
    }
    slices = {
        "dark": brightness < 0.25,
        "bright": brightness > 0.75,
        "middle": (brightness >= 0.25) & (brightness <= 0.75),
    }
    report["brightness_slices"] = {
        name: {
            "samples": int(mask.sum()),
            "positives": int(labels[mask].sum()),
            "fbeta": float(
                fbeta_score(labels[mask], predictions[mask], beta=beta, zero_division=0)
            )
            if mask.any()
            else None,
        }
        for name, mask in slices.items()
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    output = (
        Path(args.output)
        if args.output
        else Path(args.checkpoint).parent / f"{args.split}_report.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    plot_errors(
        loader.dataset,
        labels,
        predictions,
        output.with_name(f"{output.stem}_errors.png"),
    )
    output.write_text(rendered + "\n")
    precision, recall, _ = precision_recall_curve(labels, scores)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].plot(recall, precision)
    axes[0].set(xlabel="Recall", ylabel="Precision", title=f"{args.split} PR curve")
    matrix = np.asarray(report["confusion_matrix"])
    axes[1].imshow(matrix, cmap="Blues")
    for (row, col), value in np.ndenumerate(matrix):
        axes[1].text(col, row, str(value), ha="center", va="center")
    axes[1].set(
        xlabel="Predicted label", ylabel="True label", xticks=[0, 1], yticks=[0, 1]
    )
    fig.tight_layout()
    fig.savefig(output.with_name(f"{output.stem}_metrics.png"), dpi=140)
    plt.close(fig)
    np.savetxt(
        output.with_name(f"{output.stem}_pr.csv"),
        np.column_stack((recall, precision)),
        delimiter=",",
        header="recall,precision",
        comments="",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a saved PCam checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--data-path")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output")
    parser.add_argument(
        "--index", type=int, help="Predict one tile instead of evaluating the split"
    )
    main(parser.parse_args())
