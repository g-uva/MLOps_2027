"""Generate the data-dependent figures for PyTorch I and II from the ScienceQA training split."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib
import numpy as np
from generate_lecture_snippet import generate_class_balance, generate_montage
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[1] / "data" / "scienceqa"
SUBJECTS = {0: "Natural science", 1: "Social science"}
BLACK_THRESHOLD = 5
WHITE_THRESHOLD = 250


def save(fig: plt.Figure, name: str, dpi: int = 180) -> Path:
    out_path = OUT / name
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def load_training_stats(
    data_dir: Path = DATA,
    seed: int = 42,
    pixels_per_image: int = 16,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stream ScienceQA training images and collect per-image stats and sampled pixels."""
    rng = np.random.default_rng(seed)
    means, deviations, pixels = [], [], []
    unique_indices = []
    seen_hashes: set[bytes] = set()

    with (
        h5py.File(data_dir / "train_x.h5", "r") as xf,
        h5py.File(data_dir / "train_y.h5", "r") as yf,
    ):
        x = xf["x"]
        labels = np.asarray(yf["y"][:]).reshape(-1)
        for start in range(0, len(x), batch_size):
            images = np.asarray(x[start : start + batch_size])
            means.extend(images.mean(axis=(1, 2, 3)))
            deviations.extend(images.std(axis=(1, 2, 3)))
            flat = images.reshape(-1, 3)
            sample_size = min(len(images) * pixels_per_image, len(flat))
            chosen = rng.choice(len(flat), size=sample_size, replace=False)
            pixels.append(flat[chosen].astype(np.float64) / 255.0)
            for offset, img in enumerate(images):
                digest = img.tobytes()
                if digest not in seen_hashes:
                    seen_hashes.add(digest)
                    unique_indices.append(start + offset)

    return (
        labels,
        np.asarray(means, dtype=np.float64),
        np.asarray(deviations, dtype=np.float64),
        np.concatenate(pixels, axis=0),
        np.asarray(unique_indices, dtype=np.int64),
    )


def generate_scatter(
    labels: np.ndarray,
    means: np.ndarray,
    deviations: np.ndarray,
) -> Path:
    """Lecture 1.1, §3.4, Figure 2: two-feature training scatter."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, label in SUBJECTS.items():
        ax.scatter(
            means[labels == k],
            deviations[labels == k],
            s=7,
            alpha=0.35,
            label=label,
        )
    ax.set(xlabel="Mean RGB intensity", ylabel="RGB intensity standard deviation")
    ax.legend()
    fig.tight_layout()
    return save(fig, "scienceqa_scatter.png")


def generate_pixel_kde(pixel_samples: np.ndarray) -> Path:
    """Lecture 1.2, §5.4, Figure 3: filled per-channel RGB pixel intensity KDE."""
    fig, ax = plt.subplots(figsize=(10, 5))
    channels = [
        (0, "red", "RED"),
        (1, "green", "GREEN"),
        (2, "blue", "BLUE"),
    ]
    handles = []
    for channel, color, label in channels:
        values = pixel_samples[:, channel]
        kde = gaussian_kde(values)
        bw = float(np.sqrt(kde.covariance[0, 0]))
        grid = np.linspace(values.min() - 3.0 * bw, values.max() + 3.0 * bw, 512)
        density = kde(grid)
        ax.fill_between(grid, density, color=color, alpha=0.25, linewidth=0)
        ax.plot(grid, density, color=color, linewidth=1.2, alpha=0.9)
        handles.append(
            Patch(
                facecolor=matplotlib.colors.to_rgba(color, 0.25),
                edgecolor=color,
                linewidth=1.2,
                label=label,
            )
        )

    ax.set(
        title="Pixel Intensity Distribution (Per Channel)",
        xlabel="Intensity (0.0 - 1.0)",
        ylabel="Density",
        xlim=(-0.15, 1.15),
    )
    ax.set_xticks(np.linspace(0.0, 1.0, 6))
    ax.set_ylim(bottom=0.0)
    ax.grid(True, alpha=0.25)
    ax.legend(handles=handles, loc="upper center")
    fig.tight_layout()
    return save(fig, "scienceqa_pixel_kde.png")


def generate_mean_intensity(means: np.ndarray) -> Path:
    """Lecture 1.2, §5.5, Figure 4: histogram + KDE of mean intensities with thresholds."""
    fig, ax = plt.subplots(figsize=(10, 5))
    _, edges, _ = ax.hist(
        means,
        bins=50,
        range=(0.0, 255.0),
        color="#6db7b7",
        edgecolor="#243b3b",
        linewidth=0.8,
        alpha=0.75,
    )
    bin_width = float(edges[1] - edges[0])
    grid = np.linspace(0.0, 255.0, 512)
    kde_counts = gaussian_kde(means)(grid) * len(means) * bin_width
    ax.plot(grid, kde_counts, color="#008080", linewidth=1.6)

    ax.axvline(
        BLACK_THRESHOLD,
        color="red",
        linestyle="--",
        linewidth=1.4,
        label="Black threshold",
    )
    ax.axvline(
        WHITE_THRESHOLD,
        color="red",
        linestyle="--",
        linewidth=1.4,
        label="White threshold",
    )
    ax.set(
        title="Distribution of Image Mean Intensities (All Images)",
        xlabel="Mean Pixel Value (0-255)",
        ylabel="Count",
    )
    ax.set_ylim(bottom=0.0)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return save(fig, "scienceqa_mean_intensity.png")


def generate_quality_panel(
    labels: np.ndarray,
    means: np.ndarray,
    unique_indices: np.ndarray,
    data_dir: Path = DATA,
    seed: int = 42,
) -> Path:
    """Lecture 1.2, §5.6, Figure 5: 4x4 ScienceQA data quality inspection grid."""
    rng = np.random.default_rng(seed)

    nat_candidates = unique_indices[labels[unique_indices] == 0]
    soc_candidates = unique_indices[labels[unique_indices] == 1]
    random_nat = rng.choice(nat_candidates, size=4, replace=False)
    random_soc = rng.choice(soc_candidates, size=4, replace=False)

    unique_means = means[unique_indices]
    darkest = unique_indices[np.argsort(unique_means)[:4]]
    brightest = unique_indices[np.argsort(unique_means)[-4:]]

    rows = [
        ("Random Natural Science", random_nat),
        ("Random Social Science", random_soc),
        ("Darkest (Artifacts?)", darkest),
        ("Brightest (Empty?)", brightest),
    ]

    fig, axes = plt.subplots(4, 4, figsize=(12, 12.8))
    with h5py.File(data_dir / "train_x.h5", "r") as xf:
        x = xf["x"]
        for row_idx, (row_label, indices) in enumerate(rows):
            for col_idx, idx in enumerate(indices):
                ax = axes[row_idx, col_idx]
                img = np.asarray(x[int(idx)], dtype=np.uint8)
                label = int(labels[idx])
                mean_val = float(means[idx])
                title_color = "green" if label == 0 else "red"

                ax.imshow(img)
                ax.set_title(
                    f"Idx: {int(idx)}\nLabel: {label} ({SUBJECTS[label]})\nMean: {mean_val:.1f}",
                    fontsize=9.5,
                    fontweight="bold",
                    color=title_color,
                    pad=6,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if col_idx == 0:
                    ax.set_ylabel(
                        row_label,
                        fontsize=11,
                        fontweight="bold",
                        labelpad=12,
                    )

    fig.suptitle("ScienceQA Data Quality Inspection", fontsize=15, y=0.992)
    fig.tight_layout(h_pad=1.2, rect=(0.0, 0.0, 1.0, 0.965))
    return save(fig, "scienceqa_quality_panel.png")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate ScienceQA figures for PyTorch Introduction I and II."
    )
    parser.add_argument(
        "--figure",
        choices=[
            "all",
            "montage",
            "class_balance",
            "scatter",
            "pixel_kde",
            "mean_intensity",
            "quality_panel",
        ],
        default="all",
        help="Which figure to generate (default: all).",
    )
    args = parser.parse_args()

    if args.figure in ("all", "montage"):
        generate_montage()
    if args.figure in ("all", "class_balance"):
        generate_class_balance()

    needs_stats = args.figure in (
        "all",
        "scatter",
        "pixel_kde",
        "mean_intensity",
        "quality_panel",
    )
    if needs_stats:
        labels, means, deviations, pixel_samples, unique_indices = load_training_stats()
        if args.figure in ("all", "scatter"):
            generate_scatter(labels, means, deviations)
        if args.figure in ("all", "pixel_kde"):
            generate_pixel_kde(pixel_samples)
        if args.figure in ("all", "mean_intensity"):
            generate_mean_intensity(means)
        if args.figure in ("all", "quality_panel"):
            generate_quality_panel(labels, means, unique_indices)


if __name__ == "__main__":
    main()
