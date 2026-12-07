import argparse
import hashlib
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    random = np.random.default_rng(args.seed)
    splits = {}
    hashes = {}
    gallery, gallery_axes = plt.subplots(3, 6, figsize=(12, 6))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for row, split in enumerate(("train", "valid", "test")):
        stem = args.data_path / f"camelyonpatch_level_2_split_{split}"
        with h5py.File(f"{stem}_x.h5", "r") as x, h5py.File(f"{stem}_y.h5", "r") as y:
            images = x["x"]
            labels = y["y"][:].reshape(-1)
            if len(images) != len(labels):
                raise ValueError(f"{split}: image and label counts differ")
            indices = sorted(
                random.choice(
                    len(images), size=min(args.samples, len(images)), replace=False
                )
            )
            counts = np.bincount(labels, minlength=2)
            means = []
            hashes[split] = set()
            invalid = 0
            nan_pixels = 0
            outlier_pixels = 0
            black_or_white = 0
            pixel_min, pixel_max = float("inf"), float("-inf")
            for index in indices:
                image = images[index]
                nan_pixels += int(np.isnan(image).sum())
                outlier_pixels += int(((image < 0) | (image > 255)).sum())
                finite = image[np.isfinite(image)]
                if finite.size:
                    pixel_min = min(pixel_min, float(finite.min()))
                    pixel_max = max(pixel_max, float(finite.max()))
                invalid += int(
                    (~np.isfinite(image) | (image < 0) | (image > 255)).any()
                )
                means.append(float(np.clip(np.nan_to_num(image), 0, 255).mean()))
                black_or_white += int(means[-1] in (0, 255))
                hashes[split].add(hashlib.sha256(image.tobytes()).hexdigest())
            for axis, index in zip(gallery_axes[row], indices[:6]):
                axis.imshow(
                    np.clip(np.nan_to_num(images[index]), 0, 255).astype(np.uint8)
                )
                axis.set_title(f"{split} #{index}: y={labels[index]}", fontsize=8)
                axis.set_axis_off()
            splits[split] = {
                "class_counts": counts.tolist(),
                "pixel_dtype": str(images.dtype),
                "image_file_bytes": Path(f"{stem}_x.h5").stat().st_size,
                "sampled_images": len(indices),
                "sampled_invalid_images": invalid,
                "samples": len(labels),
                "sampled_nan_pixels": nan_pixels,
                "sampled_out_of_range_pixels": outlier_pixels,
                "sampled_black_or_white_tiles": black_or_white,
                "sampled_finite_pixel_min": pixel_min,
                "sampled_finite_pixel_max": pixel_max,
                "sampled_mean_intensity": float(np.mean(means)),
            }
            axes[0].plot([0, 1], counts / counts.sum(), marker="o", label=split)
            axes[1].hist(
                means, bins=np.linspace(0, 255, 31), histtype="step", label=split
            )
    for axis, x, y in zip(
        axes, ["Class", "Mean tile intensity"], ["Fraction", "Sampled tiles"]
    ):
        axis.set(xlabel=x, ylabel=y)
        axis.legend()
    axes[0].set(ylim=(0, 1), xticks=[0, 1], title="Class balance (all labels)")
    axes[1].set_title(f"Tile intensities (up to {args.samples} per split)")
    fig.tight_layout()
    fig.savefig(args.output / "pcam_audit.png", dpi=140)
    plt.close(fig)
    gallery.tight_layout()
    gallery.savefig(args.output / "sample_tiles.png", dpi=140)
    plt.close(gallery)
    overlaps = {
        f"{a}/{b}": len(hashes[a] & hashes[b])
        for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]
    }
    report = {
        "splits": splits,
        "sampled_exact_image_overlaps": overlaps,
        "patient_disjointness_verified": False,
    }
    (args.output / "pcam_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect the supplied PCam splits")
    parser.add_argument("--data-path", type=Path, default=Path("data/pcam"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
