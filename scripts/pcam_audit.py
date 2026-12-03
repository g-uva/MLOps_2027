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
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for split in ("train", "valid", "test"):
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
            for index in indices:
                image = images[index]
                invalid += int(
                    (~np.isfinite(image) | (image < 0) | (image > 255)).any()
                )
                means.append(float(np.clip(np.nan_to_num(image), 0, 255).mean()))
                hashes[split].add(hashlib.sha256(image.tobytes()).hexdigest())
            splits[split] = {
                "class_counts": counts.tolist(),
                "pixel_dtype": str(images.dtype),
                "image_file_bytes": Path(f"{stem}_x.h5").stat().st_size,
                "sampled_images": len(indices),
                "sampled_invalid_images": invalid,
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
    fig.tight_layout()
    fig.savefig(args.output / "pcam_audit.png", dpi=140)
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
