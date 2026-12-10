import argparse
from pathlib import Path

import h5py
import matplotlib
import numpy as np
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "scienceqa"


def generate_montage(
    data_dir: Path = DATA_DIR,
    out_path: Path = SCRIPT_DIR / "scienceqa_montage.png",
    rows: int = 4,
    cols: int = 16,
    tile_size: int = 96,
    seed: int = 42,
    show_label_border: bool = False,
) -> Path:
    with (
        h5py.File(data_dir / "train_x.h5", "r") as fx,
        h5py.File(data_dir / "train_y.h5", "r") as fy,
    ):
        x = fx["x"][:]
        y = fy["y"][:].reshape(-1)

    # Deduplicate (ScienceQA shares images across multiple questions)
    seen = set()
    unique_idx = []
    for i, img in enumerate(x):
        key = img.tobytes()
        if key not in seen:
            seen.add(key)
            unique_idx.append(i)
    unique_idx = np.array(unique_idx)

    # Balanced sample: half natural science (0), half social science (1)
    rng = np.random.default_rng(seed)
    n_per_class = (rows * cols) // 2
    idx0 = rng.choice(unique_idx[y[unique_idx] == 0], size=n_per_class, replace=False)
    idx1 = rng.choice(unique_idx[y[unique_idx] == 1], size=n_per_class, replace=False)

    chosen = np.concatenate([idx0, idx1])
    rng.shuffle(chosen)

    canvas = Image.new("RGB", (cols * tile_size, rows * tile_size))
    for k, idx in enumerate(chosen):
        r, c = divmod(k, cols)
        tile = Image.fromarray(x[idx])
        if show_label_border:
            color = (46, 160, 67) if y[idx] == 0 else (31, 111, 235)
            ImageDraw.Draw(tile).rectangle(
                [0, 0, tile_size - 1, tile_size - 1], outline=color, width=2
            )
        canvas.paste(tile, (c * tile_size, r * tile_size))

    canvas.save(out_path)
    print(f"Saved {out_path} ({canvas.size[0]}x{canvas.size[1]})")
    return out_path


def generate_class_balance(
    data_dir: Path = DATA_DIR,
    out_path: Path = SCRIPT_DIR / "class_balance_full.png",
    dpi: int = 200,
) -> Path:
    with h5py.File(data_dir / "train_y.h5", "r") as fy:
        labels = np.asarray(fy["y"][:]).reshape(-1)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary class labels (0 or 1).")
    class_counts = np.bincount(labels.astype(np.int64), minlength=2)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(
        ["Natural science (0)", "Social science (1)"],
        class_counts,
        color=["purple", "#ffe000"],
    )
    ax.set(
        title=f"Full Dataset Class Balance (N={class_counts.sum():,})",
        ylabel="Number of images",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path} (counts={class_counts.tolist()})")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Lecture 1.2 ScienceQA figures.")
    parser.add_argument(
        "--figure",
        choices=["all", "montage", "class_balance"],
        default="all",
        help="Which figure to generate (default: all).",
    )
    args = parser.parse_args()

    if args.figure in ("all", "montage"):
        generate_montage()
    if args.figure in ("all", "class_balance"):
        generate_class_balance()


if __name__ == "__main__":
    main()
