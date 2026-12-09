from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

DATA_DIR = Path("data/scienceqa")
OUT_PATH = Path("scienceqa_montage.png")

ROWS, COLS = 4, 16
TILE = 96
SEED = 42
SHOW_LABEL_BORDER = False  # True to outline class 0 (green) vs class 1 (blue)

with h5py.File(DATA_DIR / "train_x.h5", "r") as fx, h5py.File(DATA_DIR / "train_y.h5", "r") as fy:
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

# Balanced sample: 32 natural science (0) + 32 social science (1)
rng = np.random.default_rng(SEED)
n_per_class = (ROWS * COLS) // 2
idx0 = rng.choice(unique_idx[y[unique_idx] == 0], size=n_per_class, replace=False)
idx1 = rng.choice(unique_idx[y[unique_idx] == 1], size=n_per_class, replace=False)

chosen = np.concatenate([idx0, idx1])
rng.shuffle(chosen)  # Remove this line if you prefer top 2 rows = class 0, bottom 2 = class 1

canvas = Image.new("RGB", (COLS * TILE, ROWS * TILE))
for k, idx in enumerate(chosen):
    r, c = divmod(k, COLS)
    tile = Image.fromarray(x[idx])
    if SHOW_LABEL_BORDER:
        color = (46, 160, 67) if y[idx] == 0 else (31, 111, 235)
        ImageDraw.Draw(tile).rectangle([0, 0, TILE - 1, TILE - 1], outline=color, width=2)
    canvas.paste(tile, (c * TILE, r * TILE))

canvas.save(OUT_PATH)
print(f"Saved {OUT_PATH} ({canvas.size[0]}x{canvas.size[1]})")