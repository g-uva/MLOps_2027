"""Q9: train the MLP and save batch/epoch losses and checkpoints.
Run from the repository root; remaining arguments are passed to the implementation.
"""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "experiments/train.py"),
        run_name="__main__",
    )
