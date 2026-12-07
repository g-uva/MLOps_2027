"""Q8: benchmark warmed-up resident-batch inference on CPU or GPU.
Run from the repository root; remaining arguments are passed to the implementation.
"""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "experiments/benchmark.py"),
        run_name="__main__",
    )
