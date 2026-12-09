"""Q9: plot recorded losses, gradients, learning rates and PR curves.
Run from the repository root; remaining arguments are passed to the implementation.
"""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(
        str(
            Path(__file__).resolve().parents[2] / "scripts/plotting/plot_results_csv.py"
        ),
        run_name="__main__",
    )
