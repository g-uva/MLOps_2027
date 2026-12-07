"""Q5 part 2: rank the eight validation configurations and visualise correlations.
Run from the repository root; remaining arguments are passed to the implementation.
"""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(
        str(
            Path(__file__).resolve().parents[2] / "scripts/plotting/summarize_sweep.py"
        ),
        run_name="__main__",
    )
