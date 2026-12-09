"""Q2: audit official splits without mixing training and evaluation data.
Run from the repository root; remaining arguments are passed to the implementation.
"""

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "scripts/pcam_audit.py"),
        run_name="__main__",
    )
