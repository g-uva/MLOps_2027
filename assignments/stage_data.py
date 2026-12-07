"""Stage the configured, unchanged PCAM files for a Slurm job."""

import argparse
import os
import shutil
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="assignments/assignment_2/config.yaml")
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args, _ = parser.parse_known_args()
    data = yaml.safe_load(Path(args.config).read_text())["data"]
    source = Path(data["data_path"])
    if not source.exists() and data.get("source_data_path"):
        source = Path(data["source_data_path"])
    files = [
        source / f"camelyonpatch_level_2_split_{split}_{key}.h5"
        for split in ["train", "valid", "test"]
        for key in ["x", "y"]
    ]
    total = sum(path.stat().st_size for path in files)
    memory = os.environ.get("SLURM_MEM_PER_NODE", "")
    if memory.isdigit() and total > int(memory) * 1024**2 * 0.65:
        raise MemoryError(
            "Data exceeds the staging allowance; increase the job's --mem."
        )
    print(
        f"Source: {source.resolve()}; {total / 1024**3:.2f} GiB; destination: {args.destination}",
        flush=True,
    )
    if not args.dry_run:
        args.destination.mkdir(parents=True, exist_ok=True)
        for path in files:
            shutil.copyfile(path, args.destination / path.name)


if __name__ == "__main__":
    main()
