import csv
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml


class ExperimentTracker:
    def __init__(self, experiment_name, config, base_dir="experiments/results"):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.run_dir = Path(base_dir) / f"{experiment_name}-{stamp}"
        self.run_dir.mkdir(parents=True)
        (self.run_dir / "config.yaml").write_text(yaml.safe_dump(config))
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True
        )
        metadata = {
            "git_commit": git.stdout.strip() or None,
            "git_dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": str(torch.__version__),
            "cuda_build": torch.version.cuda,
            "gpu": torch.cuda.get_device_name()
            if config["training"]["device"] == "cuda"
            else None,
        }
        (self.run_dir / "environment.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
        self.metrics_file = (self.run_dir / "metrics.csv").open("w", newline="")
        self.metrics = None
        self.steps_file = (self.run_dir / "steps.csv").open("w", newline="")
        self.steps = csv.writer(self.steps_file)
        self.steps.writerow(["epoch", "step", "loss", "gradient_norm"])

    def log_metrics(self, epoch, metrics):
        if self.metrics is None:
            self.metrics = csv.DictWriter(
                self.metrics_file, fieldnames=["epoch", *metrics]
            )
            self.metrics.writeheader()
        self.metrics.writerow({"epoch": epoch, **metrics})
        self.metrics_file.flush()

    def log_step(self, epoch, step, loss, grad_norm):
        self.steps.writerow([epoch, step, loss, grad_norm])

    def get_checkpoint_path(self, filename):
        return str(self.run_dir / filename)

    def close(self):
        self.metrics_file.close()
        self.steps_file.close()
