import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import torch

from ml_core.data.loader import make_dataloader
from ml_core.models import MLP
from ml_core.utils import load_config, seed_everything


def main(args):
    config = load_config(args.config)
    config["data"]["batch_size"] = args.batch_size
    if args.big:
        config["model"]["hidden_units"] = config["benchmark"]["big_hidden_units"]
    seed_everything(config["seed"])
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model = MLP(config["data"]["input_shape"], **config["model"]).to(device).eval()
    loader = make_dataloader(config, "valid")
    host_images, _ = next(iter(loader))
    images = host_images.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        for _ in range(5):
            model(images)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            if args.gpu_memory_snapshot:
                subprocess.run(["nvidia-smi"], check=True)
        start = time.perf_counter()
        for _ in range(args.iterations):
            model(images)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
    result = {
        "device": args.device,
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_total_bytes": torch.cuda.get_device_properties(device).total_memory
        if device.type == "cuda"
        else None,
        "measurement": "resident-batch FP32 inference; excludes HDF5, transfer and backward",
        "model": "big" if args.big else "baseline",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "batch_size": len(images),
        "images_per_second": len(images) * args.iterations / elapsed,
        "batch_ms": elapsed * 1000 / args.iterations,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
    }
    print(json.dumps(result))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Time PCam forward passes on one resident batch"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", required=True, choices=["cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--big", action="store_true")
    parser.add_argument("--gpu-memory-snapshot", action="store_true")
    parser.add_argument("--output", type=Path)
    main(parser.parse_args())
