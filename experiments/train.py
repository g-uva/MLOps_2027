import argparse
import os
from pathlib import Path

import torch

from ml_core.data import get_dataloaders
from ml_core.models import MLP
from ml_core.solver import Trainer
from ml_core.utils import load_config, seed_everything


def main(args):
    config = load_config(args.config)
    config["seed"] = args.seed if args.seed is not None else config["seed"]
    if args.run_name:
        config["experiment_name"] = args.run_name
    if args.data_path:
        config["data"]["data_path"] = args.data_path
    if args.batch_size:
        config["data"]["batch_size"] = args.batch_size
    if args.learning_rate is not None:
        config["training"]["learning_rate"] = args.learning_rate
    if args.hidden_units:
        config["model"]["hidden_units"] = args.hidden_units
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    config["data"]["data_path"] = str(Path(config["data"]["data_path"]).resolve())
    training = config["training"]
    device = args.device or training.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    training["device"] = device
    if training.get("deterministic", False):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_everything(config["seed"])
    torch.use_deterministic_algorithms(training.get("deterministic", False))
    torch.backends.cudnn.benchmark = False
    train_loader, val_loader = get_dataloaders(config)
    model = MLP(config["data"]["input_shape"], **config["model"]).to(device)
    optimiser_name = training.get("optimiser", "sgd").lower()
    if optimiser_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=training["learning_rate"],
            momentum=training.get("momentum", 0.0),
            weight_decay=training.get("weight_decay", 0.0),
        )
    elif optimiser_name == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=training["learning_rate"],
            weight_decay=training.get("weight_decay", 0.0),
        )
    else:
        raise ValueError(f"Unsupported optimiser: {optimiser_name}")
    Trainer(model, optimizer, config, device).fit(train_loader, val_loader)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the PCam MLP")
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--data-path")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--run-name")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--hidden-units", type=int, nargs="+")
    parser.add_argument("--epochs", type=int)
    main(parser.parse_args())
