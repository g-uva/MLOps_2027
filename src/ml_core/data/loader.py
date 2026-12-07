import random
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms

from .pcam import PCAMDataset


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_dataloader(config, split):
    data = config["data"]
    stem = Path(data["data_path"]) / f"camelyonpatch_level_2_split_{split}"
    train = split == "train"
    dataset = PCAMDataset(
        f"{stem}_x.h5",
        f"{stem}_y.h5",
        transform=transforms.ToTensor(),
        filter_data=train and data.get("filter_train", False),
    )
    if not len(dataset):
        raise ValueError(f"No usable images in {split}")
    seed = config.get("seed", 42)
    sampler = None
    if train:
        with h5py.File(dataset.y_path, "r") as source:
            labels = source["y"][:].reshape(-1)[dataset.indices]
        weights = 1.0 / np.bincount(labels)[labels]
        sampler = WeightedRandomSampler(
            weights, len(weights), generator=torch.Generator().manual_seed(seed)
        )
    return DataLoader(
        dataset,
        batch_size=data["batch_size"],
        sampler=sampler,
        num_workers=data.get("num_workers", 0),
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed + 1),
        persistent_workers=data.get("num_workers", 0) > 0,
        multiprocessing_context="spawn" if data.get("num_workers", 0) > 0 else None,
        pin_memory=config.get("training", {}).get("device") == "cuda",
    )


def get_dataloaders(config):
    return make_dataloader(config, "train"), make_dataloader(config, "valid")
