"""Exercise cleaning, multiprocessing and checkpoint inference contracts."""

import h5py
import numpy as np
import torch

from ml_core.data.loader import get_dataloaders
from ml_core.data.pcam import PCAMDataset
from ml_core.models import MLP
from ml_core.solver.trainer import Trainer, evaluate


def make_files(path):
    for split in ["train", "valid"]:
        stem = path / f"camelyonpatch_level_2_split_{split}"
        rng = np.random.default_rng(42)
        images = rng.integers(30, 200, (8, 96, 96, 3)).astype(np.float32)
        images[0, 0, 0] = [np.nan, -10, 1e5]
        images[1] = 0
        images[2] = 255
        with h5py.File(f"{stem}_x.h5", "w") as f:
            f["x"] = images
        with h5py.File(f"{stem}_y.h5", "w") as f:
            f["y"] = np.arange(8).reshape(-1, 1) % 2


def test_nan_cleaning_precedes_filter_and_cast(tmp_path):
    make_files(tmp_path)
    ds = PCAMDataset(
        str(tmp_path / "camelyonpatch_level_2_split_train_x.h5"),
        str(tmp_path / "camelyonpatch_level_2_split_train_y.h5"),
        filter_data=True,
    )
    assert len(ds) == 6  # A partially NaN image survives; black and white do not.
    image, _ = ds[0]
    assert image[:, 0, 0].tolist() == [0, 0, 255]
    assert torch.isfinite(image).all()
    ds.close()


def test_workers_and_checkpoint_roundtrip(tmp_path):
    make_files(tmp_path)
    config = {
        "experiment_name": "integration",
        "seed": 42,
        "data": {"data_path": str(tmp_path), "batch_size": 4, "num_workers": 2},
        "model": {"hidden_units": [4], "num_classes": 2, "dropout_rate": 0},
        "training": {"device": "cpu", "save_dir": str(tmp_path / "runs"), "epochs": 2},
    }
    train, valid = get_dataloaders(config)
    images, labels = next(iter(train))
    assert images.shape == (4, 3, 96, 96) and labels.shape == (4,)
    model = MLP([3, 96, 96], **config["model"])
    trainer = Trainer(
        model, torch.optim.SGD(model.parameters(), lr=0.01), config, "cpu"
    )
    trainer.fit(train, valid)
    checkpoint = torch.load(
        trainer.tracker.run_dir / "best_model.pt", weights_only=True
    )
    restored = MLP([3, 96, 96], **config["model"])
    restored.load_state_dict(checkpoint["model_state_dict"])
    loss, y, scores, _ = evaluate(restored, valid, torch.nn.CrossEntropyLoss(), "cpu")
    assert np.isfinite(loss) and len(y) == 8 and np.isfinite(scores).all()
    assert 0 <= checkpoint["metrics"]["threshold"] <= 1
    assert (trainer.tracker.run_dir / "requirements.txt").exists()
