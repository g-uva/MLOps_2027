import os
from typing import Callable, Optional, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class PCAMDataset(Dataset):
    def __init__(
        self,
        x_path: str,
        y_path: str,
        transform: Optional[Callable] = None,
        filter_data: bool = False,
    ):
        self.x_path = x_path
        self.y_path = y_path
        self.transform = transform
        self._pid = None
        self._files = ()
        with h5py.File(x_path, "r") as source:
            images = source["x"]
            self.indices = np.arange(len(images))
            if filter_data:
                valid = []
                for start in range(0, len(images), 256):
                    means = images[start : start + 256].mean(axis=(1, 2, 3))
                    valid.extend(start + np.flatnonzero((means > 0) & (means < 255)))
                self.indices = np.asarray(valid, dtype=np.int64)

    def _open_files(self):
        # Each worker opens its own HDF5 handles on first access.
        if self._pid != os.getpid():
            for handle in self._files:
                handle.close()
            self._files = (h5py.File(self.x_path, "r"), h5py.File(self.y_path, "r"))
            self._pid = os.getpid()
        return self._files

    def __getstate__(self):
        return {**self.__dict__, "_pid": None, "_files": ()}

    @property
    def y_data(self):
        return self._open_files()[1]["y"]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        images, labels = self._open_files()
        row = self.indices[idx]
        image = images["x"][row]
        label = labels["y"][row].item()
        image = np.clip(np.nan_to_num(image, nan=0.0), 0, 255).astype(np.uint8)
        if self.transform is not None:
            image = self.transform(image)
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float()
        return image, torch.tensor(label, dtype=torch.long)
