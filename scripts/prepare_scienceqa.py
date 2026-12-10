"""Build the Week 1 HDF5 pairs from the downloaded ScienceQA Parquet splits.

From the repository root, run python scripts/prepare_scienceqa.py.
Requires pyarrow, Pillow, numpy, and h5py.
"""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps

DATA = Path(__file__).resolve().parents[1] / 'data' / 'scienceqa'
LABELS = {'natural science': 0, 'social science': 1}


def export_split(split, stage):
    shards = sorted((DATA / 'data').glob(f'{split}-*.parquet'))
    if not shards:
        raise FileNotFoundError(f'Missing {split} Parquet files. Run download_datasets.py first.')
    with h5py.File(stage / f'{split}_x.h5', 'w') as xf, h5py.File(stage / f'{split}_y.h5', 'w') as yf:
        x = xf.create_dataset('x', (0, 96, 96, 3), maxshape=(None, 96, 96, 3), dtype='uint8', chunks=(8, 96, 96, 3))
        y = yf.create_dataset('y', (0,), maxshape=(None,), dtype='int64')
        for shard in shards:
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=64, columns=['image', 'subject']):
                images, labels = [], []
                for row in batch.to_pylist():
                    if row['image'] is None or row['subject'] not in LABELS:
                        continue
                    with Image.open(BytesIO(row['image']['bytes'])) as image:
                        images.append(np.asarray(ImageOps.pad(image.convert('RGB'), (96, 96))))
                    labels.append(LABELS[row['subject']])
                if images:
                    start = len(y)
                    x.resize(start + len(labels), axis=0)
                    y.resize(start + len(labels), axis=0)
                    x[start:] = images
                    y[start:] = labels
        if set(np.unique(y[:])) != {0, 1}:
            raise ValueError(f'{split} must contain both subjects')
        print(f'{split}: {len(y)} images', flush=True)


if __name__ == '__main__':
    with TemporaryDirectory(dir=DATA) as tmp:
        stage = Path(tmp)
        for split in ('train', 'validation', 'test'):
            export_split(split, stage)
        for path in stage.glob('*.h5'):
            path.replace(DATA / path.name)
