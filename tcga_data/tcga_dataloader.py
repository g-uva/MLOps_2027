import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

class TCGADataset(Dataset):
    """
    Dataset class for TCGA embeddings and cancer type labels.
    Supply the encoder's patient-ID-to-vector pickle to get ((slide, text), label).
    Without that file, samples have the original (slide, label) format.
    """
    def __init__(
        self,
        pickle_path: str,
        csv_path: str,
        class_to_idx=None,
        patient_ids=None,
        *,
        text_embeddings_path=None,
    ):
        with open(pickle_path, "rb") as f:
            self.embedding_data = pickle.load(f)
        self.text_embeddings = None
        if text_embeddings_path is not None:
            with open(text_embeddings_path, "rb") as f:
                self.text_embeddings = pickle.load(f)

        self.labels_df = pd.read_csv(csv_path)
        self.id_to_label = dict(zip(self.labels_df["patient_id"], self.labels_df["cancer_type"]))
        eligible_ids = self.embedding_data.keys() & self.id_to_label.keys()
        if self.text_embeddings is not None:
            eligible_ids &= self.text_embeddings.keys()

        if class_to_idx is None:
            self.cancer_types = sorted({self.id_to_label[pid] for pid in eligible_ids})
            class_to_idx = {name: i for i, name in enumerate(self.cancer_types)}
        self.class_to_idx = class_to_idx
        self.valid_patient_ids = sorted(eligible_ids)

        if patient_ids is not None:
            requested_ids = set(patient_ids)
            if len(requested_ids) != len(patient_ids):
                raise ValueError("Split contains duplicate patient IDs")
            missing_ids = requested_ids - set(self.valid_patient_ids)
            if missing_ids:
                raise ValueError(f"{len(missing_ids)} split patients lack a required embedding or label")
            self.valid_patient_ids = sorted(requested_ids)

    def __len__(self):
        """Returns the total number of valid patients in the dataset."""
        return len(self.valid_patient_ids)

    def __getitem__(self, idx):
        """Return one sample per patient, averaging that patient's slide vectors."""
        pid = self.valid_patient_ids[idx]
        embeddings = np.asarray(self.embedding_data[pid]["embeddings"], dtype=np.float32)
        if embeddings.ndim != 2 or not embeddings.shape[0]:
            raise ValueError(f"Expected a nonempty list of slide vectors for {pid}")
        x = torch.from_numpy(embeddings.mean(axis=0))

        label_name = self.id_to_label[pid]
        y = torch.tensor(self.class_to_idx[label_name], dtype=torch.long)

        if self.text_embeddings is None:
            return x, y

        text = np.asarray(self.text_embeddings[pid], dtype=np.float32)
        if text.ndim != 1 or not text.size or not np.isfinite(text).all():
            raise ValueError(f"Expected a nonempty finite text vector for {pid}")
        return (x, torch.from_numpy(text)), y


def main():
    data = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Inspect a batch of TCGA embeddings")
    parser.add_argument("--manifest", type=Path, default=data / "patient_splits.json")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--text-embeddings", type=Path, help="Encoder output pickle keyed by patient ID")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    dataset = TCGADataset(
        data / "tcga_titan_embeddings.pkl",
        data / "tcga_patient_to_cancer_type.csv",
        class_to_idx=manifest.get("class_to_idx"),
        patient_ids=manifest["splits"][args.split],
        text_embeddings_path=args.text_embeddings,
    )
    features, labels = next(iter(DataLoader(dataset, batch_size=args.batch_size)))
    print(f"{args.split}: {len(dataset)} patients, {len(dataset.class_to_idx)} classes")
    if args.text_embeddings is None:
        print(f"Slide batch: {tuple(features.shape)}")
    else:
        slides, text = features
        print(f"Slide batch: {tuple(slides.shape)}, text batch: {tuple(text.shape)}")
    print(f"Labels: {tuple(labels.shape)}")


if __name__ == "__main__":
    main()
