from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from tcga_dataloader import TCGADataset


def main():
    torch.manual_seed(0)
    data = Path(__file__).resolve().parent
    text_embeddings = data.parent / "vllm" / "src" / "data" / "embeddings.pkl"

    # For the smoke test, omit patient_ids so the loader uses only matched patients.
    dataset = TCGADataset(
        data / "tcga_titan_embeddings.pkl",
        data / "tcga_patient_to_cancer_type.csv",
        text_embeddings_path=text_embeddings,
    )
    if len(dataset.class_to_idx) < 2:
        raise SystemExit("The smoke test needs matched patients from at least two classes.")

    # Join the slide and text vectors, then reuse this batch for every step.
    loader = DataLoader(dataset, batch_size=10)
    (slides, text), labels = next(iter(loader))
    features = torch.cat((slides, text), dim=1)
    print(f"Slides: {slides.shape}, text: {text.shape}, labels: {labels.shape}")

    model = nn.Sequential(
        nn.Linear(features.shape[1], 64),
        nn.ReLU(),
        nn.Linear(64, len(dataset.class_to_idx)),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        print(f"Initial loss: {criterion(model(features), labels).item():.4f}")

    for _ in range(50):
        optimizer.zero_grad()
        loss = criterion(model(features), labels)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        print(f"Final loss:   {criterion(model(features), labels).item():.4f}")


if __name__ == "__main__":
    main()