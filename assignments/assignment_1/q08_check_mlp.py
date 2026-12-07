"""Q8: demonstrate the flattened input, output shape and a real weight update."""

import torch

from ml_core.models import MLP


def main():
    torch.manual_seed(42)
    model = MLP([3, 96, 96], [64, 32])
    images = torch.randn(4, 3, 96, 96)
    labels = torch.tensor([0, 1, 0, 1])
    before = next(model.parameters()).detach().clone()
    optimiser = torch.optim.SGD(model.parameters(), lr=0.01)
    logits = model(images)
    loss = torch.nn.functional.cross_entropy(logits, labels)
    loss.backward()
    optimiser.step()
    changed = not torch.equal(before, next(model.parameters()))
    print(f"Flattened input: {model.input_dim}; output shape: {tuple(logits.shape)}")
    print(
        f"Parameters: {sum(p.numel() for p in model.parameters())}; weights updated: {changed}"
    )
    assert logits.shape == (4, 2) and changed


if __name__ == "__main__":
    main()
