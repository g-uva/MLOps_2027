import h5py
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    fbeta_score,
    precision_recall_curve,
)
from torch import nn

from ..utils import ExperimentTracker


def evaluate(model, dataloader, criterion, device):
    model.eval()
    loss_sum = 0.0
    labels, scores, brightness = [], [], []
    with torch.inference_mode():
        for images, targets in dataloader:
            logits = model(images.to(device))
            loss_sum += criterion(logits, targets.to(device)).item() * len(targets)
            labels.append(targets.cpu().numpy())
            scores.append(logits.softmax(dim=1)[:, 1].cpu().numpy())
            brightness.append(images.mean(dim=(1, 2, 3)).cpu().numpy())
    return (
        loss_sum / len(dataloader.dataset),
        np.concatenate(labels),
        np.concatenate(scores),
        np.concatenate(brightness),
    )


def select_threshold(labels, scores, beta):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    weight = beta**2
    denominator = weight * precision[:-1] + recall[:-1]
    fbeta = np.divide(
        (1 + weight) * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return float(thresholds[fbeta.argmax()])


class Trainer:
    def __init__(self, model, optimizer, config, device):
        self.model = model
        self.optimizer = optimizer
        self.config = config
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.training = config["training"]
        self.beta = self.training.get("fbeta_beta", 2.0)
        self.tracker = ExperimentTracker(
            config["experiment_name"], config, self.training["save_dir"]
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=self.training.get("lr_step_size", 2),
            gamma=self.training.get("lr_gamma", 0.5),
        )

    def train_epoch(self, dataloader, epoch_idx):
        self.model.train()
        loss_sum = 0.0
        for step, (images, targets) in enumerate(dataloader, start=1):
            images, targets = images.to(self.device), targets.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.criterion(self.model(images), targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite training loss at epoch {epoch_idx}, step {step}"
                )
            loss.backward()
            if epoch_idx <= 3:
                norms = [
                    p.grad.detach().norm()
                    for p in self.model.parameters()
                    if p.grad is not None
                ]
                grad_norm = torch.stack(norms).norm().item()
                self.tracker.log_step(epoch_idx, step, loss.item(), grad_norm)
            self.optimizer.step()
            loss_sum += loss.item() * len(targets)
        return loss_sum / len(dataloader.dataset)

    def validate(self, dataloader, epoch_idx):
        loss, labels, scores, _ = evaluate(
            self.model, dataloader, self.criterion, self.device
        )
        threshold = select_threshold(labels, scores, self.beta)
        precision, recall, _ = precision_recall_curve(labels, scores)
        metrics = {
            "val_loss": loss,
            "val_average_precision": float(average_precision_score(labels, scores)),
            "val_pr_auc": float(auc(recall, precision)),
            "val_accuracy": float(accuracy_score(labels, scores >= threshold)),
            "val_fbeta": float(
                fbeta_score(
                    labels, scores >= threshold, beta=self.beta, zero_division=0
                )
            ),
            "threshold": threshold,
        }
        return metrics, labels, scores

    def save_checkpoint(self, epoch, metrics, majority_class):
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "config": self.config,
                "metrics": metrics,
                "majority_class": majority_class,
            },
            self.tracker.run_dir / "best_model.pt",
        )

    def fit(self, train_loader, val_loader):
        best_ap = -1.0
        ds = train_loader.dataset
        with h5py.File(ds.y_path, "r") as source:
            labels = source["y"][:].reshape(-1)[ds.indices]
        majority_class = int(np.bincount(labels).argmax())
        try:
            for epoch in range(1, self.training["epochs"] + 1):
                train_loss = self.train_epoch(train_loader, epoch)
                metrics, labels, scores = self.validate(val_loader, epoch)
                metrics["train_loss"] = train_loss
                metrics["learning_rate"] = self.optimizer.param_groups[0]["lr"]
                self.tracker.log_metrics(epoch, metrics)
                print(f"Epoch {epoch}: {metrics}", flush=True)
                self.scheduler.step()
                if metrics["val_average_precision"] > best_ap:
                    best_ap = metrics["val_average_precision"]
                    self.save_checkpoint(epoch, metrics, majority_class)
                    precision, recall, _ = precision_recall_curve(labels, scores)
                    np.savetxt(
                        self.tracker.run_dir / "validation_pr.csv",
                        np.column_stack((recall, precision)),
                        delimiter=",",
                        header="recall,precision",
                        comments="",
                    )
        finally:
            self.tracker.close()
        print(f"Run artifacts: {self.tracker.run_dir}", flush=True)
