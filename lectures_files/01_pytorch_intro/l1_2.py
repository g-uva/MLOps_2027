from pathlib import Path
from typing import Callable, Optional, Tuple
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

class PCAMDataset(Dataset):
    """
    PatchCamelyon (PCAM) Dataset reader for H5 format.
    """
    def __init__(self, x_path: str, y_path: str, transform: Optional[Callable] = None):
        self.x_path = Path(x_path)
        self.y_path = Path(y_path)
        self.transform = transform

        # MLOps Check: Verify files exist before crashing later
        if not self.x_path.exists() or not self.y_path.exists():
            raise FileNotFoundError(
                f"PCAM files not found at {self.x_path} or {self.y_path}"
            )

        # Open in read mode (lazy loading with H5)
        self.x_data = h5py.File(self.x_path, "r")["x"]
        self.y_data = h5py.File(self.y_path, "r")["y"]

    def __len__(self) -> int:
        return len(self.x_data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Read specific index
        image = self.x_data[idx]
        label = self.y_data[idx][0]

        # Ensure uint8 for PIL compatibility
        image = image.astype(np.uint8)

        if self.transform:
            image = self.transform(image)

        # CrossEntropyLoss requires Long (int64)
        return image, torch.tensor(label, dtype=torch.long).squeeze()

from torch.utils.data import DataLoader
from torchvision import transforms
from .pcam import PCAMDataset

def get_dataloaders(config: Dict) -> Tuple[DataLoader, DataLoader]:
    data_cfg = config["data"]
    base_path = Path(data_cfg["data_path"])

    # Define the preprocessing pipeline
    # 1. Convert raw data to PIL Image
    # 2. Convert to Tensor (scales to 0-1)
    # 3. Normalize to range [-1, 1] using mean=0.5, std=0.5
    base_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    # Initialize Datasets
    train_ds = PCAMDataset(
        str(base_path / "camelyonpatch_level_2_split_train_x.h5"), 
        str(base_path / "camelyonpatch_level_2_split_train_y.h5"), 
        transform=base_transform
    )
    val_ds = PCAMDataset(
        str(base_path / "camelyonpatch_level_2_split_valid_x.h5"), 
        str(base_path / "camelyonpatch_level_2_split_valid_y.h5"), 
        transform=base_transform
    )

    # Create Loaders
    train_loader = DataLoader(
        train_ds, batch_size=data_cfg["batch_size"], 
        shuffle=True, num_workers=data_cfg["num_workers"]
    )
    val_loader = DataLoader(
        val_ds, batch_size=data_cfg["batch_size"], 
        shuffle=False, num_workers=data_cfg["num_workers"]
    )

    return train_loader, val_loader


#############

# SGD with Momentum
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# AdamW (developed at UvA) - industry standard
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)


############

def train_epoch(model, dataloader, optimizer, criterion, device):
    """
    Runs one epoch of training.
    """
    model.train() # Enable dropout/batchnorm layers
    running_loss = 0.0
    
    for inputs, labels in dataloader:
        # 1. Move data to GPU
        inputs = inputs.to(device)
        labels = labels.to(device)

        # 2. Reset gradients
        optimizer.zero_grad()
        
        # 3. Forward pass
        outputs = model(inputs)

        # 4. Compute loss
        loss = criterion(outputs, labels)
        
        # 5. Backpropagation
        loss.backward()
        
        # 6. Optimization step
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(dataloader)
    return avg_loss


######

def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    grad_norms = []

    for inputs, labels in dataloader:
        # Here be training logic
        # ...

        # Calculate Total Gradient Norm ---
        total_norm = 0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2) # L2 Norm
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        grad_norms.append(total_norm)

        # Gradient Clipping (Optional but recommended for high variance)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # optimizer.step()
    
    return grad_norms


################

def validate_epoch(model, dataloader, criterion, device):
    """
    Computes loss and accuracy on the validation set.
    """
    model.eval() # 1. Set to evaluation mode
    val_loss = 0.0
    correct_preds = 0
    total_preds = 0
    
    # 2. Disable gradient calculation
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            # Forward pass only
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            val_loss += loss.item()
            
            # Calculate simple accuracy
            # get class with highest probability
            _, predicted = torch.max(outputs.data, 1) 
            total_preds += labels.size(0)
            correct_preds += (predicted == labels).sum().item()

    avg_loss = val_loss / len(dataloader)
    accuracy = correct_preds / total_preds
    
    return avg_loss, accuracy

##########

import h5py

# Open the file in read-only mode to check structure
with h5py.File('camelyonpatch_level_2_split_train_x.h5', 'r') as f:
    print(f"Keys in file: {list(f.keys())}")
    dataset = f['x']
    print(f"Dataset Shape: {dataset.shape}") # (262144, 96, 96, 3)
    print(f"Data Type: {dataset.dtype}")     # uint8