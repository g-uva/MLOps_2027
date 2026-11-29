import torch
import numpy as np

###############
# 1.1
###############

# Create a tensor from a list
x = torch.Tensor([[1, 2], [3, 4]])

# Create a tensor with random values (Standard Normal Distribution)
x = torch.randn((2, 3))

# Create a tensor of ones or zeros
x = torch.ones((2, 3))
x = torch.zeros((2, 3))

# Inspect shape (Size)
print(x.shape) # Output: torch.Size([2, 3])

###############
# 1.2
###############

np_array = np.array([[1, 2], [3, 4]])

# Numpy -> Tensor
tensor = torch.from_numpy(np_array)

# Tensor -> Numpy
back_to_numpy = tensor.numpy()


###############
# 1.4
###############
# import torch

# --- Creation ---
# Create a tensor from a list
x = torch.tensor([[1, 2], [3, 4]])
# Output: tensor([[1, 2], [3, 4]])

# Create specific shapes
zeros = torch.zeros(2, 3)  # 2x3 matrix of zeros
ones = torch.ones(2, 3)    # 2x3 matrix of ones
rand = torch.randn(2, 3)   # 2x3 matrix of random numbers

# --- Shape Inspection ---
# Get dimensions
print(x.shape)
# Output: torch.Size([2, 2])

# Get total number of elements
print(x.numel())
# Output: 4


x = torch.zeros(2, 3) # Shape: (2, 3)

# --- View (Reshape) ---
# Flatten to a vector of size 6
flat = x.view(6)
# Output Shape: torch.Size([6])

# Change to 3x2
reshaped = x.view(3, 2)
# Output Shape: torch.Size([3, 2])

# --- Squeeze / Unsqueeze ---
# Crucial for adding/removing batch dimensions in MLOps pipelines

# Unsqueeze: Add a dimension at index 0 (e.g., creating a batch of 1)
batch = x.unsqueeze(0)
# Output Shape: torch.Size([1, 2, 3])

# Squeeze: Remove all dimensions of size 1
squeezed = batch.squeeze()
# Output Shape: torch.Size([2, 3])


a = torch.tensor([[1, 2], [3, 4]])
b = torch.tensor([[1, 0], [0, 1]]) # Identity matrix

# --- Linear Algebra ---
# Matrix Multiplication
c = a @ b 
# Output: tensor([[1, 2], [3, 4]])

# Transpose (swap dimensions 0 and 1)
t = a.t()
# Output: tensor([[1, 3], [2, 4]])

# --- Element-wise Operations ---
# Multiplication
d = a * 2
# Output: tensor([[2, 4], [6, 8]])

# --- Aggregation ---
# Sum all elements
total = a.sum()
# Output: tensor(10)

# Get the raw Python number from a single-value tensor
val = total.item()
# Output: 10




###############
# 3
###############
# import torch

x = torch.arange(3, dtype=torch.float32, requires_grad=True) # x = [0, 1, 2]

a = x + 2
b = a ** 2
c = b + 3
y = c.mean()

print("Y", y)
# Output: Y tensor(12.6667, grad_fn=<MeanBackward0>)


###############
y.backward()

print(x.grad)
# Output: tensor([1.3333, 2.0000, 2.6667])


###############
# 3.3
###############
# Check availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Move a tensor to the GPU
x = torch.randn((3, 3))
x_gpu = x.to(device) 

# Operations on x_gpu happen on the graphics card!


# Check availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Directly create a tensor on GPU
x_gpu = torch.randn((3, 3), device=device)

# Operations on x_gpu happen on the graphics card!



##############
# 3.4.1
##############
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# --- 1. Data Generation (Synthetic) ---
# Create two distinct clusters of data for binary classification
torch.manual_seed(42) # For reproducibility
n_samples = 1000
# Cluster 0 centered at (-1, -1)
class_0 = torch.randn(n_samples // 2, 2) + torch.tensor([-1.0, -1.0])
# Cluster 1 centered at (1, 1)
class_1 = torch.randn(n_samples // 2, 2) + torch.tensor([1.0, 1.0])

# Combine and create labels
X = torch.cat([class_0, class_1], dim=0)
# Labels: 0 for first half, 1 for second half. Shape needs to be (N, 1)
y = torch.cat([torch.zeros(n_samples // 2, 1), torch.ones(n_samples // 2, 1)], dim=0)

# --- 2. Model Definition ---
class SimpleNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Input layer (2 features) -> Hidden layer (5 neurons)
        self.layer1 = nn.Linear(2, 5)
        # Activation function
        self.relu = nn.ReLU()
        # Hidden layer (5 neurons) -> Output layer (1 neuron for binary class)
        self.layer2 = nn.Linear(5, 1)
        # Sigmoid to squash output between 0 and 1 (probability)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        x = self.sigmoid(x)
        return x

model = SimpleNN()

# --- 3. Loss and Optimizer ---
# Binary Cross Entropy Loss used for binary classification
criterion = nn.BCELoss()
# Stochastic Gradient Descent with learning rate 0.1
optimizer = optim.SGD(model.parameters(), lr=0.1)

# --- 4. Training Loop ---
epochs = 100
for epoch in range(epochs):
    # 1. Forward pass: Compute predicted y by passing x to the model
    y_pred = model(X)

    # 2. Compute loss
    loss = criterion(y_pred, y)

    # 3. Zero gradients, perform a backward pass, and update the weights.
    optimizer.zero_grad() # Clear previous gradients
    loss.backward()       # Calculate gradients (backpropagation)
    optimizer.step()      # Update weights based on gradients

    # Print progress every 10 epochs
    if (epoch + 1) % 10 == 0:
        # Convert predicted probabilities to 0 or 1 predictions
        predictions = (y_pred > 0.5).float()
        accuracy = (predictions == y).float().mean()
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}, Accuracy: {accuracy.item():.4f}')