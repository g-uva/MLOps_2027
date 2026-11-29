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
# print(f"concatenated -> {X}")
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

def plot_figure(plt, X):
     plt.scatter(X[:, 0], X[:, 1], c=y.squeeze(), cmap="viridis", s=10)
     plt.xlabel("Feature 01")
     plt.ylabel("Feature 02")
     plt.savefig("synthetic_data.png", dpi=200, bbox_inches="tight")
     plt.close()

model = SimpleNN()

# --- 3. Loss and Optimizer ---
# Binary Cross Entropy Loss used for binary classification
criterion = nn.BCELoss()
# Stochastic Gradient Descent with learning rate 0.1
optimizer = optim.SGD(model.parameters(), lr=0.1)

# --- 4. Training Loop ---
epochs = 150
for epoch in range(epochs):
    # 1. Forward pass: Compute predicted y by passing x to the model
    y_pred = model(X)

    # 2. Compute loss
    loss = criterion(y_pred, y)

    # 3. Zero gradients, perform a backward pass, and update the weights.
    optimizer.zero_grad() # Clear previous gradients
    loss.backward()       # Calculate gradients (backpropagation)
    optimizer.step()      # Update weights based on gradients

    # Print progress every 10 epochs or last epoch
    if (epoch + 1) % 10 == 0 || epoch == epochs:
        # Convert predicted probabilities to 0 or 1 predictions
        predictions = (y_pred > 0.5).float()
        accuracy = (predictions == y).float().mean()
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}, Accuracy: {accuracy.item():.4f}')
        
# Plotting; comment-out if not needed
# plot_figure(plt, X)

# If we want to run it directly in the GPU.
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = SimpleNN().to(device)
# X, y = X.to(device), y.to(device)
# y_pred = model(X)
