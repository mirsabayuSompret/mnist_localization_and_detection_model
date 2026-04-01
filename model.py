"""
CNN model for digit recognition and training script.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from mnist_loader import load_mnist

MODEL_PATH = "mnist_cnn_custom.pth"


class DigitCNN(nn.Module):
    """LeNet-5 based CNN for recognizing handwritten digits (0-9).

    Architecture follows LeCun et al. (1998) adapted for 28x28 MNIST input:
      padding=2 on C1 pads the input to 32x32, matching the original design.
    Activations use Tanh as in the original paper; pooling uses AvgPool2d.
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # C1: 1x28x28 → 6x28x28  (padding=2 simulates 32x32 input)
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.Tanh(),
            # S2: 6x28x28 → 6x14x14
            nn.AvgPool2d(kernel_size=2, stride=2),
            # C3: 6x14x14 → 16x10x10
            nn.Conv2d(6, 16, kernel_size=5),
            nn.Tanh(),
            # S4: 16x10x10 → 16x5x5
            nn.AvgPool2d(kernel_size=2, stride=2),
            # C5: 16x5x5 → 120x1x1  (acts as a fully-connected conv layer)
            nn.Conv2d(16, 120, kernel_size=5),
            nn.Tanh(),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),           # 120x1x1 → 120
            nn.Linear(120, 84),    # F6
            nn.Tanh(),
            nn.Linear(84, 10),     # Output: logits for digits 0–9
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class DigitCNN2(nn.Module):
    """Custom CNN for recognizing handwritten digits (0-9).

    Architecture:
      - 3 convolutional layers: kernel=3, stride=1, padding=1 (preserves spatial dims)
      - ReLU activations throughout
      - MaxPool2d (kernel=2, stride=2) after each conv layer
      - Spatial flow: 1x28x28 → 32x14x14 → 64x7x7 → 128x3x3 → flatten (1152)
      - FC1: 1152 → 256, ReLU, Dropout(0.5)
      - FC2: 256 → 128, ReLU
      - Output: 128 → 10, Softmax
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 1x28x28 → 32x28x28 → 32x14x14
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: 32x14x14 → 64x14x14 → 64x7x7
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: 64x7x7 → 128x7x7 → 128x3x3
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),               # 128x3x3 → 1152
            nn.Linear(1152, 256),       # FC1
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(256, 128),        # FC2
            nn.ReLU(),
            nn.Linear(128, 10),         # Output
            nn.ReLU(),              # Note: CrossEntropyLoss expects raw logits, so we won't apply softmax here.
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def prepare_data(images: np.ndarray, labels: np.ndarray):
    """Convert numpy arrays to a DataLoader."""
    x = torch.from_numpy(images.copy()).float().unsqueeze(1) / 255.0
    y = torch.from_numpy(labels.copy()).long()
    return TensorDataset(x, y)


def plot_training_history(history: dict, save_path: str = "training_history.png"):
    """Plot and save training loss and accuracy curves."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss")
    ax1.set_title("Training Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(epochs, history["train_acc"], "b-o", label="Train Acc")
    ax2.plot(epochs, history["test_acc"], "r-o", label="Test Acc")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True)

    fig.suptitle("Model Training History", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Training history plot saved to: {save_path}")


def plot_confusion_matrix(model: nn.Module, test_loader: DataLoader,
                          device: torch.device, save_path: str = "confusion_matrix.png"):
    """Evaluate the model on test_loader and save a confusion matrix heatmap."""
    num_classes = 10
    cm = np.zeros((num_classes, num_classes), dtype=int)

    model.eval()
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            outputs = model(batch_x)
            predicted = outputs.argmax(1)
            for true, pred in zip(batch_y.cpu().numpy(), predicted.cpu().numpy()):
                cm[true][pred] += 1

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(range(num_classes))
    ax.set_yticklabels(range(num_classes))
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix (Test Set)", fontsize=14)

    thresh = cm.max() / 2.0
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Confusion matrix plot saved to: {save_path}")


def train_model(epochs: int = 10, batch_size: int = 128, lr: float = 1e-3):
    """Train the CNN on the MNIST dataset and save the model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading MNIST dataset...")
    train_images, train_labels, test_images, test_labels = load_mnist("dataset")

    train_ds = prepare_data(train_images, train_labels)
    test_ds = prepare_data(test_images, test_labels)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = DigitCNN2().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "train_acc": [], "test_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * batch_x.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(batch_y).sum().item()
            total += batch_y.size(0)

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total

        # Evaluate on test set
        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                _, predicted = outputs.max(1)
                test_correct += predicted.eq(batch_y).sum().item()
                test_total += batch_y.size(0)
        test_acc = 100.0 * test_correct / test_total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)

        print(
            f"Epoch {epoch}/{epochs} - "
            f"Loss: {train_loss:.4f} - "
            f"Train Acc: {train_acc:.2f}% - "
            f"Test Acc: {test_acc:.2f}%"
        )

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Final test accuracy: {test_acc:.2f}%")

    plot_training_history(history)
    plot_confusion_matrix(model, test_loader, device)

    return model


if __name__ == "__main__":
    train_model()
