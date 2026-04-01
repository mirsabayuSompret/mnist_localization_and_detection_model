"""
CNN model for digit recognition and training script.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from mnist_loader import load_mnist

MODEL_PATH = "mnist_cnn.pth"


class DigitCNN(nn.Module):
    """A simple CNN for recognizing handwritten digits (0-9)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10),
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

    model = DigitCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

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

        print(
            f"Epoch {epoch}/{epochs} - "
            f"Loss: {train_loss:.4f} - "
            f"Train Acc: {train_acc:.2f}% - "
            f"Test Acc: {test_acc:.2f}%"
        )

    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")
    print(f"Final test accuracy: {test_acc:.2f}%")
    return model


if __name__ == "__main__":
    train_model()
