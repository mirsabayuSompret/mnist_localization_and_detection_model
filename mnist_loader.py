"""
Load MNIST dataset from raw IDX binary files in the dataset/ folder.
"""

import struct
import numpy as np
from pathlib import Path


def load_idx_images(filepath: str) -> np.ndarray:
    """Load images from an IDX3 file."""
    with open(filepath, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid magic number {magic} for image file")
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(num_images, rows, cols)


def load_idx_labels(filepath: str) -> np.ndarray:
    """Load labels from an IDX1 file."""
    with open(filepath, "rb") as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid magic number {magic} for label file")
        return np.frombuffer(f.read(), dtype=np.uint8)


def load_mnist(dataset_dir: str = "dataset"):
    """Load MNIST train and test sets from the dataset directory."""
    base = Path(dataset_dir)

    train_images = load_idx_images(str(base / "train-images.idx3-ubyte"))
    train_labels = load_idx_labels(str(base / "train-labels.idx1-ubyte"))
    test_images = load_idx_images(str(base / "t10k-images.idx3-ubyte"))
    test_labels = load_idx_labels(str(base / "t10k-labels.idx1-ubyte"))

    return train_images, train_labels, test_images, test_labels
