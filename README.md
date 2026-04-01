# MNIST Handwritten Math Expression Recognizer

Recognizes handwritten mathematical expressions from images and computes the result. The model is trained using the MNIST dataset for digit recognition (0-9), and uses shape-based heuristics for operator detection (+, -, *, /).

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Train the model

```bash
python main.py train --epochs 10
```

This trains a CNN on the MNIST dataset in `dataset/` and saves the model to `mnist_cnn.pth`.

### 2. Recognize a math expression from an image

```bash
python main.py recognize <image_path>
# With visualization:
python main.py recognize <image_path> --show
```

The image should contain a handwritten math expression (e.g., "3 + 5") with dark writing on a light background.

### 3. Test on MNIST samples

```bash
python main.py test --index 42
python main.py test --image digit.png
```

### 4. Create sample expression images for testing

```bash
python main.py create-sample "3+5"
python main.py create-sample "7-2" -o output.png --show
```

## Project Structure

| File | Description |
|------|-------------|
| `main.py` | CLI entry point with train/recognize/test/create-sample commands |
| `model.py` | CNN architecture (`DigitCNN`) and training loop |
| `recognizer.py` | Image preprocessing, character segmentation, operator detection, and expression evaluation |
| `mnist_loader.py` | Raw IDX binary file loader for the MNIST dataset |
| `requirements.txt` | Python dependencies |
| `dataset/` | MNIST dataset files (IDX format) |

## Supported Operations

- Addition: `3 + 5` → `8`
- Subtraction: `7 - 2` → `5`
- Multiplication: `8 * 4` → `32`
- Division: `9 / 3` → `3.0`
- Multi-digit numbers: `12 + 34` → `46`
