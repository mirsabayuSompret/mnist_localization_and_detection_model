"""
MNIST Handwritten Math Expression Recognizer
=============================================

Usage:
    1. Train the model:
        python main.py train [--epochs N]

    2. Recognize a math expression from an image:
        python main.py recognize <image_path>

    3. Test with a sample digit from the MNIST test set:
        python main.py test [--index N]

Examples:
    python main.py train --epochs 10
    python main.py recognize expression.png
    python main.py test --index 42
"""

import argparse
import sys
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt


def cmd_train(args):
    """Train the CNN model on MNIST."""
    from model import train_model

    train_model(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)


def cmd_recognize(args):
    """Recognize a handwritten math expression from an image."""
    from recognizer import recognize_math_expression, build_pipeline_image

    if not os.path.exists(args.image):
        print(f"Error: Image file not found: {args.image}")
        sys.exit(1)

    from model import MODEL_PATH

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        print("Please train the model first: python main.py train")
        sys.exit(1)

    result = recognize_math_expression(args.image)

    print("\n" + "=" * 50)
    print(f"  Recognized expression: {result['expression']}")
    print(f"  Result: {result['result']}")
    print("=" * 50)

    # Save annotated image with bounding boxes and labels
    base, ext = os.path.splitext(args.image)
    output_path = f"{base}_result{ext}"
    cv2.imwrite(output_path, result["annotated_image"])
    print(f"  Annotated image saved to: {output_path}")

    # Save pipeline visualization
    pipeline_path = f"{base}_pipeline.png"
    build_pipeline_image(result["pipeline_steps"], pipeline_path)

    if args.show:
        img_rgb = cv2.cvtColor(result["annotated_image"], cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(10, 4))
        plt.imshow(img_rgb)
        plt.title(f"{result['expression']} = {result['result']}")
        plt.axis("off")
        plt.tight_layout()
        plt.show()


def cmd_test(args):
    """Test the model on a MNIST test sample or predict a single digit image."""
    import torch
    from model import DigitCNN, MODEL_PATH

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        print("Please train the model first: python main.py train")
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DigitCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    if args.image:
        # Predict a single digit image
        from recognizer import preprocess_image, classify_digit

        _, binary = preprocess_image(args.image)
        digit, conf = classify_digit(binary, model, device)
        print(f"Predicted digit: {digit} (confidence: {conf*100:.1f}%)")

        if args.show:
            img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
            plt.figure(figsize=(3, 3))
            plt.imshow(img, cmap="gray")
            plt.title(f"Predicted: {digit}")
            plt.axis("off")
            plt.show()
    else:
        # Test with MNIST test set
        from mnist_loader import load_mnist

        _, _, test_images, test_labels = load_mnist("dataset")

        idx = args.index
        if idx < 0 or idx >= len(test_images):
            print(f"Error: Index must be between 0 and {len(test_images) - 1}")
            sys.exit(1)

        image = test_images[idx]
        label = test_labels[idx]

        tensor = torch.from_numpy(image.copy()).float().unsqueeze(0).unsqueeze(0) / 255.0
        tensor = tensor.to(device)

        with torch.no_grad():
            output = model(tensor)
            probs = torch.softmax(output, dim=1)
            predicted = output.argmax(1).item()
            confidence = probs[0][predicted].item() * 100

        print(f"Test sample index: {idx}")
        print(f"True label: {label}")
        print(f"Predicted:  {predicted} (confidence: {confidence:.1f}%)")
        print(f"{'✓ Correct' if predicted == label else '✗ Wrong'}")

        if args.show:
            plt.figure(figsize=(3, 3))
            plt.imshow(image, cmap="gray")
            plt.title(f"True: {label} | Predicted: {predicted} ({confidence:.1f}%)")
            plt.axis("off")
            plt.show()


def cmd_create_sample(args):
    """Create a sample math expression image for testing."""
    from mnist_loader import load_mnist

    _, _, test_images, test_labels = load_mnist("dataset")

    # Find specific digits from the test set
    expression = args.expression  # e.g., "3+5"
    parts = []
    for char in expression:
        if char.isdigit():
            digit = int(char)
            # Find an instance of this digit in the test set
            indices = np.where(test_labels == digit)[0]
            if len(indices) == 0:
                print(f"Error: Cannot find digit {digit} in test set")
                sys.exit(1)
            img = test_images[indices[0]]
            parts.append(("digit", img))
        elif char in "+-*/":
            # Create operator image with thick strokes
            op_img = np.zeros((28, 28), dtype=np.uint8)
            if char == "+":
                cv2.line(op_img, (4, 14), (24, 14), 255, 3)
                cv2.line(op_img, (14, 4), (14, 24), 255, 3)
            elif char == "-":
                cv2.line(op_img, (4, 14), (24, 14), 255, 3)
            elif char == "*":
                cv2.line(op_img, (6, 6), (22, 22), 255, 3)
                cv2.line(op_img, (22, 6), (6, 22), 255, 3)
            elif char == "/":
                cv2.line(op_img, (22, 4), (6, 24), 255, 3)
            parts.append(("operator", op_img))

    if not parts:
        print("Error: No valid characters in expression")
        sys.exit(1)

    # Stitch images together horizontally with spacing
    spacing = 10
    total_w = sum(28 for _ in parts) + spacing * (len(parts) - 1)
    canvas = np.zeros((28, total_w), dtype=np.uint8)

    x = 0
    for _, img in parts:
        canvas[0:28, x : x + 28] = img
        x += 28 + spacing

    # Scale up for better visibility
    scale = 4
    canvas = cv2.resize(
        canvas, (total_w * scale, 28 * scale), interpolation=cv2.INTER_LINEAR
    )

    output_path = args.output or "sample_expression.png"
    cv2.imwrite(output_path, 255 - canvas)  # Invert: black digits on white background
    print(f"Sample expression image saved to: {output_path}")
    print(f"Expression: {expression}")

    if args.show:
        plt.figure(figsize=(10, 2))
        plt.imshow(255 - canvas, cmap="gray")
        plt.title(f"Expression: {expression}")
        plt.axis("off")
        plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="MNIST Handwritten Math Expression Recognizer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train the CNN model")
    train_parser.add_argument(
        "--epochs", type=int, default=10, help="Number of training epochs (default: 10)"
    )
    train_parser.add_argument(
        "--batch-size", type=int, default=128, help="Batch size (default: 128)"
    )
    train_parser.add_argument(
        "--lr", type=float, default=1e-3, help="Learning rate (default: 0.001)"
    )

    # Recognize command
    rec_parser = subparsers.add_parser(
        "recognize", help="Recognize math expression from image"
    )
    rec_parser.add_argument("image", help="Path to the expression image")
    rec_parser.add_argument(
        "--show", action="store_true", help="Display the image with result"
    )

    # Test command
    test_parser = subparsers.add_parser("test", help="Test model on MNIST sample")
    test_parser.add_argument(
        "--index", type=int, default=0, help="MNIST test set index (default: 0)"
    )
    test_parser.add_argument("--image", help="Path to a single digit image to predict")
    test_parser.add_argument(
        "--show", action="store_true", help="Display the test image"
    )

    # Create sample command
    sample_parser = subparsers.add_parser(
        "create-sample", help="Create a sample expression image for testing"
    )
    sample_parser.add_argument(
        "expression", help="Math expression to create (e.g., '3+5')"
    )
    sample_parser.add_argument("--output", "-o", help="Output image path")
    sample_parser.add_argument(
        "--show", action="store_true", help="Display the created image"
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    commands = {
        "train": cmd_train,
        "recognize": cmd_recognize,
        "test": cmd_test,
        "create-sample": cmd_create_sample,
    }

    commands[args.command](args)

if __name__ == "__main__":
    main()
