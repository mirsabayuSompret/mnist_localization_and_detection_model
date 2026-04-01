"""
Handwritten math expression recognizer.

Takes an image containing a handwritten mathematical expression (e.g. "3 + 5"),
segments it into individual characters, classifies digits using the trained CNN,
identifies operators by shape analysis, and evaluates the expression.
"""

import cv2
import numpy as np
import torch
from model import DigitCNN, MODEL_PATH


def load_model(model_path: str = MODEL_PATH) -> DigitCNN:
    """Load the trained CNN model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DigitCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model


def preprocess_image(image_path: str):
    """
    Load and preprocess the input image.
    Returns (binary_clean, binary_original):
        - binary_clean: lines removed, for segmentation/contour detection
        - binary_original: lines removed + repaired strokes, for digit classification
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive threshold to handle varying lighting
    binary = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 4
    )

    # Detect lines
    h_lines = _detect_lines(binary, direction="horizontal")
    v_lines = _detect_lines(binary, direction="vertical")

    # Create cleaned version for segmentation (lines fully removed)
    cleaned = cv2.subtract(binary, h_lines)
    cleaned = cv2.subtract(cleaned, v_lines)
    kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_small, iterations=1)

    # Create repaired version for classification:
    # remove lines, then dilate to reconnect broken strokes, then thin back
    repaired = cleaned.copy()
    kernel_repair = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    repaired = cv2.dilate(repaired, kernel_repair, iterations=1)
    repaired = cv2.erode(repaired, kernel_repair, iterations=1)

    return cleaned, repaired


def _detect_lines(binary: np.ndarray, direction: str = "horizontal") -> np.ndarray:
    """Detect long straight lines (including dashed/dotted) in a binary image."""
    h, w = binary.shape

    if direction == "horizontal":
        line_length = max(w // 15, 20)
        detection_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (line_length, 1))
        # Fill gaps in dashed lines by dilating horizontally first
        gap_fill_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1))
    else:
        line_length = max(h // 15, 20)
        detection_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, line_length))
        # Fill gaps in dashed/dotted lines by dilating vertically first
        gap_fill_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7))

    # Dilate in line direction to fill gaps between dashes/dots
    bridged = cv2.dilate(binary, gap_fill_kernel, iterations=2)

    # Detect solid lines on the bridged image
    lines = cv2.morphologyEx(bridged, cv2.MORPH_OPEN, detection_kernel, iterations=1)

    # Dilate back to original thickness to ensure full coverage
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    lines = cv2.dilate(lines, dilate_kernel, iterations=1)

    return lines


def segment_characters(binary_image: np.ndarray):
    """
    Find and sort character bounding boxes from left to right.
    Returns list of (x, y, w, h) tuples.
    """
    contours, _ = cv2.findContours(
        binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return []

    img_h, img_w = binary_image.shape
    min_size = max(img_h, img_w) * 0.02   # filter tiny noise
    max_w = img_w * 0.8
    max_h = img_h * 0.8
    max_area_ratio = 0.15  # single char shouldn't exceed 15% of image area
    img_area = img_h * img_w

    candidates = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / h if h > 0 else 0
        box_area = w * h
        # Reject: too small, too large, extreme aspect ratios, or huge relative area
        if (w >= min_size and h >= min_size
                and w < max_w and h < max_h
                and 0.2 <= aspect_ratio <= 5.0
                and box_area / img_area <= max_area_ratio):
            candidates.append((x, y, w, h))

    if not candidates:
        return []

    # Keep only boxes that belong to the dominant character-size cluster.
    # Use the median box height as reference and discard outliers.
    candidates = _filter_dominant_cluster(candidates)

    # Merge vertically overlapping boxes that might be parts of the same character
    candidates = _merge_overlapping_boxes(candidates)

    # Sort left to right
    candidates.sort(key=lambda b: b[0])
    return candidates


def _filter_dominant_cluster(boxes):
    """
    Keep only bounding boxes whose height is within 3x of the median height.
    This removes background blobs that are much larger or smaller than the
    actual handwritten characters.
    """
    if len(boxes) <= 1:
        return boxes

    heights = sorted(b[3] for b in boxes)
    median_h = heights[len(heights) // 2]

    # Accept boxes whose height is between 1/3 and 3x the median height
    lo, hi = median_h / 3.0, median_h * 3.0
    filtered = [b for b in boxes if lo <= b[3] <= hi]
    return filtered if filtered else boxes


def _merge_overlapping_boxes(boxes, overlap_threshold=0.5):
    """Merge bounding boxes that overlap significantly on the x-axis."""
    if not boxes:
        return boxes

    boxes = sorted(boxes, key=lambda b: b[0])
    merged = [boxes[0]]

    for x, y, w, h in boxes[1:]:
        mx, my, mw, mh = merged[-1]
        # Check horizontal overlap
        overlap_start = max(mx, x)
        overlap_end = min(mx + mw, x + w)
        overlap = max(0, overlap_end - overlap_start)

        if overlap > min(mw, w) * overlap_threshold:
            # Merge
            new_x = min(mx, x)
            new_y = min(my, y)
            new_x2 = max(mx + mw, x + w)
            new_y2 = max(my + mh, y + h)
            merged[-1] = (new_x, new_y, new_x2 - new_x, new_y2 - new_y)
        else:
            merged.append((x, y, w, h))

    return merged


def classify_operator(roi: np.ndarray) -> str:
    """
    Classify a region as a mathematical operator using shape heuristics.
    Operators supported: +, -, *, /
    Returns the operator string or None if not recognized as an operator.
    """
    h, w = roi.shape
    area = h * w
    white_pixels = cv2.countNonZero(roi)
    fill_ratio = white_pixels / area if area > 0 else 0
    aspect_ratio = w / h if h > 0 else 1

    # Minus sign: very wide and short
    if aspect_ratio > 2.0:
        return "-"

    # Plus sign: check for cross pattern (horizontal + vertical strokes)
    if 0.5 < aspect_ratio < 2.0:
        mid_h = h // 2
        mid_w = w // 2
        band_h = max(h // 4, 3)
        band_w = max(w // 4, 3)
        h_band = roi[max(0, mid_h - band_h):min(h, mid_h + band_h), :]
        v_band = roi[:, max(0, mid_w - band_w):min(w, mid_w + band_w)]
        h_fill = cv2.countNonZero(h_band) / max(h_band.size, 1)
        v_fill = cv2.countNonZero(v_band) / max(v_band.size, 1)
        if h_fill > 0.12 and v_fill > 0.12 and fill_ratio < 0.20:
            return "+"

    # Multiply (×): diagonal cross pattern
    if 0.5 < aspect_ratio < 2.0 and 0.05 < fill_ratio < 0.35:
        mask_diag1 = np.zeros_like(roi)
        mask_diag2 = np.zeros_like(roi)
        thickness = max(min(w, h) // 5, 2)
        cv2.line(mask_diag1, (0, 0), (w - 1, h - 1), 255, thickness)
        cv2.line(mask_diag2, (w - 1, 0), (0, h - 1), 255, thickness)
        d1 = cv2.countNonZero(cv2.bitwise_and(roi, mask_diag1))
        d2 = cv2.countNonZero(cv2.bitwise_and(roi, mask_diag2))
        if d1 > white_pixels * 0.25 and d2 > white_pixels * 0.25:
            return "*"

    # Division sign / : diagonal line — only if very sparse
    if fill_ratio < 0.10 and 0.3 < aspect_ratio < 3.0:
        return "/"

    # Minus sign (fallback): wide-ish, very low fill, mostly horizontal stroke
    if aspect_ratio > 1.3 and fill_ratio < 0.15:
        mid_h = h // 2
        band_h = max(h // 4, 2)
        h_band = roi[max(0, mid_h - band_h):min(h, mid_h + band_h), :]
        h_fill = cv2.countNonZero(h_band) / max(h_band.size, 1)
        if h_fill > 0.3:
            return "-"

    return None


def _is_diagonal_line(roi: np.ndarray) -> bool:
    """Check if a region contains a diagonal line (/) rather than a vertical line (1)."""
    h, w = roi.shape
    if h < 4 or w < 4:
        return False

    # Split the region into top and bottom halves
    top_half = roi[: h // 2, :]
    bottom_half = roi[h // 2 :, :]

    # For a "/", the top half content should be right-of-center
    # and the bottom half content should be left-of-center
    top_pixels = np.where(top_half > 0)
    bottom_pixels = np.where(bottom_half > 0)

    if len(top_pixels[1]) == 0 or len(bottom_pixels[1]) == 0:
        return False

    top_mean_x = np.mean(top_pixels[1])
    bottom_mean_x = np.mean(bottom_pixels[1])

    # "/" has top content to the right and bottom content to the left
    x_shift = top_mean_x - bottom_mean_x
    return x_shift > w * 0.15


def extract_and_classify(binary_image: np.ndarray, boxes, model: DigitCNN):
    """
    For each bounding box, extract the ROI, attempt to classify as digit or operator.
    Returns a list of tokens (str): digits as '0'-'9', operators as '+','-','*','/'.
    """
    device = next(model.parameters()).device
    tokens = []
    img_h, img_w = binary_image.shape

    for x, y, w, h in boxes:
        # Add padding
        pad = max(w, h) // 4
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(img_w, x + w + pad)
        y2 = min(img_h, y + h + pad)
        roi = binary_image[y1:y2, x1:x2]

        if roi.size == 0:
            continue

        # Try digit classification first using CNN confidence
        digit, confidence = classify_digit(roi, model, device)

        # Check aspect ratio — very wide+short regions are likely operators
        aspect_ratio = w / h if h > 0 else 1
        # Compute fill ratio on tight bounding box (no padding) for accurate assessment
        tight_roi = binary_image[y:min(img_h, y + h), x:min(img_w, x + w)]
        white_pixels = cv2.countNonZero(tight_roi) if tight_roi.size > 0 else 0
        fill_ratio = white_pixels / tight_roi.size if tight_roi.size > 0 else 0

        is_likely_operator = (
            (aspect_ratio > 2.0)  # very wide = minus
            or (confidence < 0.4 and fill_ratio < 0.12)  # low confidence AND sparse
        )

        # Special check: CNN says "1" but region might be "/" (diagonal line)
        if digit == 1 and fill_ratio < 0.10:
            if _is_diagonal_line(roi):
                tokens.append("/")
                continue

        if is_likely_operator:
            operator = classify_operator(tight_roi)
            if operator is not None:
                tokens.append(operator)
                continue

        tokens.append(str(digit))

    return tokens


def classify_digit(roi: np.ndarray, model: DigitCNN, device):
    """
    Preprocess ROI to 28x28 and classify with the CNN.
    Returns (digit, confidence).
    """
    # Make the ROI square by adding padding
    h, w = roi.shape
    size = max(h, w)
    square = np.zeros((size, size), dtype=np.uint8)
    y_off = (size - h) // 2
    x_off = (size - w) // 2
    square[y_off : y_off + h, x_off : x_off + w] = roi

    # Resize to 20x20 (MNIST digits are centered in 20x20 within 28x28)
    resized = cv2.resize(square, (20, 20), interpolation=cv2.INTER_AREA)

    # Center in 28x28 canvas
    canvas = np.zeros((28, 28), dtype=np.uint8)
    canvas[4:24, 4:24] = resized

    # Convert to tensor
    tensor = torch.from_numpy(canvas).float().unsqueeze(0).unsqueeze(0) / 255.0
    tensor = tensor.to(device)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)
        predicted = output.argmax(1).item()
        confidence = probs[0][predicted].item()
    return predicted, confidence


def tokens_to_expression(tokens: list) -> str:
    """Convert token list to a mathematical expression string."""
    operators = set("+-*/")

    # Remove leading and trailing operators
    while tokens and tokens[0] in operators:
        tokens = tokens[1:]
    while tokens and tokens[-1] in operators:
        tokens = tokens[:-1]

    # Remove consecutive operators (keep the last one)
    cleaned = []
    for token in tokens:
        if token in operators and cleaned and cleaned[-1] in operators:
            cleaned[-1] = token
        else:
            cleaned.append(token)

    # Merge consecutive digit tokens into multi-digit numbers
    expression_parts = []
    current_number = ""

    for token in cleaned:
        if token.isdigit():
            current_number += token
        else:
            if current_number:
                expression_parts.append(current_number)
                current_number = ""
            expression_parts.append(token)

    if current_number:
        expression_parts.append(current_number)

    return " ".join(expression_parts)


def evaluate_expression(expression: str):
    """
    Safely evaluate a mathematical expression containing only
    digits and the operators +, -, *, /.
    """
    # Validate expression contains only safe characters
    allowed = set("0123456789+-*/(). ")
    if not all(c in allowed for c in expression):
        raise ValueError(f"Expression contains invalid characters: {expression}")

    # Remove spaces for evaluation
    expr = expression.replace(" ", "")
    if not expr:
        raise ValueError("Empty expression")

    # Use Python's AST to safely evaluate
    import ast

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"Invalid expression syntax: {expression}") from e

    # Verify only allowed node types
    for node in ast.walk(tree):
        if isinstance(
            node,
            (
                ast.Expression,
                ast.BinOp,
                ast.UnaryOp,
                ast.Constant,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.USub,
                ast.UAdd,
            ),
        ):
            continue
        # For older Python compatibility
        if isinstance(node, ast.Num):
            continue
        raise ValueError(f"Unsafe expression node: {type(node).__name__}")

    result = eval(compile(tree, "<expression>", "eval"))  # noqa: S307
    return result


def recognize_math_expression(image_path: str, model_path: str = MODEL_PATH) -> dict:
    """
    Main function: given an image of a handwritten math expression,
    recognize it and compute the result.

    Returns dict with keys: 'tokens', 'expression', 'result', 'boxes',
    'annotated_image', 'pipeline_steps'
    """
    print(f"Loading model from {model_path}...")
    model = load_model(model_path)

    print(f"Processing image: {image_path}")

    # --- Step 1: Background Subtraction ---
    # Capture the raw thresholded binary (background removed) before line cleanup.
    original_bgr = cv2.imread(image_path)
    if original_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    gray_raw = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
    blurred_raw = cv2.GaussianBlur(gray_raw, (5, 5), 0)
    bg_subtracted = cv2.adaptiveThreshold(
        blurred_raw, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 4
    )

    binary_clean, binary_repaired = preprocess_image(image_path)

    print("Segmenting characters...")
    boxes = segment_characters(binary_clean)
    print(f"Found {len(boxes)} character regions")

    if not boxes:
        raise ValueError("No characters found in the image")

    print("Classifying characters...")
    tokens = extract_and_classify(binary_repaired, boxes, model)
    print(f"Recognized tokens: {tokens}")

    expression = tokens_to_expression(tokens)
    print(f"Expression: {expression}")

    if not expression.strip():
        result = None
        print("Warning: No valid expression could be formed from recognized tokens")
    else:
        result = evaluate_expression(expression)
        print(f"Result: {result}")

    # Create annotated image with bounding boxes and labels
    original = cv2.imread(image_path)
    annotated = draw_annotations(original, boxes, tokens, expression, result)

    # --- Step 3: Localization — binary + plain bounding boxes (no labels) ---
    img_h, img_w = binary_clean.shape
    font_scale = max(0.5, min(img_h, img_w) / 300)
    box_thickness = max(1, int(font_scale * 1.5))

    loc_img = cv2.cvtColor(binary_clean.copy(), cv2.COLOR_GRAY2BGR)
    for (x, y, w, h) in boxes:
        cv2.rectangle(loc_img, (x, y), (x + w, y + h), (0, 255, 255), box_thickness)

    # --- Step 4: Detection — binary + boxes colored & labeled by type ---
    det_img = cv2.cvtColor(binary_clean.copy(), cv2.COLOR_GRAY2BGR)
    for (x, y, w, h), token in zip(boxes, tokens):
        is_op = token in "+-*/"
        color = (0, 140, 255) if is_op else (0, 200, 0)
        cv2.rectangle(det_img, (x, y), (x + w, y + h), color, box_thickness)
        (tw, th), baseline = cv2.getTextSize(
            token, cv2.FONT_HERSHEY_SIMPLEX, font_scale, box_thickness
        )
        label_y = max(th + 4, y - 6)
        cv2.rectangle(
            det_img,
            (x, label_y - th - 4),
            (x + tw + 4, label_y + baseline),
            (0, 0, 0),
            cv2.FILLED,
        )
        cv2.putText(
            det_img, token, (x + 2, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, box_thickness,
        )

    pipeline_steps = [
        ("Background Subtraction", bg_subtracted, "gray"),
        ("Segmentation", binary_clean, "gray"),
        ("Localization", loc_img, "color"),
        ("Detection", det_img, "color"),
        ("Recognition", annotated, "color"),
    ]

    return {
        "tokens": tokens,
        "expression": expression,
        "result": result,
        "boxes": boxes,
        "annotated_image": annotated,
        "pipeline_steps": pipeline_steps,
    }


def draw_annotations(image: np.ndarray, boxes, tokens, expression: str, result) -> np.ndarray:
    """
    Draw bounding boxes and recognized labels on the original image.
    Returns the annotated image.
    """
    annotated = image.copy()
    img_h, img_w = annotated.shape[:2]

    # Colors (BGR)
    digit_color = (0, 200, 0)      # green for digits
    operator_color = (0, 140, 255)  # orange for operators
    text_bg_color = (0, 0, 0)      # black background for text

    # Scale font relative to image size
    font_scale = max(0.5, min(img_h, img_w) / 300)
    thickness = max(1, int(font_scale * 1.5))
    box_thickness = max(1, int(font_scale * 1.5))

    for (x, y, w, h), token in zip(boxes, tokens):
        is_operator = token in "+-*/"
        color = operator_color if is_operator else digit_color

        # Draw bounding box
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, box_thickness)

        # Draw label above the box
        label = token
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        label_y = max(th + 4, y - 6)
        label_x = x

        # Draw text background
        cv2.rectangle(
            annotated,
            (label_x, label_y - th - 4),
            (label_x + tw + 4, label_y + baseline),
            text_bg_color,
            cv2.FILLED,
        )
        # Draw text
        cv2.putText(
            annotated, label, (label_x + 2, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness,
        )

    # Draw expression and result at the bottom
    result_text = f"{expression} = {result}"
    (tw, th), baseline = cv2.getTextSize(result_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 1.2, thickness + 1)
    result_y = img_h - 10
    cv2.rectangle(
        annotated,
        (5, result_y - th - 8),
        (tw + 15, result_y + baseline + 4),
        text_bg_color,
        cv2.FILLED,
    )
    cv2.putText(
        annotated, result_text, (10, result_y),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale * 1.2, (255, 255, 255), thickness + 1,
    )

    return annotated


def build_pipeline_image(pipeline_steps: list, output_path: str) -> None:
    """
    Create and save a figure showing every processing step side-by-side.

    pipeline_steps: list of (title, image, mode) where mode is "gray" or "color".
    """
    import matplotlib.pyplot as plt

    n = len(pipeline_steps)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    fig.suptitle("Processing Pipeline", fontsize=16, fontweight="bold", y=1.02)

    for ax, (title, img, mode) in zip(axes, pipeline_steps):
        if mode == "gray":
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Pipeline image saved to: {output_path}")
