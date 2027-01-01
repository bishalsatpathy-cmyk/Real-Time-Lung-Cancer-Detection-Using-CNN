"""
Real-Time Lung Cancer Detection Using CNN
Image Pre-Processing Pipeline
Authors: Ankita Meher & Kabita Naik
Rajendra University | 2023-2026
"""

import cv2
import numpy as np
from PIL import Image
import os


IMG_SIZE = 224   # Target dimensions for model input


# ─────────────────────────────────────────────────────────────────────────────
# CORE PRE-PROCESSING STEPS
# ─────────────────────────────────────────────────────────────────────────────

def resize_image(image: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """
    Resize image to a uniform square (size × size) for consistent model input.
    Uses INTER_AREA for downscaling (best quality), INTER_LINEAR for upscaling.
    """
    h, w = image.shape[:2]
    interp = cv2.INTER_AREA if (h > size or w > size) else cv2.INTER_LINEAR
    return cv2.resize(image, (size, size), interpolation=interp)


def remove_noise(image: np.ndarray) -> np.ndarray:
    """
    Gaussian blur to suppress salt-and-pepper / scanner noise.
    Kernel (5,5) with σ=0 lets OpenCV auto-compute sigma from kernel size.
    """
    return cv2.GaussianBlur(image, (5, 5), 0)


def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """
    CLAHE (Contrast Limited Adaptive Histogram Equalization) to highlight
    nodule structures against the lung background — superior to global HE
    because it avoids over-amplifying homogeneous regions.

    Works on the L-channel of LAB color space to preserve hue/saturation.
    """
    if len(image.shape) == 2:
        # Grayscale
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)

    # Color image: apply only on Lightness channel
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    lab_eq = cv2.merge([l_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Scale pixel values to [0, 1] range (float32).
    Speeds up CNN convergence and stabilises gradient flow.
    """
    return image.astype(np.float32) / 255.0


def segment_lung(image: np.ndarray) -> np.ndarray:
    """
    Optional: crude lung region segmentation via Otsu thresholding.
    Masks out non-lung tissue to focus the model's attention.
    Returns the masked BGR image (background zeroed out).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blurred, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
    mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)

    if len(image.shape) == 3:
        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        return cv2.bitwise_and(image, mask_3ch)
    return cv2.bitwise_and(image, mask)


# ─────────────────────────────────────────────────────────────────────────────
# FULL PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_image(image_input, size: int = IMG_SIZE,
                     segment: bool = False) -> np.ndarray:
    """
    End-to-end preprocessing pipeline:
        Load → Resize → Noise Removal → Contrast Enhancement
        → (optional Segmentation) → Normalize → Expand dims for model

    Args:
        image_input : str (file path) | np.ndarray | PIL.Image
        size        : target square dimension
        segment     : apply lung segmentation mask

    Returns:
        np.ndarray of shape (1, size, size, 3) ready for model.predict()
    """
    # ── 1. Load ──────────────────────────────
    if isinstance(image_input, str):
        img = cv2.imread(image_input)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_input}")
    elif isinstance(image_input, Image.Image):
        img = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
    elif isinstance(image_input, np.ndarray):
        img = image_input.copy()
    else:
        raise TypeError(f"Unsupported image type: {type(image_input)}")

    # Ensure BGR (3-channel)
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    # ── 2. Resize ────────────────────────────
    img = resize_image(img, size)

    # ── 3. Noise Removal ─────────────────────
    img = remove_noise(img)

    # ── 4. Contrast Enhancement ──────────────
    img = enhance_contrast(img)

    # ── 5. Optional Segmentation ─────────────
    if segment:
        img = segment_lung(img)

    # ── 6. Normalize ─────────────────────────
    img = normalize_image(img)

    # ── 7. Expand for batch dim ──────────────
    return np.expand_dims(img, axis=0)          # (1, 224, 224, 3)


def preprocess_for_display(image_input, size: int = IMG_SIZE) -> np.ndarray:
    """
    Same pipeline but returns uint8 BGR (no normalization, no expand_dims).
    Used for visual inspection / saving processed images.
    """
    if isinstance(image_input, str):
        img = cv2.imread(image_input)
    elif isinstance(image_input, Image.Image):
        img = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
    else:
        img = image_input.copy()

    img = resize_image(img, size)
    img = remove_noise(img)
    img = enhance_contrast(img)
    return img


# ─────────────────────────────────────────────────────────────────────────────
# DATASET LOADER (for training)
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset(data_dir: str, size: int = IMG_SIZE,
                 segment: bool = False):
    """
    Load images from a directory with structure:
        data_dir/
            benign/     ← label 0
            malignant/  ← label 1

    Returns:
        X : np.ndarray (N, size, size, 3) float32
        y : np.ndarray (N,) int  {0, 1}
        class_names: list ['benign', 'malignant']
    """
    class_names = ["benign", "malignant"]
    X, y = [], []

    for label, cls in enumerate(class_names):
        cls_dir = os.path.join(data_dir, cls)
        if not os.path.isdir(cls_dir):
            print(f"⚠  Directory not found: {cls_dir}")
            continue

        files = [f for f in os.listdir(cls_dir)
                 if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".dcm"))]
        print(f"   Loading {len(files):>5} images from '{cls}'…")

        for fname in files:
            fpath = os.path.join(cls_dir, fname)
            try:
                arr = preprocess_image(fpath, size=size, segment=segment)
                X.append(arr[0])   # remove batch dim → (H,W,C)
                y.append(label)
            except Exception as e:
                print(f"   ⚠  Skipped {fname}: {e}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    print(f"\n✅ Dataset loaded: {X.shape[0]} images  |  "
          f"Benign={np.sum(y==0)}  Malignant={np.sum(y==1)}")
    return X, y, class_names


if __name__ == "__main__":
    # Quick smoke-test with a dummy image
    dummy = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
    out = preprocess_image(dummy)
    print(f"Output shape : {out.shape}")   # (1, 224, 224, 3)
    print(f"Value range  : [{out.min():.3f}, {out.max():.3f}]")
    print("✅ Preprocessing pipeline OK")
