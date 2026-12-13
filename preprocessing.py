"""Stage A: Image Loading and Preprocessing."""

from pathlib import Path
import cv2
import numpy as np


def load_image(image_path: str | Path) -> np.ndarray:
    """Load a BGR image from disk and validate that it is a non-empty 3-channel image."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Input image not found at: {path.resolve()}")
    if not path.is_file():
        raise ValueError(f"Input path is not a file: {path.resolve()}")

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(
            f"Failed to decode image (unsupported format or corrupted file): {path.resolve()}"
        )
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Expected a 3-channel BGR image, got shape {image.shape}."
        )
    return image


def resize_if_needed(
    image: np.ndarray, max_dim: int = 1024
) -> tuple[np.ndarray, float]:
    """Proportionally downscale the image if its longest side exceeds max_dim."""
    if max_dim <= 0:
        raise ValueError(f"max_dim must be positive, got {max_dim}.")

    height, width = image.shape[:2]
    longest_side = max(height, width)
    if longest_side <= max_dim:
        return image.copy(), 1.0

    scale = max_dim / float(longest_side)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    # INTER_AREA averages pixel neighborhoods, avoiding aliasing when downsampling.
    resized = cv2.resize(
        image, (new_width, new_height), interpolation=cv2.INTER_AREA
    )
    return resized, scale


def preprocess_image(
    image: np.ndarray,
    max_dim: int = 1024,
    blur_kernel: tuple[int, int] = (5, 5),
) -> dict[str, np.ndarray | float]:
    """Run Stage A preprocessing: resize, Gaussian blur, and BGR-to-LAB conversion."""
    kw, kh = blur_kernel
    if kw <= 0 or kh <= 0 or kw % 2 == 0 or kh % 2 == 0:
        raise ValueError(
            f"blur_kernel must contain positive odd integers, got {blur_kernel}."
        )

    resized_bgr, scale = resize_if_needed(image, max_dim=max_dim)

    # Light Gaussian smoothing reduces sensor noise and surface micro-texture
    # before per-pixel colour-distance segmentation, while preserving object edges.
    blurred_bgr = cv2.GaussianBlur(resized_bgr, blur_kernel, sigmaX=0)

    # CIE LAB separates lightness (L) from chromaticity (A: green-red, B: blue-yellow).
    # Unlike HSV hue, LAB remains well-defined near white/neutral backgrounds.
    lab_image = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2LAB)

    return {
        "original_bgr": image,
        "resized_bgr": resized_bgr,
        "blurred_bgr": blurred_bgr,
        "lab_image": lab_image,
        "scale": scale,
    }
