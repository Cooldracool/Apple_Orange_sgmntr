"""Stage D1: Classical Computer Vision Feature Extraction (No Classification)."""

import csv
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np


def _compute_lbp_maps(gray_image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute 8-neighbor 3x3 LBP codes and rotation-invariant uniform (riu2) bins.

    Returns:
        lbp_codes: uint8 array of 8-bit LBP codes [0, 255].
        riu2_bins: uint8 array in [0, 9], where 0..8 is the count of 1-bits in
            uniform patterns (<=2 circular 0/1 transitions) and 9 is non-uniform.
    """
    padded = cv2.copyMakeBorder(gray_image, 1, 1, 1, 1, cv2.BORDER_REFLECT_101)
    center = padded[1:-1, 1:-1]

    # Clockwise 8 neighbors starting from top-left.
    neighbors = [
        padded[:-2, :-2],
        padded[:-2, 1:-1],
        padded[:-2, 2:],
        padded[1:-1, 2:],
        padded[2:, 2:],
        padded[2:, 1:-1],
        padded[2:, :-2],
        padded[1:-1, :-2],
    ]

    lbp_codes = np.zeros(gray_image.shape, dtype=np.uint8)
    for bit_idx, nbr in enumerate(neighbors):
        lbp_codes |= ((nbr >= center).astype(np.uint8) << bit_idx)

    # Precompute 256-entry lookup table for rotation-invariant uniform patterns.
    lut = np.full(256, 9, dtype=np.uint8)
    for code in range(256):
        transitions = 0
        ones = 0
        for b in range(8):
            cur = (code >> b) & 1
            nxt = (code >> ((b + 1) % 8)) & 1
            ones += cur
            if cur != nxt:
                transitions += 1
        if transitions <= 2:
            lut[code] = ones

    riu2_bins = lut[lbp_codes]
    return lbp_codes, riu2_bins


def _extract_colour_stats(
    hsv_image: np.ndarray,
    lab_image: np.ndarray,
    mask_bool: np.ndarray,
) -> dict[str, float]:
    """Extract HSV and LAB mean/std statistics strictly inside the fruit mask."""
    hsv_pixels = hsv_image[mask_bool].astype(np.float32)
    lab_pixels = lab_image[mask_bool].astype(np.float32)

    # OpenCV Hue spans [0, 180), so red wraps around 0/180. Compute circular
    # hue mean in [0, 180) alongside standard channel mean/std.
    angles = hsv_pixels[:, 0] * (2.0 * np.pi / 180.0)
    sin_mean = float(np.mean(np.sin(angles)))
    cos_mean = float(np.mean(np.cos(angles)))
    circ_angle = float(np.arctan2(sin_mean, cos_mean))
    if circ_angle < 0.0:
        circ_angle += 2.0 * np.pi
    circ_hue_mean = circ_angle * (180.0 / (2.0 * np.pi))

    return {
        "hsv_h_mean": float(np.mean(hsv_pixels[:, 0])),
        "hsv_h_std": float(np.std(hsv_pixels[:, 0])),
        "hsv_h_circ_mean": circ_hue_mean,
        "hsv_s_mean": float(np.mean(hsv_pixels[:, 1])),
        "hsv_s_std": float(np.std(hsv_pixels[:, 1])),
        "hsv_v_mean": float(np.mean(hsv_pixels[:, 2])),
        "hsv_v_std": float(np.std(hsv_pixels[:, 2])),
        "lab_l_mean": float(np.mean(lab_pixels[:, 0])),
        "lab_l_std": float(np.std(lab_pixels[:, 0])),
        "lab_a_mean": float(np.mean(lab_pixels[:, 1])),
        "lab_a_std": float(np.std(lab_pixels[:, 1])),
        "lab_a_median": float(np.median(lab_pixels[:, 1])),
        "lab_b_mean": float(np.mean(lab_pixels[:, 2])),
        "lab_b_std": float(np.std(lab_pixels[:, 2])),
        "lab_b_median": float(np.median(lab_pixels[:, 2])),
    }


def _extract_colour_histogram(
    hsv_image: np.ndarray,
    mask_u8: np.ndarray,
    num_hue_bins: int = 12,
) -> dict[str, float]:
    """Extract normalized Hue histogram bins and Shannon entropy inside the mask."""
    hist = cv2.calcHist(
        [hsv_image], [0], mask_u8, [num_hue_bins], [0, 180]
    ).flatten()
    total = float(hist.sum())
    if total > 0.0:
        hist = hist / total

    nonzero = hist[hist > 0.0]
    entropy = float(-np.sum(nonzero * np.log2(nonzero))) if nonzero.size else 0.0

    features: dict[str, float] = {}
    for idx, val in enumerate(hist):
        features[f"hist_h_bin_{idx:02d}"] = float(val)
    features["hist_h_peak_bin"] = int(np.argmax(hist))
    features["hist_h_entropy"] = entropy
    return features


def _extract_shape_features(
    mask_u8: np.ndarray, bbox: tuple[int, int, int, int]
) -> dict[str, float]:
    """Extract area, perimeter, aspect ratio, circularity, and solidity."""
    contours, _ = cv2.findContours(
        mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        raise ValueError("Cannot extract shape features from an empty mask.")

    largest_contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest_contour))
    perimeter = float(cv2.arcLength(largest_contour, closed=True))

    _, _, width, height = bbox
    aspect_ratio = float(width) / float(height) if height > 0 else 0.0
    circularity = (
        (4.0 * np.pi * area) / (perimeter ** 2) if perimeter > 0.0 else 0.0
    )

    hull = cv2.convexHull(largest_contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = area / hull_area if hull_area > 0.0 else 0.0

    return {
        "mask_area": float(np.count_nonzero(mask_u8)),
        "contour_area": area,
        "perimeter": perimeter,
        "aspect_ratio": aspect_ratio,
        "circularity": circularity,
        "solidity": solidity,
    }


def _extract_texture_features(
    lbp_codes: np.ndarray,
    riu2_bins: np.ndarray,
    mask_u8: np.ndarray,
) -> dict[str, float]:
    """Extract classical LBP texture statistics from the fruit interior."""
    # Erode by 1 pixel so 3x3 LBP neighborhoods avoid background boundary edges.
    erode_kernel = np.ones((3, 3), dtype=np.uint8)
    interior_mask = cv2.erode(mask_u8, erode_kernel, iterations=1)
    interior_bool = interior_mask > 0
    if not np.any(interior_bool):
        interior_bool = mask_u8 > 0

    codes = lbp_codes[interior_bool].astype(np.float32)
    bins = riu2_bins[interior_bool]

    hist = np.bincount(bins, minlength=10).astype(np.float64)
    total = float(hist.sum())
    if total > 0.0:
        hist = hist / total

    nonzero = hist[hist > 0.0]
    lbp_entropy = float(-np.sum(nonzero * np.log2(nonzero))) if nonzero.size else 0.0
    uniform_ratio = float(hist[:9].sum())

    features: dict[str, float] = {
        "lbp_mean": float(np.mean(codes)),
        "lbp_std": float(np.std(codes)),
        "lbp_uniform_ratio": uniform_ratio,
        "lbp_entropy": lbp_entropy,
    }
    for idx, val in enumerate(hist):
        features[f"lbp_riu2_{idx}"] = float(val)
    return features


def extract_fruit_features(
    bgr_image: np.ndarray,
    instances: list[dict[str, object]],
    num_hue_bins: int = 12,
) -> list[dict[str, float | int]]:
    """Extract colour, histogram, shape, and LBP texture features per instance."""
    if bgr_image is None or bgr_image.size == 0 or bgr_image.ndim != 3:
        raise ValueError("bgr_image must be a valid non-empty 3-channel image.")
    if num_hue_bins <= 0:
        raise ValueError(f"num_hue_bins must be positive, got {num_hue_bins}.")
    if not instances:
        return []

    hsv_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    lab_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    gray_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    lbp_codes, riu2_bins = _compute_lbp_maps(gray_image)

    img_h, img_w = bgr_image.shape[:2]
    records: list[dict[str, float | int]] = []

    for inst in instances:
        mask = inst.get("mask")
        if mask is None or mask.shape != (img_h, img_w):
            raise ValueError(
                f"Instance #{inst.get('id')} has invalid mask shape; "
                f"expected {(img_h, img_w)}."
            )

        mask_u8 = (mask > 0).astype(np.uint8) * 255
        mask_bool = mask_u8 > 0
        if not np.any(mask_bool):
            raise ValueError(f"Instance #{inst.get('id')} has an empty mask.")

        x, y, w, h = inst["bbox"]
        cx, cy = inst["centroid"]

        record: dict[str, float | int] = {
            "instance_id": int(inst["id"]),
            "bbox_x": int(x),
            "bbox_y": int(y),
            "bbox_w": int(w),
            "bbox_h": int(h),
            "centroid_x": round(float(cx), 2),
            "centroid_y": round(float(cy), 2),
        }
        record.update(_extract_colour_stats(hsv_image, lab_image, mask_bool))
        record.update(
            _extract_colour_histogram(hsv_image, mask_u8, num_hue_bins=num_hue_bins)
        )
        record.update(_extract_shape_features(mask_u8, inst["bbox"]))
        record.update(_extract_texture_features(lbp_codes, riu2_bins, mask_u8))
        records.append(record)

    return records


def save_features_csv(
    records: list[dict[str, float | int]], csv_path: str | Path
) -> Path:
    """Save extracted per-fruit features to a structured CSV file."""
    if not records:
        raise ValueError("Cannot save CSV: no feature records were extracted.")

    out_path = Path(csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(records[0].keys())

    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            formatted = {
                k: (f"{v:.4f}" if isinstance(v, float) else v)
                for k, v in row.items()
            }
            writer.writerow(formatted)

    return out_path


def visualize_feature_summary(
    bgr_image: np.ndarray,
    instances: list[dict[str, object]],
    records: list[dict[str, float | int]],
    save_path: str | Path,
    show: bool = True,
) -> Path:
    """Save and optionally display bounding boxes, IDs, and a feature summary table."""
    if len(instances) != len(records):
        raise ValueError("Mismatch between instance count and feature record count.")

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    annotated = rgb_image.copy()

    # Deterministic per-instance RGB palette matching Matplotlib table swatches.
    cmap = plt.get_cmap("tab20")
    colors_rgb: list[tuple[int, int, int]] = []
    for idx, inst in enumerate(instances):
        r, g, b, _ = cmap(idx % 20)
        rgb = (int(r * 255), int(g * 255), int(b * 255))
        colors_rgb.append(rgb)

        x, y, w, h = inst["bbox"]
        cv2.rectangle(annotated, (x, y), (x + w - 1, y + h - 1), rgb, 2)

        tag = f"#{inst['id']}"
        cv2.putText(
            annotated,
            tag,
            (x + 3, max(15, y + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            tag,
            (x + 3, max(15, y + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    fig = plt.figure(figsize=(18, 8))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.35])

    ax_img = fig.add_subplot(gs[0, 0])
    ax_img.imshow(annotated)
    ax_img.set_title(
        f"Stage D1: Fruit Bounding Boxes & IDs ({len(records)} Instances)",
        fontsize=12,
    )
    ax_img.axis("off")

    ax_tbl = fig.add_subplot(gs[0, 1])
    ax_tbl.axis("off")
    ax_tbl.set_title(
        "Extracted Feature Summary (HSV, LAB, Shape, LBP Texture)",
        fontsize=12,
    )

    col_labels = [
        "ID",
        "H_circ",
        "S_mean",
        "LAB (L, A, B)",
        "Area",
        "AR",
        "Circ",
        "Solid",
        "LBP Ent",
    ]
    cell_text: list[list[str]] = []
    row_colors: list[list[str]] = []

    for idx, rec in enumerate(records):
        r, g, b = colors_rgb[idx]
        tint = f"#{r:02x}{g:02x}{b:02x}30"
        cell_text.append(
            [
                f"#{rec['instance_id']}",
                f"{rec['hsv_h_circ_mean']:.1f}",
                f"{rec['hsv_s_mean']:.1f}",
                f"{rec['lab_l_mean']:.0f}, {rec['lab_a_mean']:.0f}, {rec['lab_b_mean']:.0f}",
                f"{int(rec['contour_area'])}",
                f"{rec['aspect_ratio']:.2f}",
                f"{rec['circularity']:.2f}",
                f"{rec['solidity']:.2f}",
                f"{rec['lbp_entropy']:.2f}",
            ]
        )
        row_colors.append([tint] + ["#ffffff"] * (len(col_labels) - 1))

    table = ax_tbl.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellColours=row_colors,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.auto_set_column_width(list(range(len(col_labels))))
    table.scale(1.05, 1.55)

    plt.tight_layout()
    fig.savefig(str(out_path), dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return out_path
