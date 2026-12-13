"""Stage E / Classification Visualisation: Annotated Fruit Predictions & Counts."""

from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np


CLASS_COLORS_BGR = {
    "APPLE": (45, 175, 45),
    "ORANGE": (0, 140, 255),
}


def render_annotated_predictions(
    bgr_image: np.ndarray,
    instances: list[dict[str, object]],
    predictions: list[dict[str, object]],
    out_path: str | Path,
    subtitle: str = "Rule-Based Classical CV Classifier",
    show: bool = False,
) -> Path:
    """Draw bounding boxes, IDs, predicted labels, confidence, and total counts.

    Upscaling the display canvas keeps labels crisp and legible on compact
    working resolutions without altering the underlying detection coordinates.
    """
    if len(instances) != len(predictions):
        raise ValueError("Mismatch between instance count and predictions count.")

    scale = 2 if max(bgr_image.shape[:2]) < 800 else 1
    canvas = (
        cv2.resize(
            bgr_image,
            (bgr_image.shape[1] * scale, bgr_image.shape[0] * scale),
            interpolation=cv2.INTER_LINEAR,
        )
        if scale > 1
        else bgr_image.copy()
    )

    apple_count = sum(1 for p in predictions if p["predicted_label"] == "APPLE")
    orange_count = sum(1 for p in predictions if p["predicted_label"] == "ORANGE")

    header_h = 56
    full_canvas = np.full(
        (canvas.shape[0] + header_h, canvas.shape[1], 3),
        (248, 248, 248),
        dtype=np.uint8,
    )
    full_canvas[header_h:, :] = canvas
    cv2.line(
        full_canvas,
        (0, header_h - 1),
        (full_canvas.shape[1], header_h - 1),
        (200, 200, 200),
        1,
    )

    header_text = (
        f"Total: {len(predictions)}   |   "
        f"APPLES: {apple_count}   |   "
        f"ORANGES: {orange_count}"
    )
    cv2.putText(
        full_canvas,
        header_text,
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        full_canvas,
        subtitle,
        (16, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (95, 95, 95),
        1,
        cv2.LINE_AA,
    )

    for inst, pred in zip(instances, predictions):
        label = str(pred["predicted_label"])
        conf = float(pred["confidence"])
        color = CLASS_COLORS_BGR.get(label, (255, 255, 255))

        x, y, w, h = inst["bbox"]
        sx = x * scale
        sy = y * scale + header_h
        sw = w * scale
        sh = h * scale

        cv2.rectangle(
            full_canvas, (sx, sy), (sx + sw - 1, sy + sh - 1), color, 2
        )

        tag = f"#{inst['id']} {label} {conf * 100:.0f}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(tag, font, font_scale, thickness)

        pill_x1 = sx
        pill_y1 = max(header_h + 2, sy - th - 8)
        pill_x2 = min(full_canvas.shape[1] - 2, pill_x1 + tw + 8)
        pill_y2 = pill_y1 + th + 6

        cv2.rectangle(full_canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), color, -1)
        cv2.putText(
            full_canvas,
            tag,
            (pill_x1 + 4, pill_y2 - baseline - 2),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    save_path = Path(out_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(save_path), full_canvas):
        raise OSError(f"Failed to write prediction visualization to {save_path}")

    if show:
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(cv2.cvtColor(full_canvas, cv2.COLOR_BGR2RGB))
        ax.axis("off")
        plt.tight_layout()
        plt.show()
    return save_path
