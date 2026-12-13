"""Entry point for Task 2 (Stages A, B, C, D1, D2 Rule-Based Classification & E)."""

import argparse
from pathlib import Path
import sys
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np

from classification import (
    RuleClassifierConfig,
    classify_fruits,
    save_predictions_csv as save_rule_predictions_csv,
)
from classifier import (
    DEFAULT_MODEL_PATH,
    predict_fruit_instances,
    save_predictions_csv as save_rf_predictions_csv,
)
from feature_extraction import (
    extract_fruit_features,
    save_features_csv,
    visualize_feature_summary,
)
from preprocessing import load_image, preprocess_image
from segmentation import (
    WatershedConfig,
    segment_background,
    separate_fruit_instances,
)
from visualization import render_annotated_predictions


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGE_PATH = BASE_DIR / "images" / "fruits.jpg"
DEBUG_DIR = BASE_DIR / "debug"
OUTPUTS_DIR = BASE_DIR / "outputs"


def _build_distinct_palette(count: int) -> list[tuple[int, int, int]]:
    """Generate deterministic high-contrast BGR colours for instance visualization."""
    if count <= 0:
        return []
    palette: list[tuple[int, int, int]] = []
    for idx in range(count):
        hue = int((idx * 180) / max(1, count))
        hsv = np.uint8([[[hue, 220, 235]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
        palette.append((int(bgr[0]), int(bgr[1]), int(bgr[2])))
    return palette


def render_distance_transform(distance_map: np.ndarray) -> np.ndarray:
    """Create a colour-mapped visualization of the distance transform."""
    dist_norm = cv2.normalize(distance_map, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.applyColorMap(dist_norm.astype(np.uint8), cv2.COLORMAP_JET)


def render_watershed_markers(watershed_markers: np.ndarray) -> np.ndarray:
    """Visualize watershed marker regions with dark background and red ridges."""
    unique_labels = [int(lbl) for lbl in np.unique(watershed_markers) if lbl > 1]
    palette = _build_distinct_palette(len(unique_labels))
    label_to_color = {lbl: palette[i] for i, lbl in enumerate(unique_labels)}

    vis = np.zeros((*watershed_markers.shape, 3), dtype=np.uint8)
    vis[watershed_markers == 1] = (40, 40, 40)
    for lbl, color in label_to_color.items():
        vis[watershed_markers == lbl] = color
    vis[watershed_markers == -1] = (0, 0, 255)
    return vis


def render_instance_segmentation(
    base_bgr: np.ndarray, instances: list[dict[str, object]]
) -> np.ndarray:
    """Overlay distinct instance colours, IDs, and bounding boxes onto the image."""
    overlay = base_bgr.copy()
    palette = _build_distinct_palette(len(instances))

    for idx, inst in enumerate(instances):
        overlay[inst["mask"] > 0] = palette[idx]

    blended = cv2.addWeighted(base_bgr, 0.50, overlay, 0.50, 0)

    for idx, inst in enumerate(instances):
        x, y, w, h = inst["bbox"]
        color = palette[idx]
        cv2.rectangle(blended, (x, y), (x + w - 1, y + h - 1), color, 2)
        label = f"#{inst['id']}"
        cv2.putText(
            blended,
            label,
            (x + 4, max(16, y + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return blended


def save_debug_outputs(
    debug_dir: Path,
    prep: dict[str, np.ndarray | float],
    seg: dict[str, np.ndarray | float],
    ws: dict[str, object],
) -> dict[str, Path]:
    """Save Stage A, updated Stage B, and Stage C intermediate debug visualizations."""
    debug_dir.mkdir(parents=True, exist_ok=True)

    dist_vis = render_distance_transform(ws["distance_map"])
    markers_vis = render_watershed_markers(ws["watershed_markers"])
    instance_vis = render_instance_segmentation(
        prep["resized_bgr"], ws["instances"]
    )

    outputs = {
        "original": (debug_dir / "01_original.png", prep["original_bgr"]),
        "preprocessed": (debug_dir / "02_preprocessed.png", prep["blurred_bgr"]),
        "updated_raw_mask": (
            debug_dir / "05_updated_lab_foreground_mask.png",
            seg["raw_mask"],
        ),
        "updated_cleaned_mask": (
            debug_dir / "06_updated_cleaned_binary_mask.png",
            seg["cleaned_mask"],
        ),
        "distance_transform": (debug_dir / "07_distance_transform.png", dist_vis),
        "sure_foreground": (debug_dir / "08_sure_foreground.png", ws["sure_fg"]),
        "sure_background": (debug_dir / "09_sure_background.png", ws["sure_bg"]),
        "unknown_region": (debug_dir / "10_unknown_region.png", ws["unknown_region"]),
        "watershed_markers": (debug_dir / "11_watershed_markers.png", markers_vis),
        "instance_segmentation": (
            debug_dir / "12_instance_segmentation.png",
            instance_vis,
        ),
    }

    saved_paths: dict[str, Path] = {}
    for key, (out_path, image) in outputs.items():
        if not cv2.imwrite(str(out_path), image):
            raise OSError(f"Failed to write debug image to {out_path}")
        saved_paths[key] = out_path

    return saved_paths, {
        "dist_vis": dist_vis,
        "markers_vis": markers_vis,
        "instance_vis": instance_vis,
    }


def display_stage_c_results(
    ws: dict[str, object],
    vis_images: dict[str, np.ndarray],
    show: bool = True,
) -> None:
    """Display the 6 Stage C watershed debug visualizations in a 2x3 figure."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(
        f"Stage C: Distance-Transform Watershed Separation "
        f"({len(ws['instances'])} Detected Instances)",
        fontsize=13,
    )

    panels = [
        (
            axes[0, 0],
            cv2.cvtColor(vis_images["dist_vis"], cv2.COLOR_BGR2RGB),
            "1. Distance Transform",
            None,
        ),
        (axes[0, 1], ws["sure_fg"], "2. Sure Foreground Markers", "gray"),
        (axes[0, 2], ws["sure_bg"], "3. Sure Background Mask", "gray"),
        (axes[1, 0], ws["unknown_region"], "4. Unknown Region", "gray"),
        (
            axes[1, 1],
            cv2.cvtColor(vis_images["markers_vis"], cv2.COLOR_BGR2RGB),
            "5. Watershed Regions & Ridges",
            None,
        ),
        (
            axes[1, 2],
            cv2.cvtColor(vis_images["instance_vis"], cv2.COLOR_BGR2RGB),
            f"6. Final Instances ({len(ws['instances'])})",
            None,
        ),
    ]

    for ax, img, title, cmap in panels:
        ax.imshow(img, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    if show:
        plt.show()
    else:
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for Stages A through E."""
    parser = argparse.ArgumentParser(
        description="Classical CV Fruit Detection & Rule-Based Classification"
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_IMAGE_PATH,
        help="Path to the input fruit photograph (default: images/fruits.jpg)",
    )
    parser.add_argument(
        "--max-dim",
        type=int,
        default=1024,
        help="Resize longest side to this limit if larger (default: 1024)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional manual LAB chromaticity threshold; defaults to scaled Otsu",
    )
    parser.add_argument(
        "--fg-ratio",
        type=float,
        default=0.45,
        help="Distance transform threshold ratio for sure foreground seeds (default: 0.45)",
    )
    parser.add_argument(
        "--grad-percentile",
        type=float,
        default=84.0,
        help="Foreground gradient percentile used to separate touching seeds (default: 84.0)",
    )
    parser.add_argument(
        "--bg-dilate-iters",
        type=int,
        default=2,
        help="Dilation iterations for sure background mask (default: 2)",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=400,
        help="Minimum pixel area for a valid fruit instance (default: 400)",
    )
    parser.add_argument(
        "--no-raw-cues",
        action="store_true",
        help="Disable boundary gradient cues before distance transform (for comparison)",
    )
    parser.add_argument(
        "--classifier",
        choices=("rule", "rf"),
        default="rule",
        help="Classifier mode: 'rule' (default, explainable CV rules) or 'rf' (trained Random Forest)",
    )
    parser.add_argument(
        "--orange-hue-min",
        type=float,
        default=13.0,
        help="Rule classifier: lower OpenCV Hue bound for orange fruit (default: 13.0)",
    )
    parser.add_argument(
        "--orange-hue-max",
        type=float,
        default=24.0,
        help="Rule classifier: upper OpenCV Hue bound for orange fruit (default: 24.0)",
    )
    parser.add_argument(
        "--orange-sat-min",
        type=float,
        default=190.0,
        help="Rule classifier: minimum HSV saturation for orange fruit (default: 190.0)",
    )
    parser.add_argument(
        "--green-a-max",
        type=float,
        default=124.0,
        help="Rule classifier: maximum LAB A median for green apple cue (default: 124.0)",
    )
    parser.add_argument(
        "--orange-b-min",
        type=float,
        default=185.0,
        help="Rule classifier: minimum LAB B median for orange fruit (default: 185.0)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to trained joblib model when using --classifier rf",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Skip opening the interactive Matplotlib window",
    )
    return parser.parse_args()


def main() -> int:
    """Execute Stages A, B, and C and report instance separation diagnostics."""
    args = parse_args()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    ws_config = WatershedConfig(
        fg_threshold_ratio=args.fg_ratio,
        boundary_grad_percentile=args.grad_percentile,
        bg_dilate_iterations=args.bg_dilate_iters,
        min_instance_area=args.min_area,
        use_boundary_cues=not args.no_raw_cues,
    )

    try:
        t_start = time.perf_counter()

        t_a0 = time.perf_counter()
        original_bgr = load_image(args.image)
        prep = preprocess_image(original_bgr, max_dim=args.max_dim)
        t_a = time.perf_counter() - t_a0

        t_b0 = time.perf_counter()
        seg = segment_background(
            prep["lab_image"],
            threshold=args.threshold,
        )
        t_b = time.perf_counter() - t_b0

        t_c0 = time.perf_counter()
        ws = separate_fruit_instances(
            preprocessed_bgr=prep["blurred_bgr"],
            cleaned_mask=seg["cleaned_mask"],
            config=ws_config,
        )
        t_c = time.perf_counter() - t_c0

        t_d0 = time.perf_counter()
        feature_records = extract_fruit_features(
            bgr_image=prep["resized_bgr"],
            instances=ws["instances"],
        )
        t_d1 = time.perf_counter() - t_d0

        t_total = time.perf_counter() - t_start
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    saved_paths, vis_images = save_debug_outputs(
        debug_dir=DEBUG_DIR,
        prep=prep,
        seg=seg,
        ws=ws,
    )

    instances = ws["instances"]
    csv_path: Path | None = None
    summary_vis_path: Path | None = None
    predictions: list[dict[str, object]] = []
    pred_csv_path: Path | None = None
    pred_vis_path: Path | None = None
    t_d2 = 0.0

    if feature_records:
        csv_path = save_features_csv(
            feature_records, OUTPUTS_DIR / "fruit_features.csv"
        )
        summary_vis_path = visualize_feature_summary(
            bgr_image=prep["resized_bgr"],
            instances=instances,
            records=feature_records,
            save_path=DEBUG_DIR / "13_feature_extraction_summary.png",
            show=False,
        )

        if args.classifier == "rule":
            t_d2_0 = time.perf_counter()
            rule_cfg = RuleClassifierConfig(
                orange_hue_min=args.orange_hue_min,
                orange_hue_max=args.orange_hue_max,
                orange_sat_min=args.orange_sat_min,
                green_lab_a_max=args.green_a_max,
                orange_lab_b_min=args.orange_b_min,
            )
            predictions = classify_fruits(feature_records, config=rule_cfg)
            t_d2 = time.perf_counter() - t_d2_0
            pred_csv_path = save_rule_predictions_csv(
                feature_records=feature_records,
                predictions=predictions,
                csv_path=OUTPUTS_DIR / "fruit_predictions.csv",
            )
            pred_vis_path = render_annotated_predictions(
                bgr_image=prep["resized_bgr"],
                instances=instances,
                predictions=predictions,
                out_path=DEBUG_DIR / "14_classification_predictions.png",
                subtitle="Rule-Based Classical CV Classifier (HSV + LAB Colour Rules)",
                show=not args.no_show,
            )
        elif args.model.is_file():
            t_d2_0 = time.perf_counter()
            predictions = predict_fruit_instances(
                feature_records=feature_records,
                model_path=args.model,
            )
            t_d2 = time.perf_counter() - t_d2_0
            pred_csv_path = save_rf_predictions_csv(
                feature_records=feature_records,
                predictions=predictions,
                csv_path=OUTPUTS_DIR / "fruit_predictions.csv",
            )
            pred_vis_path = render_annotated_predictions(
                bgr_image=prep["resized_bgr"],
                instances=instances,
                predictions=predictions,
                out_path=DEBUG_DIR / "14_classification_predictions.png",
                subtitle="Random Forest Classical CV Classifier",
                show=not args.no_show,
            )

    print("Pipeline completed successfully (Stages A, B, C, D1 & Classification).")
    print(f"  Working shape    : {prep['blurred_bgr'].shape} (scale={prep['scale']:.3f})")
    print(
        f"  Timing           : Stage A={t_a * 1000:.1f} ms | "
        f"Stage B={t_b * 1000:.1f} ms | Stage C={t_c * 1000:.1f} ms | "
        f"Stage D1={t_d1 * 1000:.1f} ms"
        + (f" | Classification={t_d2 * 1000:.1f} ms" if predictions else "")
        + f" | Total={(t_total + t_d2) * 1000:.1f} ms"
    )
    print(f"  Detected fruits  : {len(instances)}")
    print("  Instance table (ID | bbox (x, y, w, h) | area px):")
    for inst in instances:
        x, y, w, h = inst["bbox"]
        print(
            f"    #{inst['id']:2d} | bbox=({x:3d}, {y:3d}, {w:3d}, {h:3d}) | "
            f"area={inst['area']:5d}"
        )

    if predictions:
        apple_n = sum(1 for p in predictions if p["predicted_label"] == "APPLE")
        orange_n = sum(1 for p in predictions if p["predicted_label"] == "ORANGE")
        mode_desc = (
            "Rule-Based Classical CV"
            if args.classifier == "rule"
            else "Random Forest"
        )
        print(f"  {mode_desc} predictions (APPLE={apple_n}, ORANGE={orange_n}):")
        for pred in predictions:
            extra = (
                f" | {pred['rule_reason']} | {pred['shape_note']}"
                if "rule_reason" in pred
                else ""
            )
            print(
                f"    #{pred['instance_id']:2d} -> {pred['predicted_label']:6s} "
                f"(conf={pred['confidence']:.2f}){extra}"
            )
    else:
        print(
            f"  Classification skipped: Trained model not found at {args.model}. "
            "Run with default '--classifier rule' or train an RF model first."
        )

    print("  Saved debug files:")
    for label, path in saved_paths.items():
        print(f"    - {label}: {path}")
    if summary_vis_path is not None:
        print(f"    - feature_summary: {summary_vis_path}")
    if pred_vis_path is not None:
        print(f"    - predictions_vis: {pred_vis_path}")
    if csv_path is not None:
        print(f"  Saved feature CSV: {csv_path}")
    if pred_csv_path is not None:
        print(f"  Saved pred CSV   : {pred_csv_path}")

    display_stage_c_results(
        ws=ws,
        vis_images=vis_images,
        show=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
