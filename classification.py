"""Stage D2 (Rule-Based): Explainable Classical CV Apple vs Orange Classifier.

NOTE: This module implements an interpretable, rule-based classical computer
vision classifier (NOT a trained machine learning model or neural network).
It uses masked HSV hue/saturation and CIE LAB colour statistics from Stage D1,
with shape descriptors (circularity, solidity, aspect ratio) as supporting
evidence for confidence adjustment.
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_FEATURES_CSV = BASE_DIR / "outputs" / "fruit_features.csv"
DEFAULT_PREDICTIONS_CSV = BASE_DIR / "outputs" / "fruit_predictions.csv"


@dataclass(frozen=True)
class RuleClassifierConfig:
    """Configurable thresholds for rule-based APPLE vs ORANGE classification.

    Attributes:
        orange_hue_min: Lower OpenCV Hue bound [0, 180) separating red apples
            (typically < 13) from orange-coloured fruit.
        orange_hue_max: Upper OpenCV Hue bound separating orange-coloured fruit
            from yellow-green / green apples (typically > 24).
        orange_sat_min: Minimum mean HSV saturation expected for vivid orange
            peel; mottled red apples and glossy green apples have lower mean
            saturation due to pale highlights/patches.
        green_lab_a_max: Maximum LAB 'A' median (neutral=128) for green fruit;
            values below this are clearly green-shifted (APPLE).
        orange_lab_b_min: Minimum LAB 'B' median (neutral=128) for yellow-orange
            fruit; red apples typically sit lower than oranges.
        min_support_circularity: Supporting shape circularity benchmark.
        min_support_solidity: Supporting shape solidity benchmark; low solidity
            indicates minor segmentation bleed and reduces confidence slightly.
    """

    orange_hue_min: float = 13.0
    orange_hue_max: float = 24.0
    orange_sat_min: float = 190.0
    green_lab_a_max: float = 124.0
    orange_lab_b_min: float = 185.0
    min_support_circularity: float = 0.75
    min_support_solidity: float = 0.90


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _evaluate_shape_support(
    circularity: float,
    solidity: float,
    aspect_ratio: float,
    cfg: RuleClassifierConfig,
) -> tuple[float, str]:
    """Compute a small supporting confidence adjustment from shape quality."""
    is_clean_round = (
        circularity >= cfg.min_support_circularity
        and solidity >= cfg.min_support_solidity
        and 0.75 <= aspect_ratio <= 1.33
    )
    if is_clean_round:
        return 0.03, "clean_round_shape"
    if solidity < cfg.min_support_solidity:
        return -0.05, f"low_solidity({solidity:.2f})"
    return 0.0, "moderate_shape"


def classify_fruit_record(
    record: dict[str, float | int],
    config: RuleClassifierConfig | None = None,
) -> dict[str, object]:
    """Classify a single fruit feature record as APPLE or ORANGE using CV rules."""
    cfg = config or RuleClassifierConfig()

    inst_id = int(record["instance_id"])
    hue = float(record["hsv_h_circ_mean"])
    sat = float(record["hsv_s_mean"])
    lab_a = float(record["lab_a_median"])
    lab_b = float(record["lab_b_median"])
    circularity = float(record["circularity"])
    solidity = float(record["solidity"])
    aspect_ratio = float(record["aspect_ratio"])

    shape_adj, shape_note = _evaluate_shape_support(
        circularity, solidity, aspect_ratio, cfg
    )

    # Rule 1: Green colour cues (LAB A strongly negative from 128 or Hue > orange band).
    if lab_a <= cfg.green_lab_a_max or hue > cfg.orange_hue_max:
        a_margin = max(0.0, cfg.green_lab_a_max - lab_a) / 20.0
        h_margin = max(0.0, hue - cfg.orange_hue_max) / 10.0
        base_conf = 0.80 + 0.15 * _clamp(0.5 * a_margin + 0.5 * h_margin, 0.0, 1.0)
        label = "APPLE"
        reason = f"green_cue(H={hue:.1f}, A={lab_a:.0f})"

    # Rule 2: Red colour cues (Hue below orange band or low yellow LAB B).
    elif hue < cfg.orange_hue_min or lab_b < cfg.orange_lab_b_min:
        h_margin = max(0.0, cfg.orange_hue_min - hue) / 8.0
        b_margin = max(0.0, cfg.orange_lab_b_min - lab_b) / 25.0
        base_conf = 0.80 + 0.15 * _clamp(0.5 * h_margin + 0.5 * b_margin, 0.0, 1.0)
        label = "APPLE"
        reason = f"red_cue(H={hue:.1f}, B={lab_b:.0f})"

    # Rule 3: Within orange Hue + LAB A/B range; verify vivid orange saturation.
    elif sat >= cfg.orange_sat_min:
        # Distance from nearest hue edge + saturation margin above orange_sat_min.
        hue_center_dist = abs(hue - 0.5 * (cfg.orange_hue_min + cfg.orange_hue_max))
        hue_half_width = 0.5 * (cfg.orange_hue_max - cfg.orange_hue_min)
        hue_score = _clamp(1.0 - hue_center_dist / max(1e-6, hue_half_width), 0.0, 1.0)
        sat_score = _clamp((sat - cfg.orange_sat_min) / 50.0, 0.0, 1.0)
        b_score = _clamp((lab_b - cfg.orange_lab_b_min) / 20.0, 0.0, 1.0)
        base_conf = 0.80 + 0.16 * (0.4 * hue_score + 0.4 * sat_score + 0.2 * b_score)
        label = "ORANGE"
        reason = f"orange_cue(H={hue:.1f}, S={sat:.0f}, B={lab_b:.0f})"

    # Rule 4: Borderline orange hue with lower saturation -> fallback to APPLE
    # unless LAB B strongly indicates orange.
    else:
        if lab_b >= cfg.orange_lab_b_min + 10.0:
            label = "ORANGE"
            base_conf = 0.65
            reason = f"borderline_orange_low_sat(H={hue:.1f}, S={sat:.0f}, B={lab_b:.0f})"
        else:
            label = "APPLE"
            base_conf = 0.65
            reason = f"borderline_low_sat_apple(H={hue:.1f}, S={sat:.0f}, B={lab_b:.0f})"

    confidence = _clamp(base_conf + shape_adj, 0.50, 0.99)
    return {
        "instance_id": inst_id,
        "predicted_label": label,
        "confidence": confidence,
        "rule_reason": reason,
        "shape_note": shape_note,
    }


def classify_fruits(
    feature_records: list[dict[str, float | int]],
    config: RuleClassifierConfig | None = None,
) -> list[dict[str, object]]:
    """Classify all detected fruit feature records using rule-based CV logic."""
    if not feature_records:
        return []
    cfg = config or RuleClassifierConfig()
    return [classify_fruit_record(rec, config=cfg) for rec in feature_records]


def load_features_csv(csv_path: str | Path) -> list[dict[str, float | int]]:
    """Load Stage D1 extracted features from CSV into typed numeric records."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Feature CSV not found: {path}")

    int_cols = {"instance_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "hist_h_peak_bin"}
    records: list[dict[str, float | int]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Feature CSV has no header: {path}")
        for row in reader:
            typed: dict[str, float | int] = {}
            for key, val in row.items():
                typed[key] = int(val) if key in int_cols else float(val)
            records.append(typed)
    return records


def save_predictions_csv(
    feature_records: list[dict[str, float | int]],
    predictions: list[dict[str, object]],
    csv_path: str | Path = DEFAULT_PREDICTIONS_CSV,
) -> Path:
    """Save rule-based predictions, confidence, and supporting metadata to CSV."""
    if len(feature_records) != len(predictions):
        raise ValueError("Mismatch between feature records and predictions count.")

    out_path = Path(csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "instance_id",
        "bbox_x",
        "bbox_y",
        "bbox_w",
        "bbox_h",
        "predicted_label",
        "confidence",
        "hsv_h_circ_mean",
        "hsv_s_mean",
        "lab_a_median",
        "lab_b_median",
        "circularity",
        "solidity",
        "rule_reason",
        "shape_note",
    ]

    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec, pred in zip(feature_records, predictions):
            writer.writerow(
                {
                    "instance_id": rec["instance_id"],
                    "bbox_x": rec["bbox_x"],
                    "bbox_y": rec["bbox_y"],
                    "bbox_w": rec["bbox_w"],
                    "bbox_h": rec["bbox_h"],
                    "predicted_label": pred["predicted_label"],
                    "confidence": f"{float(pred['confidence']):.4f}",
                    "hsv_h_circ_mean": f"{float(rec['hsv_h_circ_mean']):.2f}",
                    "hsv_s_mean": f"{float(rec['hsv_s_mean']):.2f}",
                    "lab_a_median": f"{float(rec['lab_a_median']):.1f}",
                    "lab_b_median": f"{float(rec['lab_b_median']):.1f}",
                    "circularity": f"{float(rec['circularity']):.4f}",
                    "solidity": f"{float(rec['solidity']):.4f}",
                    "rule_reason": pred["rule_reason"],
                    "shape_note": pred["shape_note"],
                }
            )

    return out_path


def main() -> int:
    """Run rule-based classification directly on an existing Stage D1 CSV."""
    parser = argparse.ArgumentParser(
        description="Rule-Based Classical CV Apple vs Orange Classifier"
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=DEFAULT_FEATURES_CSV,
        help="Path to Stage D1 fruit_features.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PREDICTIONS_CSV,
        help="Path to output fruit_predictions.csv",
    )
    args = parser.parse_args()

    try:
        records = load_features_csv(args.features)
        predictions = classify_fruits(records)
        out_csv = save_predictions_csv(records, predictions, args.output)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    apple_n = sum(1 for p in predictions if p["predicted_label"] == "APPLE")
    orange_n = sum(1 for p in predictions if p["predicted_label"] == "ORANGE")
    print(f"Classified {len(predictions)} fruits (APPLE={apple_n}, ORANGE={orange_n}).")
    for pred in predictions:
        print(
            f"  #{pred['instance_id']:2d} -> {pred['predicted_label']:6s} "
            f"({pred['confidence']:.2f}) | {pred['rule_reason']} | {pred['shape_note']}"
        )
    print(f"Saved predictions CSV: {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
