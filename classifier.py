"""Stage D2: Labelled Dataset Workflow & Classical Random Forest Classifier.

Provides a leak-free, multi-image dataset accumulation workflow and a
scikit-learn preprocessing + Random Forest classification pipeline for
distinguishing APPLE vs ORANGE from Stage D1 colour, shape, and texture features.
"""

import argparse
import csv
from pathlib import Path
import sys
from typing import Sequence

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from feature_extraction import extract_fruit_features
from preprocessing import load_image, preprocess_image
from segmentation import WatershedConfig, segment_background, separate_fruit_instances


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = BASE_DIR / "dataset" / "fruit_dataset.csv"
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "fruit_classifier.joblib"

VALID_LABELS = ("APPLE", "ORANGE")
SKIP_LABEL = "SKIP"
METADATA_COLUMNS = {
    "source_image_id",
    "label",
    "instance_id",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "centroid_x",
    "centroid_y",
}


def get_feature_columns(fieldnames: Sequence[str]) -> list[str]:
    """Return colour, shape, and texture feature columns, excluding coordinates/IDs."""
    return [col for col in fieldnames if col not in METADATA_COLUMNS]


def prepare_labelling_template(
    image_path: str | Path,
    output_csv: str | Path,
    source_image_id: str | None = None,
    reference_vis_path: str | Path | None = None,
    max_dim: int = 1024,
) -> tuple[Path, Path | None, int]:
    """Run Stages A-D1 on an image and export an unlabelled CSV template.

    The 'label' column is intentionally left blank so a human annotator can
    assign APPLE or ORANGE using the companion bounding-box ID image.
    """
    img_path = Path(image_path)
    src_id = (source_image_id or img_path.stem).strip()
    if not src_id:
        raise ValueError("source_image_id must not be empty.")

    original_bgr = load_image(img_path)
    prep = preprocess_image(original_bgr, max_dim=max_dim)
    seg = segment_background(prep["lab_image"])
    ws = separate_fruit_instances(
        preprocessed_bgr=prep["blurred_bgr"],
        cleaned_mask=seg["cleaned_mask"],
        config=WatershedConfig(),
    )
    records = extract_fruit_features(
        bgr_image=prep["resized_bgr"],
        instances=ws["instances"],
    )
    if not records:
        raise ValueError(f"No fruit instances detected in {img_path}.")

    out_csv = Path(output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    feature_fields = list(records[0].keys())
    fieldnames = ["source_image_id", "label"] + feature_fields

    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            row = {"source_image_id": src_id, "label": ""}
            for k, v in rec.items():
                row[k] = f"{v:.4f}" if isinstance(v, float) else v
            writer.writerow(row)

    vis_path: Path | None = None
    if reference_vis_path is not None:
        vis_path = _save_labelling_reference_image(
            bgr_image=prep["resized_bgr"],
            instances=ws["instances"],
            source_image_id=src_id,
            out_path=Path(reference_vis_path),
        )

    return out_csv, vis_path, len(records)


def _save_labelling_reference_image(
    bgr_image: np.ndarray,
    instances: list[dict[str, object]],
    source_image_id: str,
    out_path: Path,
) -> Path:
    """Save an image with crisp bounding boxes and IDs to guide manual labelling."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    annotated = bgr_image.copy()

    cmap = plt.get_cmap("tab20")
    for idx, inst in enumerate(instances):
        r, g, b, _ = cmap(idx % 20)
        bgr = (int(b * 255), int(g * 255), int(r * 255))
        x, y, w, h = inst["bbox"]
        cv2.rectangle(annotated, (x, y), (x + w - 1, y + h - 1), bgr, 2)
        tag = f"#{inst['id']}"
        cv2.putText(
            annotated,
            tag,
            (x + 3, max(16, y + 17)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            tag,
            (x + 3, max(16, y + 17)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        annotated,
        f"Source ID: {source_image_id}",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    if not cv2.imwrite(str(out_path), annotated):
        raise OSError(f"Failed to write reference image to {out_path}")
    return out_path


def _read_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read header fieldnames and rows from a CSV file."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV file has no header: {csv_path}")
        rows = list(reader)
        return list(reader.fieldnames), rows


def append_labelled_rows(
    labelled_csv: str | Path,
    dataset_csv: str | Path = DEFAULT_DATASET_PATH,
    replace_existing_source: bool = False,
) -> dict[str, object]:
    """Validate labelled fruit rows and append them to the accumulated dataset CSV."""
    in_path = Path(labelled_csv)
    ds_path = Path(dataset_csv)
    in_fields, in_rows = _read_csv_rows(in_path)

    for required in ("source_image_id", "label", "instance_id"):
        if required not in in_fields:
            raise ValueError(
                f"Input CSV is missing required column '{required}': {in_path}"
            )

    valid_new_rows: list[dict[str, str]] = []
    skipped_count = 0
    for row_num, row in enumerate(in_rows, start=2):
        src_id = row["source_image_id"].strip()
        raw_label = row["label"].strip().upper()

        if not src_id:
            raise ValueError(f"Row {row_num} has an empty source_image_id.")
        if raw_label == SKIP_LABEL:
            skipped_count += 1
            continue
        if raw_label not in VALID_LABELS:
            raise ValueError(
                f"Row {row_num} (instance_id={row.get('instance_id')}) has invalid "
                f"label '{row['label']}'. Expected APPLE, ORANGE, or SKIP."
            )

        cleaned_row = dict(row)
        cleaned_row["source_image_id"] = src_id
        cleaned_row["label"] = raw_label
        valid_new_rows.append(cleaned_row)

    if not valid_new_rows:
        raise ValueError(
            f"No valid APPLE/ORANGE rows found in {in_path} (skipped={skipped_count})."
        )

    existing_rows: list[dict[str, str]] = []
    if ds_path.exists():
        ds_fields, existing_rows = _read_csv_rows(ds_path)
        if ds_fields != in_fields:
            raise ValueError(
                "Column schema mismatch between labelled CSV and existing dataset CSV."
            )
    else:
        ds_fields = in_fields

    new_sources = {r["source_image_id"] for r in valid_new_rows}
    if replace_existing_source:
        existing_rows = [
            r for r in existing_rows if r["source_image_id"] not in new_sources
        ]
    else:
        existing_keys = {
            (r["source_image_id"], r["instance_id"]) for r in existing_rows
        }
        for r in valid_new_rows:
            key = (r["source_image_id"], r["instance_id"])
            if key in existing_keys:
                raise ValueError(
                    f"Duplicate entry {key} already exists in {ds_path}. "
                    "Pass --replace to overwrite rows from the same source_image_id."
                )

    combined = existing_rows + valid_new_rows
    ds_path.parent.mkdir(parents=True, exist_ok=True)
    with ds_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ds_fields)
        writer.writeheader()
        writer.writerows(combined)

    class_counts = {
        cls: sum(1 for r in combined if r["label"] == cls) for cls in VALID_LABELS
    }
    unique_sources = sorted({r["source_image_id"] for r in combined})

    return {
        "dataset_path": ds_path,
        "added_rows": len(valid_new_rows),
        "skipped_rows": skipped_count,
        "total_rows": len(combined),
        "unique_sources": unique_sources,
        "class_counts": class_counts,
    }


def load_dataset(
    dataset_csv: str | Path = DEFAULT_DATASET_PATH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Load feature matrix X, labels y, group IDs, and feature column names."""
    ds_path = Path(dataset_csv)
    fieldnames, rows = _read_csv_rows(ds_path)
    if not rows:
        raise ValueError(f"Dataset CSV is empty: {ds_path}")

    feature_cols = get_feature_columns(fieldnames)
    if not feature_cols:
        raise ValueError("No feature columns found in dataset CSV.")

    X_list: list[list[float]] = []
    y_list: list[str] = []
    groups_list: list[str] = []

    for row_num, row in enumerate(rows, start=2):
        label = row["label"].strip().upper()
        src_id = row["source_image_id"].strip()
        if label not in VALID_LABELS:
            raise ValueError(
                f"Invalid label '{row['label']}' at row {row_num} of {ds_path}."
            )
        if not src_id:
            raise ValueError(f"Empty source_image_id at row {row_num} of {ds_path}.")

        try:
            feats = [float(row[col]) for col in feature_cols]
        except ValueError as exc:
            raise ValueError(
                f"Non-numeric feature value at row {row_num} of {ds_path}: {exc}"
            ) from exc

        X_list.append(feats)
        y_list.append(label)
        groups_list.append(src_id)

    return (
        np.asarray(X_list, dtype=np.float64),
        np.asarray(y_list),
        np.asarray(groups_list),
        feature_cols,
    )


def _select_group_split(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split indices by source_image_id so no image appears in both train and test."""
    unique_groups = np.unique(groups)
    if unique_groups.size < 2:
        raise ValueError(
            "Group-based train/test split requires at least 2 distinct "
            f"source_image_id groups (found {unique_groups.size}). Label and "
            "append at least one more photograph before training."
        )

    # Prefer StratifiedGroupKFold when >= 3 images exist so both classes appear
    # in the test fold; otherwise use GroupShuffleSplit with seed search.
    if unique_groups.size >= 3:
        n_splits = min(int(round(1.0 / max(0.15, test_size))), unique_groups.size)
        n_splits = max(2, n_splits)
        sgkf = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        for train_idx, test_idx in sgkf.split(X, y, groups):
            if set(y[train_idx]) == set(VALID_LABELS) and set(y[test_idx]) == set(
                VALID_LABELS
            ):
                return train_idx, test_idx

    for seed_offset in range(25):
        gss = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state + seed_offset
        )
        train_idx, test_idx = next(gss.split(X, y, groups))
        if len(np.unique(y[train_idx])) == 2 and len(np.unique(y[test_idx])) == 2:
            return train_idx, test_idx

    # Fallback if one source image contains only a single class.
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    return next(gss.split(X, y, groups))


def train_random_forest_classifier(
    dataset_csv: str | Path = DEFAULT_DATASET_PATH,
    model_output_path: str | Path = DEFAULT_MODEL_PATH,
    test_size: float = 0.25,
    n_estimators: int = 200,
    random_state: int = 42,
) -> dict[str, object]:
    """Train and evaluate a Random Forest pipeline with leak-free group splitting."""
    X, y, groups, feature_cols = load_dataset(dataset_csv)

    present_classes = set(y.tolist())
    if present_classes != set(VALID_LABELS):
        raise ValueError(
            f"Training requires both APPLE and ORANGE samples; found {sorted(present_classes)}."
        )

    train_idx, test_idx = _select_group_split(
        X, y, groups, test_size=test_size, random_state=random_state
    )

    train_groups = sorted(set(groups[train_idx].tolist()))
    test_groups = sorted(set(groups[test_idx].tolist()))
    if not set(train_groups).isdisjoint(set(test_groups)):
        raise RuntimeError("Data leakage detected: group overlap between train and test.")

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=list(VALID_LABELS))
    report = classification_report(
        y_test, y_pred, labels=list(VALID_LABELS), zero_division=0
    )

    rf: RandomForestClassifier = pipeline.named_steps["classifier"]
    importances = sorted(
        zip(feature_cols, rf.feature_importances_),
        key=lambda item: item[1],
        reverse=True,
    )

    model_path = Path(model_output_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "feature_columns": feature_cols,
        "classes": list(rf.classes_),
        "metrics": {
            "accuracy": accuracy,
            "precision_weighted": float(precision_w),
            "recall_weighted": float(recall_w),
            "f1_weighted": float(f1_w),
            "confusion_matrix": cm.tolist(),
            "train_groups": train_groups,
            "test_groups": test_groups,
        },
    }
    joblib.dump(artifact, model_path)

    return {
        "model_path": model_path,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "train_groups": train_groups,
        "test_groups": test_groups,
        "accuracy": accuracy,
        "precision": float(precision_w),
        "recall": float(recall_w),
        "f1": float(f1_w),
        "confusion_matrix": cm,
        "classification_report": report,
        "top_features": importances[:10],
    }


def predict_fruit_instances(
    feature_records: list[dict[str, float | int]],
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> list[dict[str, object]]:
    """Predict APPLE or ORANGE and confidence score for each segmented fruit."""
    if not feature_records:
        return []

    m_path = Path(model_path)
    if not m_path.is_file():
        raise FileNotFoundError(f"Trained classifier model not found at: {m_path}")

    artifact = joblib.load(m_path)
    pipeline: Pipeline = artifact["pipeline"]
    feature_cols: list[str] = artifact["feature_columns"]

    missing_cols = [c for c in feature_cols if c not in feature_records[0]]
    if missing_cols:
        raise ValueError(
            f"Feature records missing required columns for model: {missing_cols}"
        )

    X = np.asarray(
        [[float(rec[col]) for col in feature_cols] for rec in feature_records],
        dtype=np.float64,
    )
    probabilities = pipeline.predict_proba(X)
    classes = list(pipeline.classes_)

    predictions: list[dict[str, object]] = []
    for rec, probs in zip(feature_records, probabilities):
        best_idx = int(np.argmax(probs))
        predictions.append(
            {
                "instance_id": int(rec["instance_id"]),
                "predicted_label": str(classes[best_idx]),
                "confidence": float(probs[best_idx]),
                "prob_apple": float(probs[classes.index("APPLE")])
                if "APPLE" in classes
                else 0.0,
                "prob_orange": float(probs[classes.index("ORANGE")])
                if "ORANGE" in classes
                else 0.0,
            }
        )

    return predictions


def save_predictions_csv(
    feature_records: list[dict[str, float | int]],
    predictions: list[dict[str, object]],
    csv_path: str | Path,
) -> Path:
    """Save predicted classes and confidence scores alongside instance metadata."""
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
        "prob_apple",
        "prob_orange",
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
                    "confidence": f"{pred['confidence']:.4f}",
                    "prob_apple": f"{pred['prob_apple']:.4f}",
                    "prob_orange": f"{pred['prob_orange']:.4f}",
                }
            )
    return out_path


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage D2: Labelled Fruit Dataset & Random Forest Classifier"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser(
        "prepare",
        help="Extract features from an image and export an unlabelled template CSV",
    )
    p_prep.add_argument("--image", type=Path, required=True, help="Input image path")
    p_prep.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output template CSV (default: dataset/pending_<image_stem>.csv)",
    )
    p_prep.add_argument(
        "--source-id",
        type=str,
        default=None,
        help="Unique source_image_id for group splitting (default: image filename stem)",
    )
    p_prep.add_argument(
        "--ref-vis",
        type=Path,
        default=None,
        help="Optional path for bounding-box ID reference image",
    )

    p_app = sub.add_parser(
        "append",
        help="Validate a manually labelled CSV and append rows to the training dataset",
    )
    p_app.add_argument("--input", type=Path, required=True, help="Labelled CSV path")
    p_app.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Accumulated dataset CSV (default: dataset/fruit_dataset.csv)",
    )
    p_app.add_argument(
        "--replace",
        action="store_true",
        help="Replace any existing rows sharing the same source_image_id",
    )

    p_train = sub.add_parser(
        "train",
        help="Train Random Forest classifier with group-based train/test split",
    )
    p_train.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Accumulated dataset CSV (default: dataset/fruit_dataset.csv)",
    )
    p_train.add_argument(
        "--model-out",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Saved joblib model path (default: models/fruit_classifier.joblib)",
    )
    p_train.add_argument(
        "--test-size",
        type=float,
        default=0.25,
        help="Fraction of image groups reserved for testing (default: 0.25)",
    )
    p_train.add_argument(
        "--trees",
        type=int,
        default=200,
        help="Number of trees in Random Forest (default: 200)",
    )

    return parser


def main() -> int:
    args = _build_cli().parse_args()

    try:
        if args.command == "prepare":
            src_id = (args.source_id or args.image.stem).strip()
            out_csv = args.output or (BASE_DIR / "dataset" / f"pending_{src_id}.csv")
            ref_vis = args.ref_vis or (
                BASE_DIR / "dataset" / f"ref_{src_id}_boxes.png"
            )
            csv_path, vis_path, count = prepare_labelling_template(
                image_path=args.image,
                output_csv=out_csv,
                source_image_id=src_id,
                reference_vis_path=ref_vis,
            )
            print(f"Prepared labelling template with {count} instances.")
            print(f"  Template CSV   : {csv_path}")
            print(f"  Reference image: {vis_path}")
            print(
                "  Next step      : Open the CSV, fill 'label' with APPLE or ORANGE "
                "(or SKIP), then run 'py classifier.py append --input ...'."
            )
            return 0

        if args.command == "append":
            summary = append_labelled_rows(
                labelled_csv=args.input,
                dataset_csv=args.dataset,
                replace_existing_source=args.replace,
            )
            print("Dataset updated successfully.")
            print(f"  Dataset CSV    : {summary['dataset_path']}")
            print(
                f"  Added / Skipped: {summary['added_rows']} added, "
                f"{summary['skipped_rows']} skipped"
            )
            print(f"  Total rows     : {summary['total_rows']}")
            print(f"  Class counts   : {summary['class_counts']}")
            print(f"  Source images  : {summary['unique_sources']}")
            return 0

        if args.command == "train":
            res = train_random_forest_classifier(
                dataset_csv=args.dataset,
                model_output_path=args.model_out,
                test_size=args.test_size,
                n_estimators=args.trees,
            )
            print("Random Forest training completed (group-split, leak-free).")
            print(f"  Saved model    : {res['model_path']}")
            print(f"  Train samples  : {res['n_train']} from {res['train_groups']}")
            print(f"  Test samples   : {res['n_test']} from {res['test_groups']}")
            print(f"  Accuracy       : {res['accuracy']:.4f}")
            print(f"  Precision (w)  : {res['precision']:.4f}")
            print(f"  Recall (w)     : {res['recall']:.4f}")
            print(f"  F1-score (w)   : {res['f1']:.4f}")
            print("  Confusion Matrix (rows=true [APPLE, ORANGE], cols=pred):")
            print(res["confusion_matrix"])
            print("  Classification Report:")
            print(res["classification_report"])
            print("  Top 10 Important Features:")
            for name, score in res["top_features"]:
                print(f"    - {name:22s}: {score:.4f}")
            return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
