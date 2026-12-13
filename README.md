# GUARDEX Task 2 — Classical CV Fruit Detection & Classification

Classical computer vision pipeline (Python, OpenCV, NumPy, Matplotlib, scikit-learn) to detect, separate, classify, and count apples and oranges without pretrained models or neural networks.

## Current Status

Implemented:
- **Stage A (`preprocessing.py`)**: Validated image loading, proportional downscaling (`max_dim=1024`), Gaussian blur (`5x5`), and BGR-to-LAB conversion.
- **Stage B (`segmentation.py`)**: Border-based white background LAB estimation, LAB chromaticity distance + luminance-aware highlight thresholding, and gentle elliptical morphological opening (`3x3`) and closing (`5x5`).
- **Stage C (`segmentation.py`)**: Boundary-aware distance transform, peak-tightened foreground seeds, dilated sure-background mask, unknown region marking, `cv2.watershed()` instance separation, and small-region filtering.
- **Stage D1 (`feature_extraction.py`)**: Masked per-fruit HSV & LAB statistics, normalized Hue histogram features, shape descriptors, and classical LBP texture features saved to `outputs/fruit_features.csv` and `debug/13_feature_extraction_summary.png`.
- **Stage D2 — Rule-Based Classifier (`classification.py`, default)**: Explainable classical CV rules using HSV Hue, HSV Saturation, and LAB A/B medians (with shape circularity/solidity as supporting confidence evidence) to classify red and green apples as `APPLE` and orange fruit as `ORANGE`. *Note: this default classifier is rule-based, not a trained ML model.*
- **Stage D2 — Optional Random Forest Workflow (`classifier.py`)**: Multi-image dataset accumulation (`prepare` / `append`) and leak-free group-split Random Forest training (`--classifier rf`).
- **Stage E (`visualization.py`)**: Draws colour-coded bounding boxes, instance IDs, predicted labels, confidence scores, and total `APPLE` / `ORANGE` counts to `debug/14_classification_predictions.png`.

## Project Structure

```text
GUARDEX_TASK2/
  images/       Place input photos here (default: fruits.jpg)
  dataset/      Pending label templates & accumulated fruit_dataset.csv
  models/       Saved scikit-learn pipeline (fruit_classifier.joblib)
  outputs/      Extracted feature CSVs & prediction CSVs
  debug/        Intermediate Stage A-D debug visualizations
  main.py
  preprocessing.py
  segmentation.py
  feature_extraction.py
  classifier.py
  classification.py
  visualization.py
  requirements.txt
  README.md
```

## Setup & Run

Install dependencies:

```bash
py -m pip install -r requirements.txt
```

Run the pipeline on `images/fruits.jpg`:

```bash
py main.py
```

## Labelling Additional Images & Training (Stage D2)

Never train and test on fruits from the same photograph. Accumulate labelled rows from **at least 2 distinct photographs** before training:

1. **Generate an unlabelled template + bounding-box reference image for each photo:**
   ```bash
   py classifier.py prepare --image images/fruits.jpg
   py classifier.py prepare --image images/batch2.jpg
   ```
2. **Label each template manually:**
   Open `dataset/pending_<name>.csv` alongside `dataset/ref_<name>_boxes.png`, and fill the `label` column with `APPLE` or `ORANGE` (or `SKIP` to exclude a noisy region).
3. **Append labelled templates into one accumulated dataset:**
   ```bash
   py classifier.py append --input dataset/pending_fruits.csv
   py classifier.py append --input dataset/pending_batch2.csv
   ```
   *(Pass `--replace` if you re-label and want to overwrite an existing `source_image_id`.)*
4. **Train and evaluate with group-based splitting (no data leakage):**
   ```bash
   py classifier.py train
   ```
   This saves `models/fruit_classifier.joblib` and prints accuracy, precision, recall, F1-score, and the confusion matrix.
5. **Run end-to-end prediction:**
   ```bash
   py main.py
   ```
