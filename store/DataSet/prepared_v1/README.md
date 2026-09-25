# NETRA-VISION: Prepared Indoor Dataset (v1)

This directory contains the cleaned, standardized, and leakage-free indoor perception dataset prepared for NETRA-VISION. 

In strict adherence to project governance:
- The raw source dataset at `store/DataSet/` remains completely unmodified and preserved.
- No files were deleted or overwritten.
- All 17,864 source images and annotations were audited, verified, and re-indexed.

---

## 1. Directory Structure

```
prepared_v1/
├── data.yaml                    # YOLO11 dataset configuration (5 active classes)
├── README.md                    # This documentation file
├── dataset_audit.csv            # Image-level audit (17,864 rows, tracking original & rebuilt splits)
├── split_manifest.csv           # Root-family manifest (15,037 unique base scenes)
├── leakage_report.csv           # Leakage resolution audit (verifying 0.00% leakage)
├── class_distribution.csv       # Comparative class balance metrics across sampling regimes
│
├── original_test/               # PRESERVED ORIGINAL TEST BENCHMARK
│   ├── images/                  # 1,044 original test images (hardlinked from store/DataSet/test)
│   ├── labels/                  # 1,044 standardized YOLO detection labels
│   └── original_test_manifest.csv # Metadata tracking 325 leaked vs 665 clean roots
│
├── train/                       # REBUILT LEAK-FREE TRAINING SPLIT (~70%)
│   ├── images/                  # 12,474 images (hardlinked, 0% leakage to val/test)
│   └── labels/                  # 12,474 standardized YOLO detection labels (26,522 boxes)
│
├── val/                         # REBUILT LEAK-FREE VALIDATION SPLIT (~15%)
│   ├── images/                  # 2,701 images (hardlinked, 0% leakage to train/test)
│   └── labels/                  # 2,701 standardized YOLO detection labels (5,766 boxes)
│
└── test/                        # REBUILT LEAK-FREE TEST SPLIT (~15%)
    ├── images/                  # 2,689 images (hardlinked, 0% leakage to train/val)
    └── labels/                  # 2,689 standardized YOLO detection labels (5,641 boxes)
```

---

## 2. Taxonomy Restriction & Label Standardization

### A. Five Active Classes
While the raw Roboflow export defined 15 classes in `data.yaml`, empirical auditing confirmed that classes 5 through 14 contain **zero annotations**. The active taxonomy for indoor obstacle avoidance and contextual room identification is restricted to:

| Class ID | Class Name | Total Boxes (Original) | Functional Application in NETRA-VISION |
| :---: | :--- | :---: | :--- |
| **0** | `Chair` | 33,420 | Primary leg/waist barrier; classroom/dining room indicator; item target |
| **1** | `Table` | 472 | Low surface obstacle; study/office/cafeteria indicator; resting surface |
| **2** | `Sofa` | 2,234 | Ground obstacle; living room/lounge indicator; item target |
| **3** | `Bed` | 1,585 | Major ground obstacle; bedroom/dormitory indicator; item target |
| **4** | `Cabinet` | 218 | Tall vertical obstacle; storage/office indicator; item target |

### B. Annotation Format Standardization
- **Polygons to Bounding Boxes**: The raw dataset contained a mix of 27,836 standard 5-token bounding boxes and 10,093 instance segmentation polygons. All polygon coordinates were converted into tight, normalized bounding boxes `[class_id, x_center, y_center, width, height]` clamped to `[0.0, 1.0]`.
- **Zero Malformed Lines**: All 37,929 annotations across all splits now conform to standard YOLO detection format.

---

## 3. Data Leakage Resolution & Re-Splitting Methodology

### A. Root Cause of Historical Leakage
The source dataset was exported from Roboflow with image augmentations (`.rf.<hash>`). In the original split, **893 root image families** (encompassing 2,605 augmented images) appeared simultaneously across `train`, `valid`, and `test`, creating severe data leakage and invalidating historical validation metrics.

### B. Zero-Leakage Re-Splitting
To resolve this:
1. All 17,864 images were mapped to their **15,037 unique base scene roots**.
2. Stratified group partitioning was performed: every root family—and all of its augmented variants—was assigned strictly and exclusively to one split:
   - **`train`**: 10,527 root families (12,474 images, 26,522 boxes)
   - **`val`**: 2,255 root families (2,701 images, 5,766 boxes)
   - **`test`**: 2,255 root families (2,689 images, 5,641 boxes)
3. **Leakage Audit**: `leakage_report.csv` verifies that **0 root families overlap** between `train`, `val`, and `test`.

---

## 4. Preservation of the Original Test Data

In accordance with machine learning governance:
- The original test set of 1,044 images was preserved in `prepared_v1/original_test/` before re-splitting.
- `original_test_manifest.csv` records that of the 990 root families in the original test set, **325 root families had leaked into train/val**, while **665 root families were completely clean**.
- Researchers can evaluate legacy checkpoints against `original_test/` to reproduce historical baselines, and evaluate newly trained models against both `original_test/` and the clean `test/`.

---

## 5. Class Balance Analysis & Recommended Strategies

Due to the historical dominance of `Chair` (88.11% of all boxes), training directly on the unweighted dataset risks severe bias where the model defaults to predicting `Chair` for every rectangular object.

The table below summarizes the comparison across sampling regimes recorded in `class_distribution.csv`:

| Regime | Split | Images | Total Boxes | Chair % | Table % | Sofa % | Bed % | Cabinet % | Max:Min Ratio |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original (Uncleaned)** | All | 17,864 | 37,929 | 88.11% | 1.24% | 5.89% | 4.18% | 0.57% | **153.3 : 1** |
| **Rebuilt Leak-Free** | Train | 12,474 | 26,522 | 88.42% | 1.20% | 5.55% | 4.24% | 0.59% | **150.3 : 1** |
| **Rebuilt Leak-Free** | Val | 2,701 | 5,766 | 87.01% | 1.60% | 6.85% | 4.01% | 0.54% | **161.8 : 1** |
| **Rebuilt Leak-Free** | Test | 2,689 | 5,641 | 87.79% | 1.10% | 6.49% | 4.08% | 0.55% | **159.7 : 1** |
| **Capped Chair Sampling** | Train Projected | 3,600 | 6,689 | 54.09% | 4.75% | 22.02% | 16.80% | 2.33% | **23.2 : 1** |
| **Class-Aware Oversampling** | Train Projected | 5,736 | 10,140 | 36.34% | 9.55% | 24.11% | 23.85% | 6.15% | **5.9 : 1** |

### Recommended Training Strategy: Hybrid Class-Aware Sampling
1. **Validation & Test Sets**: Keep `val` and `test` strictly natural (un-oversampled) to measure true real-world generalization.
2. **Training Set**:
   - Cap Chair-only scenes to ~1,500 roots in training.
   - Apply strategic oversampling / replication to minority classes:
     - `Cabinet` (rarest class): 4x oversampling (~624 boxes).
     - `Table`: 3x oversampling (~968 boxes).
     - `Bed`: 2x oversampling (~2,418 boxes).
     - `Sofa`: 1x (~2,445 boxes).
   - This compresses the imbalance ratio from **153.3:1 down to 5.9:1**, enabling robust gradient flow to all classes without drowning minority signals.

---

## 6. Recommended YOLO11 Nano Training Configuration

When training is approved by the project owner:

```python
from ultralytics import YOLO
import pathlib

# 1. Base Model & Dataset
dataset_yaml = pathlib.Path(__file__).resolve().parent / "data.yaml"
model = YOLO("yolo11n.pt")  # Ultralytics YOLO11 Nano pretrained checkpoint

# 2. Recommended Hyperparameters
results = model.train(
    data=str(dataset_yaml),
    epochs=50,
    imgsz=640,
    batch=16,               # 16 on 8GB VRAM GPU, 32 on 16GB VRAM (Colab T4)
    device=0,               # Mandatory GPU: CUDA device 0 (NEVER CPU)
    workers=4,
    optimizer="auto",       # AdamW with cosine LR
    cos_lr=True,
    patience=15,            # Early stopping patience
    save=True,
    project="NETRA_VISION_Indoor",
    name="yolo11n_indoor_v1",
    seed=42,
    deterministic=True,
    cls=1.5,                # Elevated classification loss gain to emphasize minority recall
    mosaic=1.0,             # Enable mosaic augmentation
    mixup=0.15              # Enable subtle mixup to regularize furniture boundaries
)

# 3. Post-Training Validation (Zero-Leakage Benchmark)
val_metrics = model.val(data=str(dataset_yaml), split="val")
test_metrics = model.val(data=str(dataset_yaml), split="test")
```
