# NETRA-VISION

Edge-AI Multimodal Assistive System for Blind and Visually Impaired Navigation Using YOLO11 Nano and 3D Spatial Audio Feedback.

---

## 1. Project Overview

NETRA-VISION is an assistive mobile navigation system engineered for blind and visually impaired individuals (*tunanetra*). The system transforms a standard smartphone mounted on a chest harness (approximately 75-degree angle of inclination) into an artificial vision instrument, and utilizes bone-conduction headphones as an intuitive 3D spatial hearing aid.

The system is designed for strictly offline, on-device execution to ensure deterministic low-latency performance, complete user privacy, and reliability in network-denied environments.

### Core Architectural Pillars
- **Vision Ingestion**: Android Jetpack CameraX `ImageAnalysis` running non-blocking image acquisition at 30 frames per second with `STRATEGY_KEEP_ONLY_LATEST`.
- **Object Perception**: Dual-track perception utilizing YOLO11 Nano INT8 quantization targeting sub-35 millisecond mobile inference.
- **Spatial Geometry & Depth**: Monocular pinhole geometric depth estimation integrated with 6-axis IMU complementary pitch and roll filtering.
- **Acoustic Feedback**: Pure Kotlin binaural spatial audio engine (`AudioTrack` and `SoundPool`) utilizing interaural level differences (ILD) and rhythmic earcons rather than continuous, cognitively fatiguing synthetic speech.
- **Dynamic Contextual Modes**:
  1. *Navigation Mode*: Multi-height physical obstacle avoidance (ground hazards, chest-level barriers, overhead obstacles).
  2. *Room Identifier Mode*: Contextual environment categorization using landmark heuristics and doorplate text recognition.
  3. *Find My Item Mode*: Targeted acoustic radar locating personal items on physical surfaces.

---

## 2. Current Project Status

| Subsystem | Milestone Status | Details |
| :--- | :--- | :--- |
| **Obsidian Vault & Governance** | Operational | 12-section modular vault with architectural decision records (ADR-001 through ADR-013), risk register, and session logs. |
| **Android Milestone 1 Prototype** | Verified | Built using Kotlin, Jetpack Compose, CameraX, and Clean Architecture. Verified on Android Virtual Device (API 34) with 11/11 passing unit tests. |
| **Outdoor Dataset (Phase 1A)** | Scaffolding Ready (Collection Pending) | Specification approved for three primary classes: `tactile_paving`, `pothole`, `pole_bollard`. External supplementary data staged in quarantine. Pilot field collection is pending. |
| **Indoor Dataset (`prepared_v1`)** | Prepared & Validated | Raw dataset audited and preserved. Pruned to 5 active annotated classes (`Chair`, `Table`, `Sofa`, `Bed`, `Cabinet`). Re-split by root image family with 0.00% cross-split leakage. |
| **Model Retraining** | Pending Execution | Controlled experiment protocol prepared (Natural Baseline vs. Balanced Intervention). Google Colab T4 deployment notebook configured with mandatory 1-epoch smoke test gates. Training has not yet been executed. |
| **TFLite Mobile Integration** | Pending Model Training | Real-time TFLite runner integration deferred until model validation passes on the zero-leakage test benchmark. |

---

## 3. Repository Structure

```
netra-vision/
├── app/                         # Android application source code
│   ├── src/main/java/           # Kotlin Clean Architecture implementation
│   │   ├── core/                # CameraManager and AudioAlertEngine
│   │   ├── data/                # Data models and state structures
│   │   ├── domain/              # SpatialGeometry and detector interfaces
│   │   └── presentation/        # Jetpack Compose UI, HUD overlay, ViewModel
│   └── src/test/java/           # JVM unit tests (Geometry, Audio, Detector)
│
├── dataset/                     # Outdoor hazard dataset pipeline (Phase 1A)
│   ├── dataset.yaml             # YOLO dataset specification (3 outdoor classes)
│   ├── collection_log.csv       # Field data collection registry
│   ├── metadata/                # Provenance records and privacy audit logs
│   └── scripts/                 # Data staging and Haar cascade privacy filters
│
├── store/                       # Indoor perception workspace
│   └── DataSet/
│       ├── data.yaml            # Legacy configuration
│       ├── train.py             # Baseline training script
│       └── prepared_v1/         # Cleaned, zero-leakage indoor dataset workspace
│           ├── data_natural.yaml       # Natural distribution config (88.4% Chair)
│           ├── data_balanced.yaml      # Class-balanced intervention config (6.4:1 ratio)
│           ├── data_original_test.yaml # Preserved legacy test benchmark config
│           ├── train_indoor.py         # Unified local training CLI
│           └── train_indoor_colab.ipynb# Turnkey Google Colab T4 training notebook
│
├── obsidian/                    # Complete engineering knowledge vault
│   ├── 00 Project Overview/     # Executive summary and foundational documents
│   ├── 01 Requirements/         # Functional and non-functional specifications
│   ├── 02 Architecture/         # Subsystem pipeline designs and geometry formulas
│   ├── 03 MVP Roadmap/          # Phased engineering gates
│   ├── 04 Decisions Log/        # Architecture Decision Records (ADR-001 to ADR-013)
│   ├── 05 Testing Plan/         # Five-tier verification pyramid and latency budgets
│   ├── 06 Risk Register/        # Failure mode analysis and mitigation strategies
│   ├── 07 Session Log/          # Chronological engineering logs (Sessions 01 to 12)
│   ├── 08 Implementation Plan/  # Staged execution milestones
│   └── 09 Dataset/              # Dataset specifications, field checklists, class guides
│
├── Docs/                        # Formal technical proposal and documentation
├── build.gradle.kts             # Root Gradle build script
├── settings.gradle.kts          # Gradle settings
├── gradlew, gradlew.bat         # Gradle wrapper executables
└── README.md                    # Project documentation
```

---

## 4. Setup and Installation

### Prerequisites
- **Java Development Kit (JDK)**: JDK 17 (recommended: Microsoft OpenJDK 17 or Eclipse Adoptium 17).
- **Android SDK**: API Level 34 (Android 14) with Android SDK Build-Tools 34.0.0.
- **Python**: Python 3.10.x for dataset preparation and training scripts.
- **Git**: Git 2.30+ with line-ending normalization.

### Building the Android Application
```powershell
# Verify Gradle wrapper and run unit tests
./gradlew test

# Assemble debug APK
./gradlew assembleDebug

# Install on a connected physical device or running emulator
./gradlew installDebug
```

### Running Unit Tests
The project includes unit test coverage across spatial geometry, audio panning, and mock inference:
```powershell
./gradlew testDebugUnitTest --info
```

---

## 5. Dataset Governance and Privacy Policy

This project strictly adheres to Indonesian Personal Data Protection legislation (UU PDP No. 27/2022) and international research ethics:
- **Zero Raw Media in Version Control**: No raw, unblurred, or privacy-sensitive images or video files are permitted in this Git repository. All media directories (`raw/`, `staging/`, dataset partitions) are excluded via `.gitignore`.
- **Public Space Privacy Filtering**: Any field-collected imagery containing readable vehicle license plates or identifiable human faces must undergo multi-stage automated face/plate blurring before entering any shared training set.
- **Separation of Benchmarks**: The original legacy test data is quarantined in `prepared_v1/original_test/` and is strictly prohibited from being used for hyperparameter tuning or model selection.
- **Zero-Leakage Splitting**: Splits must be grouped strictly by base scene roots (`root_family`) to ensure no augmented variation of an image crosses between training, validation, and testing partitions.

---

## 6. Model Training Workflow

Training is executed via Google Colab on a Tesla T4 GPU (or locally on a CUDA-capable GPU):

1. **Dataset Packaging**: The prepared dataset is packaged into `store/DataSet/prepared_v1.zip` for single-archive upload.
2. **Notebook Staging**: Open `store/DataSet/prepared_v1/train_indoor_colab.ipynb` in Google Colab.
3. **Mandatory Smoke Test Gate**:
   - Run 1-epoch smoke test on `data_natural_colab.yaml`.
   - Run 1-epoch smoke test on `data_balanced_colab.yaml`.
   - Confirm all 5 classes load and validation/test paths are verified identical.
   - If either smoke test fails, execution halts immediately.
4. **Full 50-Epoch Sequential Execution**:
   - Experiment 1: Natural baseline (`data_natural_colab.yaml`).
   - Experiment 2: Balanced intervention (`data_balanced_colab.yaml`).
5. **Evaluation**: Both models are evaluated on the identical zero-leakage test set (`test/`) and post-hoc evaluated on `original_test/`.
6. **Artifact Export**: Model weights (`best.pt`), training curves, and confusion matrices are exported. Mobile TFLite INT8 conversion is performed post-evaluation.

---

## 7. License and Acknowledgments

This project is developed as an engineering initiative for the Fifth Semester Soft Computing and Deep Learning curriculum, targeting applied edge-AI assistance for visually impaired individuals.

All architectural decisions, session logs, and technical notes are documented in the internal `obsidian/` knowledge base.
