# NETRA-VISION

**An offline, on-device camera assistant that tells blind and low-vision users, in Indonesian, what objects are around them.**

NETRA-VISION runs a YOLO11n object detector directly on an Android phone. The user points the phone (or wears it on the chest) and taps to scan. The app names the objects it found and where they are (left, centre or right), in spoken Indonesian. No image leaves the phone, and no internet connection is needed.

> NETRA-VISION is a supplementary aid. It does **not** replace the white cane, a guide dog, or orientation and mobility training, and it is not validated for independent mobility.

## The problem

Many people in Indonesia live with visual impairment. Camera assistants often need a network connection or upload photos to a server, and a spoken answer can easily claim things the model cannot know, such as "the path is clear", which is dangerous for someone relying on it.

## What the app does

| Mode | What it does |
| :-- | :-- |
| **Navigasi** | One photo per tap, or an automatic scan every 3 s. Names objects from 23 COCO classes (people, vehicles, street furniture, animals, furniture) with a coarse left/centre/right position. |
| **Cari Barang** (find my item) | The user picks one of ten items (bottle, cup or glass, phone, remote, book, laptop, backpack, handbag, umbrella, scissors) and hears whether it is visible in the photo. |
| **Bahaya Khusus** (special hazards) | Lists the hazards the app *cannot* detect yet (doors, stairs, potholes, tactile paving, ...), so users are not misled. |

What makes it safe to rely on:

- **Fully offline.** LiteRT (TFLite) inference on the phone CPU. Photos are processed in memory and the camera's temporary file is deleted right after reading. The app code makes no network calls.
- **A factuality gate on every spoken sentence** ([`fact_gate.dart`](app/lib/explain/fact_gate.dart)). A sentence is rejected if it claims safety, a free path, a distance or a movement instruction, or names an object the detector did not report. There is no language model in the app.
- **Indonesian voice only.** If no offline Indonesian voice is installed, the app shows a message instead of falling back to English.
- **Honest failure.** If the model fails to load, the app says the detector is unavailable. It never substitutes a fake result.
- **Model integrity.** The packaged model's SHA-256 is checked at load.

## Try it

1. Download `app-debug.apk` from the [latest Release](https://github.com/MASTERULTIMA/netra-vision/releases/latest) and install it on an Android phone.
2. Install the Indonesian offline voice: Android Settings > Text-to-speech output > Google engine settings > Install voice data > Indonesian (Indonesia).
3. Open the app, allow camera access, choose a mode and tap **PINDAI SEKITAR**.

To build from source, see [`app/README.md`](app/README.md). The model file is not in Git; it is attached to the Release.

## How it works

```
Camera photo ─► letterbox + normalise ─► YOLO11n (LiteRT, CPU) ─► decode + NMS
      ─► mode filter (Navigasi / Cari Barang) ─► left/centre/right position
      ─► Indonesian sentence ─► factuality gate ─► offline Indonesian TTS
```

- **App:** Flutter (Android), `camera`, `flutter_litert` 3.9.4, `flutter_tts`.
- **Model:** official YOLO11n COCO weights exported to FP32 TFLite (10.8 MB), with parity tests against the PyTorch reference (same classes, score within 0.02, box within 2 px).
- **Tests:** host tests run the real LiteRT interpreter, plus an on-device integration test.

## Research behind it

The [`ml/`](ml/) folder holds the deep learning work, as six self-contained notebooks:

| Notebook | Result |
| :-- | :-- |
| `00_Arsitektur_YOLO11n` | YOLO11n rebuilt from scratch in PyTorch; the official weights load and outputs match. |
| `01_Segmentasi_SANPO` | MobileNetV3 + LR-ASPP walkable-surface segmentation on SANPO (ImageNet vs random init). Groundwork for navigation; not in the app. |
| `02_Pothole_YOLO11n` | Pothole detection, mAP50 0.952 on test. Test photos are top-down, so it is not yet validated for a chest camera and stays out of the app. |
| `03_Indoor_OpenImages_YOLO11n` | Fine-tuning on Open Images chair/couch/bed gave no measurable gain over COCO (mean AP50 0.672 vs 0.675; all 95% bootstrap CIs contain 0). The app keeps the COCO model. |
| `04_Pintu_YOLO11n` | Door detection, AP50 0.481. Did not pass the acceptance criteria, so it is not shipped. |
| `05_Studi_Kasus_Indoor_Lama` | A case study in label errors: metrics looked fine, but the labels were wrong. |

We report negative results too: a model only enters the app if it passes its criteria.

![A/B: COCO vs fine-tuned](docs/diagrams/yolo11n-ab-delta-ap50-ci.svg)

## Roadmap

```
Data SANPO ✓ ─► Segmentation model ✓ ─► Export + offline replay ✓ ─► Pilot S0 (now) ─► Data v1 ─► Shadow mode ─► Navigation
```

1. **Pilot S0:** chest-camera recordings from Indonesian sidewalks, human-labelled, to test whether the segmentation model transfers.
2. **v1:** at least 800 frames from 6 locations, retrain, evaluate on held-out data.
3. **Shadow mode in the app:** the navigation model runs and logs but stays silent; latency and thermal tests on phones.
4. **Review with O&M instructors and blind users** before any navigation guidance is spoken.

More diagrams are in [`docs/diagrams/`](docs/diagrams/) (camera geometry, testing plan, risk matrix).

## Repository layout

```
app/    Flutter Android app (product)
ml/     Training and evaluation notebooks, sources, dataset scripts and metadata
docs/   Diagrams
```

Datasets, recordings and trained weights other than the app model are not in this repository, for privacy (UU PDP No. 27/2022) and dataset licence reasons. Dataset sources and licences are listed in [`ml/dataset/metadata/sources.csv`](ml/dataset/metadata/sources.csv).

## Licence

AGPL-3.0, because the app ships a model exported from Ultralytics YOLO11n (AGPL-3.0). See [`LICENSE`](LICENSE). Test image attribution: [`app/test/fixtures/ATTRIBUTION.md`](app/test/fixtures/ATTRIBUTION.md).
