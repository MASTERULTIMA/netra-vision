# NETRA-VISION (canonical Flutter app)

Assistive camera app for people with visual disabilities. This folder is the product app of NETRA-VISION (Flutter, Android). See the [project README](../README.md) for the overview and [`docs/`](../docs/) for diagrams.

NETRA-VISION is a supplementary aid. It does not replace the white cane, a guide dog, or orientation and mobility training, and it is not validated for independent mobility.

## Status (2026-11-07)

| Item | State |
| :-- | :-- |
| Detector contract, modes, pre- and post-processing | Implemented in Dart (`lib/detection/`) |
| On-device runtime | `flutter_litert` 3.9.4: LiteRT interpreter, CPU only (`lib/detection/litert_backend.dart`) |
| Packaged model | `assets/models/coco_yolo11n_baseline_fp32.tflite` (FP32, 10.8 MB). Official YOLO11n COCO weights, exported unchanged. SHA-256 is checked at load. Labelled **BASELINE COCO YOLO11n, BELUM DIVALIDASI** |
| Host tests | 217 tests pass (`flutter test`), including the real LiteRT interpreter on the host CPU against the PyTorch reference, and a factuality gate over every spoken scan sentence |
| Android | Debug APK builds. On an x86_64 emulator, the detector loads and live-camera scans run end to end (no COCO object in the virtual room), also in airplane mode. A positive result through the app screen was shown only with the labelled test-image input. On-device parity test passes |
| Real phone | A screen recording (reviewed 2026-11-07) shows install and use of an earlier build; the current build is not yet re-tested there |
| Phone latency, TalkBack, field validation | **Not done** |
| Hazards (potholes, stairs, doors, ...) | Unavailable and listed as such. The pothole model stays gated |

## Run it

Requirements: Flutter (Dart SDK ^3.11), JDK 17, Android SDK. Download the model first (see "The model file is not in Git" below).

```bash
flutter pub get
flutter test                                   # host tests, incl. real LiteRT
flutter build apk --debug --target-platform android-arm64,android-x64
adb install -r build/app/outputs/flutter-apk/app-debug.apk
```

Or `flutter run -d <device>` with a phone or emulator connected. Detector selection:

```
flutter run                                          # COCO YOLO11n baseline (real model, on-device)
flutter run --dart-define=NETRA_DETECTOR=simulation  # labelled SIMULASI, fixed example, ignores the camera
```

A detector that fails to load is shown and spoken as unavailable. It is never replaced by the simulation. Debug and profile builds write one `NETRA_DETECTOR` line at start and one `NETRA_SCAN` line per scan to the local device log (`adb logcat -s flutter`). These lines hold class names, boxes and timings, never images. Release builds write nothing.

On-device parity check (debug build installed on a device or emulator):

```bash
MSYS_NO_PATHCONV=1 ADB=adb bash tool/on_device/push_fixtures.sh <serial>
flutter test integration_test/on_device_litert_test.dart -d <serial>
```

Note that `flutter test integration_test/...` rebuilds `build/app/outputs/flutter-apk/app-debug.apk` with the test entry point. Rebuild the app APK afterwards.

## Test-image input (debug and profile builds only)

When no phone camera can see suitable objects, the camera can be replaced by one image file on the device to show the rest of the app path (detector, result card, speech) with a known picture:

```bash
MSYS_NO_PATHCONV=1 ADB=adb bash tool/on_device/push_fixtures.sh <serial>
MSYS_NO_PATHCONV=1 flutter build apk --debug --dart-define=NETRA_TEST_IMAGE=/data/user/0/com.example.netra_vision/files/netra_fixtures/oi_0588003ad9bf9122.jpg
```

The screen then shows an orange panel "GAMBAR UJI — BUKAN KAMERA LANGSUNG", and every spoken result starts with it. Release builds ignore the setting. Results obtained this way are fixture results, not live-camera results. On Windows Git Bash, `MSYS_NO_PATHCONV=1` is required, otherwise the device path is rewritten (the app then reports the file as missing).

## Scan log and latency

Debug and profile builds write one line per scan to the device log (`adb logcat -s flutter`), for example:

```
NETRA_SCAN source=PluginCameraService mode=navigation ... capture_ms=... inference_ms=... detect_ms=... scan_ms=... n=3 chair:0.898@...
```

`capture_ms` is the camera photo, `inference_ms` the model only, `detect_ms` decoding + preprocessing + inference + post-processing, and `scan_ms` the start of the scan to the result on screen (before speech). Emulator timings are not phone timings.

## Screen layout (since 2026-11-07)

- **Portrait:** a slim top strip (title, model label, safety notice), then the camera preview as the main area with nothing drawn over it, then a control panel (pinned mode buttons; status, notices, result, mode controls and explanations scroll below them), then the scan button.
- **Landscape:** preview on the left, controls on the right.
- **Cari Barang:** the item buttons appear only in this mode, as one sideways-scrolling row.
- **Test-image mode:** the "GAMBAR UJI — BUKAN KAMERA LANGSUNG" strip is shown above the picture.


## What is spoken (since 2026-11-07)

- A scan is spoken only when the detector found a matching object (Navigation: a listed class; Cari Barang: the chosen item) and the sentence passes the factuality gate.
- When nothing matches, the result card shows it, but nothing is said and the card is not announced by a screen reader. An empty scan is not evidence that something is absent.
- Problems are still spoken: camera permission, camera failure, capture or detection failure, detector unavailable, no item chosen, and a sentence rejected by the gate.

## Indonesian voice

The app speaks Indonesian only. On Android, `TtsService`:
1. selects an installed, offline Indonesian voice (`id-*` or `in-*`), first on the default engine and then on Google's engine;
2. sets it explicitly with `setLanguage('id-ID')` and `setVoice`.

If no such voice exists, the app does not speak and shows "Suara Bahasa Indonesia belum terpasang ...". It never falls back to an English voice. Install the voice in Android Settings > Text-to-speech output > (gear icon of Google's engine) > Install voice data > Indonesian (Indonesia). Debug builds log the choice as `NETRA_TTS` (`adb logcat -s flutter`).
## Spoken results are checked

Every scan sentence passes `lib/explain/fact_gate.dart` against the verified detections of that scan before it is spoken. It is rejected if it states safety, a free path, a distance or a movement instruction, names an object the detector did not report, names a hazard no model detects, or omits "kemungkinan". The fixed disclaimer "Ini bukan tanda jalur aman" is the only exemption. A rejected sentence is replaced by a neutral message. No language model is part of the app.

## The model file is not in Git

The root `.gitignore` excludes `*.tflite`, so a fresh copy of the repository has no model. The app then reports "Detektor tidak tersedia" (`model_missing`) and invents nothing.

**Download it** from the latest GitHub Release and place it in `assets/models/`:

```bash
gh release download --repo MASTERULTIMA/netra-vision --pattern '*.tflite' --dir assets/models
```

**Or recreate it:**

- Run `tool/model_export/export_coco_litert.py` on Linux x86_64 (WSL works); the package list is in `tool/model_export/requirements_wsl_export_freeze.txt`. The export and fixture scripts still contain paths from the original development workspace; adjust them to your checkout.
- Copy the result to `assets/models/coco_yolo11n_baseline_fp32.tflite`.
- The descriptor pins its SHA-256 `6685a0ce9768b4b860e9976f4c059eb3cc240bf970b00b2350e00539a63217ac`. A different file is refused.

**Licence:** `yolo11n.pt` and files exported from it are AGPL-3.0 (Ultralytics). This repository is therefore licensed AGPL-3.0 (see [`LICENSE`](../LICENSE)), and the model and APK in the Release are distributed under the same licence.

## Navigation demo: engineering prototype (debug builds only, since 2026-12-10)

Debug and profile builds show **DEMO NAVIGASI (DEBUG, TIM)** under the safety notice. Release builds never show it. The screen shows walkable-surface segmentation from the SANPO-trained R2 model (`lib/segmentation/`, separate from YOLO):

- an overlay with four classes: walkable / blocked / edge / not judged;
- three near zones (left, centre, right) in the lower third of the frame;
- the model identity and a time stamp.

It has three sources:

- **Replay**: maps computed offline for a development clip.
- **Live LiteRT**: the same photos, re-run on the device.
- **Live camera**: the camera image stream feeds the model continuously. About 4.4 fps was measured on a Galaxy S24 Ultra in a debug build. While the demo is open, the main screen hands the camera over and reopens it when you go back.

Rules for this screen:

- It is a visual display for the team only. Nothing is spoken, and no prediction is shown as walking guidance or as a safe path.
- Field validation is Pilot S0, not this demo.
- Known failures: carpet is marked blocked, steps are missed, and some walls are marked walkable.
- The R2 weights and the replay pack are local only; see `assets/nav_demo/README.md`.

## Modes

- **Navigasi**: one photo per tap, or an optional automatic scan every 3 s. Names COCO objects from a fixed list of 23 classes (people, vehicles, street furniture, animals including cows and horses, indoor furniture) with a coarse left, centre or right position. It never says that a path is clear or safe and does not estimate distance.
- **Cari Barang**: the user picks one of ten items (bottle, cup or glass, phone, remote, book, laptop, backpack, handbag, umbrella, scissors), takes a photo, and hears whether the item is visible in that photo. "Cangkir atau gelas" accepts both COCO `cup` and `wine glass`. It refuses to run on the simulation.
- **Bahaya Khusus**: lists hazards the app cannot detect (doors, stairs and drop-offs, potholes, bollards, tactile paving, overhead obstacles, surface condition, keys and wallets). Nothing runs in this mode.

## Tests and fixtures

| File | Checks |
| :-- | :-- |
| `test/model_parity_test.dart` | Dart decoder, NMS, letterbox restoration and preprocessing against Ultralytics 8.4.182 reference outputs from the source checkpoints |
| `test/litert_runtime_test.dart` | The packaged `.tflite` in the real LiteRT interpreter (Windows library bundled in `flutter_litert`), the full `YoloDetector`, and the same references. Same classes; score within 0.02; box within 2 px |
| `integration_test/on_device_litert_test.dart` | The same comparison on an Android device, with the model loaded from the app bundle |

Fixtures in `test/fixtures/` are regenerated with `tool/model_parity/generate_parity_fixtures.py` (Python with Ultralytics 8.4.182). That script no longer overwrites the descriptor once it names an exported model. Image attribution is in `test/fixtures/ATTRIBUTION.md`.

## Privacy

- Photos are processed in memory. The temporary file written by the camera plugin is deleted right after it is read.
- The app code makes no network calls and does not upload or keep images. Inference runs on the device CPU.
- A camera scan was completed on the emulator in airplane mode.
- The debug APK lists `INTERNET`, from Flutter's debug-only manifest. The merged **release** manifest (checked 2026-11-07 with `gradlew :app:processReleaseManifest`, no release APK built) has no `INTERNET`, but lists `CAMERA`, `RECORD_AUDIO` (camera_android_camerax; the app never records audio), `READ_EXTERNAL_STORAGE` (plugin manifest) and `ACCESS_NETWORK_STATE` (androidx.media3). Removing the unused ones is an owner decision before any release.
- Offline operation has not been verified on a real phone.
