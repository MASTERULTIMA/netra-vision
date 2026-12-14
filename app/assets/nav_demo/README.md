# Navigation demo replay pack (local only)

This folder holds the replay pack for the debug navigation demo. Its contents are **not committed**:

- `photos/`: frames from the owner's development clip. The clip shows a time and place overlay, so it stays local.
- `maps/` and `index.json`: R2 segmentation maps and near-zone figures for those frames.

The pack is built locally with `13_build_app_nav_demo_pack.py`, which is part of the SANPO replay prototype and runs the unchanged offline pipeline. The R2 weights (`assets/models/sanpo_seg_v1_R2_portrait_320x480_fp32.tflite`, sha256 `6c6e2a47…`) are also local only: their licence for an app build has not been cleared.

Without these files the app still builds:

- the demo screen reports that the replay pack is missing;
- the live LiteRT and live camera modes report that the model is unavailable;
- the tests that need the files are skipped.

The navigation demo is an **engineering prototype** for debug builds only. It is a visual display for the team: nothing is spoken, and no prediction is shown as walking guidance or as a safe path.
