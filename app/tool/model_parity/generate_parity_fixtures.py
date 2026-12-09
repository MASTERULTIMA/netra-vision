"""Generate reference fixtures that let the Dart detector pipeline be checked against the source checkpoints.

What it produces (all inside store/App/netra_vision/test/fixtures/):
  images/*.jpg                     small fixed sample images (downscaled copies, see ATTRIBUTION.md)
  images/exif_orientation_6.jpg    synthetic image (no third-party content) stored landscape with EXIF orientation 6
  images/no_exif.jpg               same synthetic pixels without EXIF
  model_parity/<model>__<image>.json
      - Ultralytics square letterbox parameters (imgsz 640, auto=False, pad 114, as used for TFLite export)
      - seeded samples of the preprocessed input tensor (RGB, 0..1, HWC) for preprocessing parity
      - the raw model output (1 x (4+nc) x 8400) for every anchor whose best class score >= SPARSE_MIN_SCORE
        (anchors below that can never pass the 0.40 confidence threshold, so they are stored as zeros)
      - reference detections after Ultralytics non_max_suppression + scale_boxes, in original-image pixels
And the app model descriptor assets/models/coco_yolo11n_baseline.json (class names read from the checkpoint).

Reads only: the two checkpoints and four images. Nothing is downloaded. Runs on CPU in float32.
Run: D:\\Documents\\S5\\SC\\envs\\netra_yolo\\Scripts\\python.exe generate_parity_fixtures.py
"""
import hashlib, io, json, random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

APP = Path(__file__).resolve().parents[2]
FIX = APP / "test" / "fixtures"
G = Path(r"D:/Documents/S5/SC/Project/googlecolab")
COCO_PT = G / "NETRA_VISION_Indoor_Comparison_v2" / "downloads" / "yolo11n.pt"
COCO_SHA = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
POTHOLE_PT = G / "NETRA_VISION_Pothole_UGM_v1" / "runs" / "yolo11n_pothole_v1_s0" / "weights" / "best.pt"
POTHOLE_SHA = "1286a21e00f564c1510411354cdc698b0d9013057f75c11bd014015b5d990f79"
OI = G / "NETRA_VISION_Indoor_OpenImages_v1"
SOURCES = {  # fixture name -> (source path, maximum side after downscaling)
    "oi_10d72fcb951b4afb": (OI / "data" / "oi_indoor_v1" / "images" / "test" / "10d72fcb951b4afb.jpg", 800),
    "oi_1a4bd8e3c04cedce": (OI / "data" / "oi_indoor_v1" / "images" / "test" / "1a4bd8e3c04cedce.jpg", 500),
    "oi_0588003ad9bf9122": (OI / "data" / "oi_indoor_v1" / "images" / "test" / "0588003ad9bf9122.jpg", 640),
    "ugm_test_0081_f12": (G / "NETRA_VISION_Pothole_UGM_v1" / "data" / "pothole_ugm_v1" / "images" / "test" / "ugm_test_0081_f12.jpg", 640),
}
IMGSZ, CONF, IOU, MAX_DET = 640, 0.40, 0.45, 300
SPARSE_MIN_SCORE = 0.01
SAMPLES = 3000


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")), encoding="utf-8")


def make_images():
    out = {}
    d = FIX / "images"
    d.mkdir(parents=True, exist_ok=True)
    for name, (src, side) in SOURCES.items():
        im = Image.open(src).convert("RGB")
        im.thumbnail((side, side), Image.BILINEAR)
        p = d / f"{name}.jpg"
        im.save(p, quality=90)  # saved without EXIF
        out[name] = p
    # synthetic EXIF fixture: 64 x 32 stored, red block at stored top-left, blue block at stored bottom-right
    a = np.full((32, 64, 3), 128, np.uint8)
    a[:8, :8] = (255, 0, 0)
    a[-8:, -8:] = (0, 0, 255)
    im = Image.fromarray(a)
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90 degrees clockwise to display
    im.save(d / "exif_orientation_6.jpg", quality=95, exif=exif.tobytes())
    im.save(d / "no_exif.jpg", quality=95)
    return out


def run(model_pt, model_sha, model_id, images):
    assert sha(model_pt) == model_sha, model_pt
    yolo = YOLO(str(model_pt))
    net = yolo.model.float().eval()
    names = [yolo.names[i] for i in range(len(yolo.names))]
    lb = LetterBox(new_shape=(IMGSZ, IMGSZ), auto=False, scaleup=True, center=True, padding_value=114)
    for name, path in images.items():
        bgr = np.ascontiguousarray(np.asarray(Image.open(path).convert("RGB"))[..., ::-1])  # same as cv2.imread
        h0, w0 = bgr.shape[:2]
        params = lb.get_params({"img": bgr})
        lbimg = lb(image=bgr)
        rgb = lbimg[..., ::-1].astype(np.float32) / 255.0  # HWC RGB 0..1 (TFLite layout)
        x = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None]
        with torch.no_grad():
            raw = net(x)
        raw = raw[0] if isinstance(raw, (list, tuple)) else raw
        assert raw.shape == (1, 4 + len(names), 8400), raw.shape
        det = non_max_suppression(raw.clone(), conf_thres=CONF, iou_thres=IOU, max_det=MAX_DET)[0]
        det[:, :4] = scale_boxes((IMGSZ, IMGSZ), det[:, :4], (h0, w0))
        r = raw[0].numpy()
        best = r[4:].max(0)
        keep = np.where(best >= SPARSE_MIN_SCORE)[0]
        rng = random.Random(f"{model_id}|{name}")
        pts = []
        for _ in range(SAMPLES):
            yy, xx, cc = rng.randrange(IMGSZ), rng.randrange(IMGSZ), rng.randrange(3)
            pts.append([yy, xx, cc, round(float(rgb[yy, xx, cc]), 6)])
        write_json(FIX / "model_parity" / f"{model_id}__{name}.json", {
            "generator": "tool/model_parity/generate_parity_fixtures.py",
            "model_id": model_id, "checkpoint_sha256": model_sha, "class_names": names,
            "image": f"images/{name}.jpg", "image_sha256": sha(path), "orig_width": w0, "orig_height": h0,
            "imgsz": IMGSZ,
            "letterbox": {"ratio": params["ratio"][0], "new_unpad_width": params["new_unpad"][0], "new_unpad_height": params["new_unpad"][1],
                          "pad_left": params["left"], "pad_top": params["top"], "pad_value": 114},
            "conf_threshold": CONF, "iou_threshold": IOU, "max_det": MAX_DET,
            "output_shape": list(raw.shape), "box_units": "input_pixels_xywh",
            "sparse_anchors": {"min_best_score": SPARSE_MIN_SCORE, "indices": keep.tolist(),
                               "values": [[round(float(v), 6) for v in r[:, i]] for i in keep]},
            "reference_detections": [{"class_index": int(c), "class_name": names[int(c)], "score": round(float(s), 6),
                                      "x1": round(float(b[0]), 4), "y1": round(float(b[1]), 4), "x2": round(float(b[2]), 4), "y2": round(float(b[3]), 4)}
                                     for *b, s, c in det.tolist()],
            "preprocess_samples": {"layout": "HWC_RGB_0to1", "points_y_x_c_value": pts,
                                   "channel_mean": [round(float(rgb[..., c].mean()), 6) for c in range(3)]},
        })
        print(model_id, name, "anchors kept", len(keep), "detections", len(det))
    return names


def main():
    images = make_images()
    coco_names = run(COCO_PT, COCO_SHA, "coco-yolo11n-baseline", images)
    run(POTHOLE_PT, POTHOLE_SHA, "pothole-ugm-yolo11n-v1", {"ugm_test_0081_f12": images["ugm_test_0081_f12"]})
    desc_path = APP / "assets" / "models" / "coco_yolo11n_baseline.json"
    if desc_path.exists() and json.loads(desc_path.read_text(encoding="utf-8")).get("model_file"):
        # Since 2026-11-06 the descriptor names an exported model (tool/model_export/export_coco_litert.py);
        # do not overwrite its export, model and tensor fields with the pre-export template below.
        print("descriptor already names an exported model; left unchanged")
        return
    write_json(desc_path, {
        "detector_id": "coco-yolo11n-baseline",
        "status": "baseline_unvalidated",
        "description": "Official Ultralytics YOLO11n COCO weights, used unchanged as an internal baseline. Not validated on NETRA-VISION chest-camera data.",
        "source_checkpoint": {"file": "yolo11n.pt", "sha256": COCO_SHA, "license": "AGPL-3.0 (Ultralytics)"},
        "export": {"status": "not_exported", "format": "litert (.tflite)", "reason": "Ultralytics 8.4.182 LiteRT export runs only on Linux x86 or macOS and needs litert-torch and ai-edge-litert; the Flutter inference runtime is not installed either (owner approval needed)"},
        "model_file": None, "model_sha256": None,
        "input": {"width": IMGSZ, "height": IMGSZ, "layout": "NCHW", "color": "RGB", "normalize": "0..1", "letterbox": True, "pad_value": 114,
                  "note": "Ultralytics 8.4.182 maps format=tflite to LiteRT (litert_torch), which traces the PyTorch NCHW graph; confirm against the exported model's input shape before packaging"},
        "output": {"layout": "1x(4+nc)x8400", "box_units": "normalized_xywh", "note": "Ultralytics LiteRT export divides xywh by the input size (_NormalizeCoords)"},
        "thresholds": {"confidence": CONF, "iou": IOU, "max_det": MAX_DET, "source": "FR-2.3 specification values; not tuned on NETRA-VISION data"},
        "class_names": coco_names,
    })


if __name__ == "__main__":
    main()
