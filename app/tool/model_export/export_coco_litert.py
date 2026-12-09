"""Export the COCO YOLO11n baseline to LiteRT (.tflite) and check it against the PyTorch checkpoint.

Runs on Linux x86_64 only (Ultralytics 8.4.182 LiteRT export requirement); on this project it runs in the
local WSL Ubuntu-24.04 distro. Nothing is uploaded. The source checkpoint is copied into WORK and is never
modified in place.

Steps
  1. Copy yolo11n.pt into WORK and verify its SHA-256.
  2. YOLO(...).export(format="litert", imgsz=640), FP32, batch 1, no embedded NMS.
  3. Read the .tflite with ai_edge_litert: input/output tensor names, shapes and types.
  4. For each COCO parity fixture image of the app: same Ultralytics letterbox input to PyTorch and LiteRT;
     compare the raw outputs (LiteRT boxes x 640 vs PyTorch boxes, class scores) and the detections after
     Ultralytics non_max_suppression + scale_boxes against the fixture's reference detections.
  5. Write export_report.json next to the .tflite.

Usage (inside WSL):
  ~/netra_export/.venv/bin/python export_coco_litert.py --app /mnt/d/Documents/S5/SC/Project/store/App/netra_vision \
      --checkpoint /mnt/d/Documents/S5/SC/Project/googlecolab/NETRA_VISION_Indoor_Comparison_v2/downloads/yolo11n.pt \
      --work ~/netra_export/coco_yolo11n
"""
import argparse, hashlib, json, os, platform, shutil, sys
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")  # never pip-install during export

import numpy as np
import torch
from PIL import Image
import ultralytics
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

COCO_SHA = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
IMGSZ, CONF, IOU, MAX_DET = 640, 0.40, 0.45, 300


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", required=True, type=Path)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    a = ap.parse_args()
    work = a.work.expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    pt = work / "yolo11n.pt"
    if not pt.exists():
        shutil.copy2(a.checkpoint, pt)
    assert sha(a.checkpoint) == COCO_SHA, "source checkpoint hash mismatch"
    assert sha(pt) == COCO_SHA, "working copy hash mismatch"

    out = Path(YOLO(str(pt)).export(format="litert", imgsz=IMGSZ, batch=1, device="cpu", half=False, int8=False, nms=False))
    print("exported", out, out.stat().st_size)

    from ai_edge_litert.interpreter import Interpreter
    interp = Interpreter(model_path=str(out), num_threads=1)
    interp.allocate_tensors()
    inp, outp = interp.get_input_details(), interp.get_output_details()
    assert len(inp) == 1 and len(outp) == 1, (inp, outp)
    in_shape, out_shape = [int(v) for v in inp[0]["shape"]], [int(v) for v in outp[0]["shape"]]
    print("input", in_shape, inp[0]["dtype"], "output", out_shape, outp[0]["dtype"])

    yolo = YOLO(str(pt))
    net = yolo.model.float().eval()
    names = [yolo.names[i] for i in range(len(yolo.names))]
    lb = LetterBox(new_shape=(IMGSZ, IMGSZ), auto=False, scaleup=True, center=True, padding_value=114)
    nchw = in_shape == [1, 3, IMGSZ, IMGSZ]
    assert nchw or in_shape == [1, IMGSZ, IMGSZ, 3], in_shape

    fixtures = sorted((a.app / "test" / "fixtures" / "model_parity").glob("coco-yolo11n-baseline__*.json"))
    results, worst_box, worst_score = [], 0.0, 0.0
    for fx_path in fixtures:
        fx = json.loads(fx_path.read_text())
        img_path = a.app / "test" / "fixtures" / fx["image"]
        assert sha(img_path) == fx["image_sha256"], img_path
        bgr = np.ascontiguousarray(np.asarray(Image.open(img_path).convert("RGB"))[..., ::-1])
        h0, w0 = bgr.shape[:2]
        rgb = lb(image=bgr)[..., ::-1].astype(np.float32) / 255.0
        chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))[None]
        with torch.no_grad():
            ref = net(torch.from_numpy(chw))
        ref = (ref[0] if isinstance(ref, (list, tuple)) else ref).numpy()
        interp.set_tensor(inp[0]["index"], chw if nchw else np.ascontiguousarray(rgb[None]))
        interp.invoke()
        lit = interp.get_tensor(outp[0]["index"]).copy()
        assert lit.shape == ref.shape, (lit.shape, ref.shape)
        lit_px = lit.copy()
        lit_px[:, :4] *= IMGSZ  # LiteRT export normalises xywh by the input size
        # compare only anchors that matter (best class score >= 0.05 in either output)
        best = np.maximum(ref[0, 4:].max(0), lit[0, 4:].max(0))
        idx = np.where(best >= 0.05)[0]
        box_diff = float(np.abs(lit_px[0, :4, idx] - ref[0, :4, idx]).max()) if len(idx) else 0.0
        score_diff = float(np.abs(lit[0, 4:] - ref[0, 4:]).max())
        worst_box, worst_score = max(worst_box, box_diff), max(worst_score, score_diff)
        det = non_max_suppression(torch.from_numpy(lit_px), conf_thres=CONF, iou_thres=IOU, max_det=MAX_DET)[0]
        det[:, :4] = scale_boxes((IMGSZ, IMGSZ), det[:, :4], (h0, w0))
        got = [{"class_name": names[int(c)], "score": round(float(s), 6), "x1": round(float(b[0]), 3), "y1": round(float(b[1]), 3),
                "x2": round(float(b[2]), 3), "y2": round(float(b[3]), 3)} for *b, s, c in det.tolist()]
        refd = fx["reference_detections"]
        same_classes = [g["class_name"] for g in got] == [r["class_name"] for r in refd]
        max_corner = max([abs(g[k] - r[k]) for g, r in zip(got, refd) for k in ("x1", "y1", "x2", "y2")] or [0.0])
        max_dscore = max([abs(g["score"] - r["score"]) for g, r in zip(got, refd)] or [0.0])
        results.append({"fixture": fx_path.name, "anchors_compared": int(len(idx)), "max_box_diff_px_640": round(box_diff, 4),
                        "max_class_score_diff": round(score_diff, 6), "detections_litert": got,
                        "reference_count": len(refd), "same_classes_in_order": same_classes,
                        "max_corner_diff_px": round(max_corner, 4), "max_score_diff": round(max_dscore, 6)})
        print(fx_path.name, "dets", len(got), "ref", len(refd), "same", same_classes, "corner", round(max_corner, 3), "score", round(max_dscore, 5))

    report = {
        "generator": "tool/model_export/export_coco_litert.py",
        "source_checkpoint": {"file": "yolo11n.pt", "sha256": COCO_SHA, "license": "AGPL-3.0 (Ultralytics)"},
        "export": {"format": "litert", "file": out.name, "sha256": sha(out), "bytes": out.stat().st_size, "imgsz": IMGSZ,
                   "precision": "fp32", "nms_in_graph": False},
        "tensors": {"input_shape": in_shape, "input_dtype": str(inp[0]["dtype"]), "output_shape": out_shape, "output_dtype": str(outp[0]["dtype"])},
        "versions": {"python": sys.version.split()[0], "platform": platform.platform(), "ultralytics": ultralytics.__version__,
                     "torch": torch.__version__},
        "parity_vs_pytorch": {"fixtures": results, "worst_box_diff_px_640": round(worst_box, 4), "worst_class_score_diff": round(worst_score, 6),
                              "all_same_classes": all(r["same_classes_in_order"] for r in results)},
    }
    try:
        import ai_edge_litert, litert_torch
        report["versions"].update({"ai_edge_litert": getattr(ai_edge_litert, "__version__", "?"), "litert_torch": litert_torch.__version__})
    except Exception as e:  # versions are informative only
        report["versions"]["note"] = str(e)
    (out.parent / "export_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("export", "tensors")}, indent=2))
    print("worst box diff", worst_box, "worst score diff", worst_score)


if __name__ == "__main__":
    main()
