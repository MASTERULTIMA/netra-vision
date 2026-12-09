"""Export any Ultralytics YOLO detection checkpoint to FP32 LiteRT and check it against the PyTorch checkpoint.

Generalised on 2026-11-07 from export_coco_litert.py (which stays as the record of the COCO export). Linux x86_64 only
(Ultralytics 8.4.182 LiteRT requirement); on this project it runs in the local WSL Ubuntu-24.04 distro. Nothing is
uploaded; the source checkpoint is copied into WORK and never modified.

For every image in --images: same Ultralytics square letterbox (640, pad 114) input to PyTorch and LiteRT; the raw
outputs are compared (LiteRT xywh x 640 vs PyTorch) and so are the detections after non_max_suppression(conf 0.40,
IoU 0.45) + scale_boxes. Writes <work>/export_report.json.

Usage (inside WSL):
  ~/netra_export/.venv/bin/python export_yolo_litert.py --checkpoint /mnt/d/.../best.pt --sha256 <hex> \
      --work ~/netra_export/door_v1 --images /mnt/d/.../a.jpg /mnt/d/.../b.jpg
"""
import argparse, hashlib, json, os, platform, shutil, sys
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "False")

import numpy as np
import torch
from PIL import Image
import ultralytics
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

IMGSZ, CONF, IOU, MAX_DET = 640, 0.40, 0.45, 300


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--images", required=True, nargs="+", type=Path)
    a = ap.parse_args()
    work = a.work.expanduser().resolve(); work.mkdir(parents=True, exist_ok=True)
    pt = work / a.checkpoint.name
    assert sha(a.checkpoint) == a.sha256, "source checkpoint hash mismatch"
    if not pt.exists():
        shutil.copy2(a.checkpoint, pt)
    assert sha(pt) == a.sha256, "working copy hash mismatch"
    out = Path(YOLO(str(pt)).export(format="litert", imgsz=IMGSZ, batch=1, device="cpu", half=False, int8=False, nms=False))

    from ai_edge_litert.interpreter import Interpreter
    interp = Interpreter(model_path=str(out), num_threads=1); interp.allocate_tensors()
    inp, outp = interp.get_input_details(), interp.get_output_details()
    in_shape, out_shape = [int(v) for v in inp[0]["shape"]], [int(v) for v in outp[0]["shape"]]
    yolo = YOLO(str(pt)); net = yolo.model.float().eval()
    names = [yolo.names[i] for i in range(len(yolo.names))]
    lb = LetterBox(new_shape=(IMGSZ, IMGSZ), auto=False, scaleup=True, center=True, padding_value=114)
    nchw = in_shape == [1, 3, IMGSZ, IMGSZ]
    results, worst_box, worst_score = [], 0.0, 0.0
    for img_path in a.images:
        bgr = np.ascontiguousarray(np.asarray(Image.open(img_path).convert("RGB"))[..., ::-1])
        h0, w0 = bgr.shape[:2]
        rgb = lb(image=bgr)[..., ::-1].astype(np.float32) / 255.0
        chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))[None]
        with torch.no_grad():
            ref = net(torch.from_numpy(chw))
        ref = (ref[0] if isinstance(ref, (list, tuple)) else ref).numpy()
        interp.set_tensor(inp[0]["index"], chw if nchw else np.ascontiguousarray(rgb[None])); interp.invoke()
        lit = interp.get_tensor(outp[0]["index"]).copy(); lit_px = lit.copy(); lit_px[:, :4] *= IMGSZ
        best = np.maximum(ref[0, 4:].max(0), lit[0, 4:].max(0)); idx = np.where(best >= 0.05)[0]
        box_diff = float(np.abs(lit_px[0, :4, idx] - ref[0, :4, idx]).max()) if len(idx) else 0.0
        score_diff = float(np.abs(lit[0, 4:] - ref[0, 4:]).max())
        worst_box, worst_score = max(worst_box, box_diff), max(worst_score, score_diff)
        dets = {}
        for tag, raw in (("pytorch", ref), ("litert", lit_px)):
            d = non_max_suppression(torch.from_numpy(raw.copy()), conf_thres=CONF, iou_thres=IOU, max_det=MAX_DET)[0]
            d[:, :4] = scale_boxes((IMGSZ, IMGSZ), d[:, :4], (h0, w0))
            dets[tag] = [{"class_name": names[int(c)], "score": round(float(s), 6), "x1": round(float(b[0]), 3), "y1": round(float(b[1]), 3),
                          "x2": round(float(b[2]), 3), "y2": round(float(b[3]), 3)} for *b, s, c in d.tolist()]
        same = [x["class_name"] for x in dets["pytorch"]] == [x["class_name"] for x in dets["litert"]]
        corner = max([abs(p[k] - q[k]) for p, q in zip(dets["pytorch"], dets["litert"]) for k in ("x1", "y1", "x2", "y2")] or [0.0])
        results.append({"image": img_path.name, "image_sha256": sha(img_path), "orig_width": w0, "orig_height": h0,
                        "max_box_diff_px_640": round(box_diff, 4), "max_class_score_diff": round(score_diff, 6),
                        "same_classes_in_order": same, "max_corner_diff_px": round(corner, 4), **dets})
        print(img_path.name, "pytorch", len(dets["pytorch"]), "litert", len(dets["litert"]), "same", same, "corner", round(corner, 3))
    report = {"generator": "tool/model_export/export_yolo_litert.py",
              "source_checkpoint": {"file": a.checkpoint.name, "sha256": a.sha256},
              "export": {"format": "litert", "file": out.name, "sha256": sha(out), "bytes": out.stat().st_size, "imgsz": IMGSZ,
                         "precision": "fp32", "nms_in_graph": False},
              "class_names": names,
              "tensors": {"input_shape": in_shape, "output_shape": out_shape},
              "versions": {"python": sys.version.split()[0], "platform": platform.platform(), "ultralytics": ultralytics.__version__, "torch": torch.__version__},
              "parity_vs_pytorch": {"images": results, "worst_box_diff_px_640": round(worst_box, 4), "worst_class_score_diff": round(worst_score, 6),
                                    "all_same_classes": all(r["same_classes_in_order"] for r in results)}}
    (work / "export_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("export", "tensors")}, indent=2))


if __name__ == "__main__":
    main()
