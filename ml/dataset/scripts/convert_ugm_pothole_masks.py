"""NETRA-VISION staging: derive pothole bounding boxes from UGM Pothole Videos masks.

Source: Ihsan, Harjoko, Amrizal (UGM), "Pothole Videos" v3, Mendeley Data,
doi:10.17632/5bwfg4v4cd.3, CC BY 4.0. Changes made: frames sampled from videos,
bounding boxes derived from segmentation masks.

Output goes to staging only. Every box is derived_from_mask and needs manual review.
Never overwrites existing files. Does not touch train/val/test or dataset.yaml.
"""
import csv
import datetime
import os
import sys

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "raw", "downloaded", "ugm_pothole_videos_v3", "extracted", "pothole_video")
OUT = os.path.join(ROOT, "staging", "hazard_detection", "ugm_pothole_videos_v3")
META = os.path.join(ROOT, "metadata")

SOURCE = "ugm_pothole_videos_v3"
FRAME_IDX = [12, 36]      # two spread frames per 48-frame video (limits near-duplicates)
THRESH = 127              # masks are MP4 (lossy); binarise at mid-grey
MIN_AREA_PX = 400         # drop specks from compression artefacts (1080x1080 frame)
CLASS_ID = 1              # pothole, per approved dataset/dataset.yaml (read-only)
JPEG_QUALITY = 95


def read_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def append_rows(path, header, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(header)
        w.writerows(rows)


def main():
    img_dir, lbl_dir = os.path.join(OUT, "images"), os.path.join(OUT, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    ann_rows, rej_rows = [], []
    stats = {"videos": 0, "frames_written": 0, "boxes": 0, "skipped_existing": 0, "rejected": 0}
    today = datetime.date.today().isoformat()

    for split in ("train", "val", "test"):
        names = sorted(n for n in os.listdir(os.path.join(SRC, split, "rgb")) if n.endswith(".mp4"))
        for name in names:
            vid = os.path.splitext(name)[0]
            stats["videos"] += 1
            rgb = read_frames(os.path.join(SRC, split, "rgb", name))
            mask = read_frames(os.path.join(SRC, split, "mask", name))
            if not rgb or len(rgb) != len(mask):
                rej_rows.append([f"{SOURCE}/{split}/rgb/{name}", SOURCE, "corrupt_or_frame_mismatch",
                                 f"rgb={len(rgb)} mask={len(mask)}", "", "", today])
                stats["rejected"] += 1
                continue
            for idx in FRAME_IDX:
                stem = f"ugm_{split}_{vid}_f{idx:02d}"
                src_ref = f"{split}/{name}#frame{idx}"
                img_path = os.path.join(img_dir, stem + ".jpg")
                lbl_path = os.path.join(lbl_dir, stem + ".txt")
                if os.path.exists(img_path) or os.path.exists(lbl_path):
                    stats["skipped_existing"] += 1
                    continue
                frame = rgb[idx]
                if float(frame.std()) < 5.0:
                    rej_rows.append([src_ref, SOURCE, "blank_or_corrupt_frame", f"std={frame.std():.2f}", "", "", today])
                    stats["rejected"] += 1
                    continue
                g = cv2.cvtColor(mask[idx], cv2.COLOR_BGR2GRAY)
                binary = cv2.morphologyEx((g > THRESH).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                n, _, cstats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
                comps = [cstats[i] for i in range(1, n)]
                kept = [c for c in comps if c[4] >= MIN_AREA_PX]
                dropped = len(comps) - len(kept)
                if not kept:
                    rej_rows.append([src_ref, SOURCE, "empty_mask_after_threshold",
                                     f"components={len(comps)} all<{MIN_AREA_PX}px", "", "", today])
                    stats["rejected"] += 1
                    continue
                H, W = g.shape
                lines = []
                for x, y, w, h, area in kept:
                    xc, yc, wn, hn = (x + w / 2) / W, (y + h / 2) / H, w / W, h / H
                    lines.append(f"{CLASS_ID} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
                    ann_rows.append([stem + ".jpg", SOURCE, split, name, idx, CLASS_ID, "pothole",
                                     int(x), int(y), int(x + w), int(y + h), W, H, int(area), len(kept), dropped,
                                     "derived_from_mask", f"mp4_mask>{THRESH};open3x3;cc8;min_area{MIN_AREA_PX}",
                                     "needs_manual_review", f"{SOURCE}_{split}_{vid}",
                                     "top_down_perpendicular_130cm_not_chest_mounted",
                                     "privacy_not_yet_audited", "CC BY 4.0; cite Ihsan et al. 2024"])
                cv2.imwrite(img_path, frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                with open(lbl_path, "w", encoding="utf-8") as fh:
                    fh.write("\n".join(lines) + "\n")
                stats["frames_written"] += 1
                stats["boxes"] += len(kept)
        print(split, "done", stats, flush=True)

    append_rows(os.path.join(OUT, "annotations_derived.csv"),
                ["image", "source_dataset", "source_split", "source_video", "frame_index", "class_id",
                 "normalized_class", "xmin", "ymin", "xmax", "ymax", "img_w", "img_h", "component_area_px",
                 "boxes_in_image", "components_dropped_small", "annotation_origin", "conversion_method",
                 "review_status", "leakage_group_id", "viewpoint_flag", "privacy_status", "license_notes"],
                ann_rows)
    append_rows(os.path.join(META, "rejected_images.csv"),
                ["image_ref", "source_dataset", "reason", "details", "privacy_issue", "reviewer", "date"],
                rej_rows)
    print("FINAL", stats)


if __name__ == "__main__":
    sys.exit(main())
