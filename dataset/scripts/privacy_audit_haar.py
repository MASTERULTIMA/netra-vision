"""NETRA-VISION: automated privacy pre-screen (faces, licence plates) for external sources.

Uses OpenCV's bundled Haar cascades only (offline, no extra downloads). Haar detectors
produce many false positives on textured road surfaces and miss small/blurred faces, so
every hit is only a flag for MANUAL visual review. Nothing is deleted or blurred here.

Usage:
  python privacy_audit_haar.py <source_dataset> <image_glob> [--contact-sheet DIR]

Writes (never overwrites) dataset/metadata/privacy_audit/<source_dataset>.csv with one
row per flagged image, and prints totals.
"""
import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CASCADES = {
    "face_frontal": ("haarcascade_frontalface_default.xml", 6, 24),
    "face_profile": ("haarcascade_profileface.xml", 6, 24),
    "plate": ("haarcascade_russian_plate_number.xml", 6, 20),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source_dataset")
    ap.add_argument("image_glob")
    ap.add_argument("--contact-sheet", default=None)
    ap.add_argument("--max-side", type=int, default=1080)
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, "metadata", "privacy_audit")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, f"{args.source_dataset}.csv")
    if os.path.exists(out_csv):
        raise SystemExit(f"{out_csv} exists; not overwriting")

    det = {k: cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, f)) for k, (f, _, _) in CASCADES.items()}
    paths = sorted(glob.glob(args.image_glob, recursive=True))
    totals = {"images": 0, "unreadable": 0, "flag_face": 0, "flag_plate": 0}
    rows, crops = [], {"face": [], "plate": []}

    for p in paths:
        img = cv2.imread(p)
        totals["images"] += 1
        if img is None:
            totals["unreadable"] += 1
            rows.append([os.path.relpath(p, ROOT), args.source_dataset, 0, 0, 0, "[]", "unreadable_image", "pending"])
            continue
        scale = min(1.0, args.max_side / max(img.shape[:2]))
        small = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        hits = {}
        for k, (_, nb, ms) in CASCADES.items():
            r = det[k].detectMultiScale(gray, scaleFactor=1.1, minNeighbors=nb, minSize=(ms, ms))
            hits[k] = [[int(v / scale) for v in b] for b in (r if len(r) else [])]
        nf, npf, npl = len(hits["face_frontal"]), len(hits["face_profile"]), len(hits["plate"])
        if nf or npf or npl:
            flags = []
            if nf or npf:
                flags.append("possible_face")
                totals["flag_face"] += 1
            if npl:
                flags.append("possible_plate")
                totals["flag_plate"] += 1
            rows.append([os.path.relpath(p, ROOT), args.source_dataset, nf, npf, npl, json.dumps(hits),
                         "|".join(flags), "pending_manual_review"])
            if args.contact_sheet:
                for kind, keys in (("face", ("face_frontal", "face_profile")), ("plate", ("plate",))):
                    for k in keys:
                        for x, y, w, h in hits[k]:
                            pad = max(w, h) // 2
                            c = img[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
                            if c.size and len(crops[kind]) < 64:
                                crops[kind].append(cv2.resize(c, (120, 120)))

    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_ref", "source_dataset", "face_frontal_hits", "face_profile_hits", "plate_hits",
                    "boxes_json", "auto_flag", "manual_status"])
        w.writerows(rows)

    if args.contact_sheet:
        os.makedirs(args.contact_sheet, exist_ok=True)
        for kind, cs in crops.items():
            if not cs:
                continue
            while len(cs) % 8:
                cs.append(np.zeros((120, 120, 3), np.uint8))
            sheet = np.vstack([np.hstack(cs[i:i + 8]) for i in range(0, len(cs), 8)])
            cv2.imwrite(os.path.join(args.contact_sheet, f"{args.source_dataset}_{kind}_hits.jpg"), sheet)

    print("TOTALS", args.source_dataset, totals, "flagged_rows", len(rows), "->", out_csv)


if __name__ == "__main__":
    main()
