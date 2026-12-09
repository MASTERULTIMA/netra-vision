"""Build the UAS notebooks: packages (staging + zip), .ipynb files, and local execution with embedded outputs.

  python build.py packages [--train]   staging/<PKG>, packages/<PKG>.zip, optional packages/<PKG>_TRAIN.zip
  python build.py notebooks [ids]      run every cell from a fresh extraction of the zip and write notebooks/*.ipynb

Source runs and datasets are read only. No test image is ever packaged.
Outputs are genuine: cells are executed in order in one fresh process per notebook; a failing cell stops the build.
"""
import ast
import base64
import contextlib
import csv
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

U = Path(__file__).resolve().parents[1]
G = U.parent
P = G.parent
SEG = P / "store/SANPO_Seg_Experiment_v1"
OI, DO, PO, OLD = (G / n for n in ("NETRA_VISION_Indoor_OpenImages_v1", "NETRA_VISION_Door_OpenImages_v1", "NETRA_VISION_Pothole_UGM_v1", "NETRA_VISION_Indoor_Runs"))
BASE = G / "NETRA_VISION_Indoor_Comparison_v2/downloads/yolo11n.pt"
PKGS = {"00": "NETRA_UAS_00_ARSITEKTUR", "01": "NETRA_UAS_01_SANPO", "02": "NETRA_UAS_02_POTHOLE", "03": "NETRA_UAS_03_INDOOR", "04": "NETRA_UAS_04_PINTU", "05": "NETRA_UAS_05_INDOOR_LAMA"}
TITLES = {"00": "00_Arsitektur_YOLO11n", "01": "01_Segmentasi_SANPO", "02": "02_Pothole_YOLO11n", "03": "03_Indoor_OpenImages_YOLO11n", "04": "04_Pintu_YOLO11n", "05": "05_Studi_Kasus_Indoor_Lama"}

CITE_UGM = "Ihsan, Harjoko, Amrizal (UGM), Pothole Videos v3, CC BY 4.0, doi:10.17632/5bwfg4v4cd.3. Perubahan: frame diambil dari video, kotak diturunkan dari mask, 21 frame dikecualikan."

YOLO_CFG = {
    "02": dict(
        exp=PO, data="pothole_ugm_v1", run="yolo11n_pothole_v1_s0", names=["pothole"], opt="AdamW lr 0,002", time_="1,44 jam", conf="0.48",
        title="02. Deteksi lubang jalan (pothole): YOLO11n",
        intro=["**Tugas:** mendeteksi lubang jalan dengan kotak. Satu kelas: `pothole`.", "",
               "Data: **UGM Pothole Videos v3** (CC BY 4.0). Split mengikuti pembuat dataset, **per video**, sehingga frame dari satu video tidak terbagi ke dua split."],
        data_md=["## 2. Dari mask ke kotak", "Dataset asli berupa mask segmentasi. Kotak dibentuk lewat: ambang 127 → *opening* 3×3 → komponen terhubung → buang komponen < 400 piksel. Kode di bawah sama dengan langkah konversi asli, dijalankan pada mask tiruan."],
        data_code='''def mask_to_yolo(gray, thresh=127, min_area=400, cls=0):
    binary = cv2.morphologyEx((gray > thresh).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    H, W = gray.shape
    out = []
    for x, y, w, h, area in stats[1:]:                      # komponen 0 adalah latar
        if area >= min_area:
            out.append((cls, (x + w / 2) / W, (y + h / 2) / H, w / W, h / H))
    return out


toy = np.zeros((400, 600), np.uint8)
cv2.ellipse(toy, (180, 200), (90, 55), 0, 0, 360, 255, -1)
cv2.ellipse(toy, (450, 260), (60, 40), 20, 0, 360, 255, -1)
cv2.circle(toy, (300, 60), 5, 255, -1)                      # bintik kecil: harus terbuang
boxes = mask_to_yolo(toy)
for b in boxes: print(tuple(round(float(v), 4) for v in b))
assert len(boxes) == 2
plt.figure(figsize=(5, 3.4)); plt.imshow(toy, cmap="gray"); plt.axis("off")
for _, xc, yc, w, h in boxes: plt.gca().add_patch(plt.Rectangle(((xc - w / 2) * 600, (yc - h / 2) * 400), w * 600, h * 400, fill=False, ec="red", lw=2))
plt.title("Mask -> kotak"); plt.show()''',
        note=["COCO tidak punya kelas lubang jalan. Lapisan klasifikasi terakhir (3 skala, masing-masing bobot dan bias) dilatih dari awal; sisanya memakai bobot COCO. Log run asli: 493 dari 499 tensor ditransfer."],
        val_note="", test='''t = json.load(open(ROOT / "test_metrics.json"))["test_all_included_frames"]
a = t["at_val_threshold"]
print(f"{t['images']} frame test: mAP50 {t['mAP50']:.3f} | mAP50-95 {t['mAP50_95']:.3f}")
print(f"ambang dari validation: precision {a['precision']:.3f}, recall {a['recall']:.3f} (TP {a['tp']}, FP {a['fp']}, FN {a['fn']})")
print("YOLO11n COCO tanpa fine-tuning tidak punya kelas pothole, jadi tidak ada perbandingan mAP.")''',
        concl=["- Model mendeteksi lubang dengan baik **pada domain datanya**: mAP50 test 0,952.", "- Kamera menghadap ke bawah (sekitar 130 cm), satu wilayah, satu ponsel, siang hari. **Ini bukan validasi kamera dada.**",
               "- Frame berpasangan per video, sehingga sampel efektif sekitar 123 video test. Satu seed.", "- Kegagalan utama: cekungan kering yang samar, dan kotak ganda pada satu lubang.", "", f"**Atribusi:** {CITE_UGM}"]),
    "03": dict(
        exp=OI, data="oi_indoor_v1", run="yolo11n_oi_indoor_v1_s0", names=["chair", "couch", "bed"], opt="AdamW lr 0,00143", time_="3,02 jam", conf="0.30",
        title="03. Deteksi objek indoor (chair, couch, bed): YOLO11n",
        intro=["**Pertanyaan:** apakah fine-tuning pada 3.483 gambar Open Images lebih baik daripada YOLO11n COCO apa adanya?", "",
               "Data: **Open Images V7** (anotasi CC BY 4.0, gambar CC BY 2.0). Split **per fotografer** (*author*), sehingga foto dari orang yang sama tidak bocor antar-split. Gambar yang memuat orang dikecualikan."],
        data_md=["## 2. Dari anotasi Open Images ke format YOLO", "Open Images memberi `XMin, XMax, YMin, YMax`. YOLO memakai titik tengah dan ukuran.",
                 "", "Tiap gambar dan kelas punya status: **P** (terverifikasi ada), **N** (terverifikasi tidak ada), **U** (tidak diperiksa). **U tidak boleh dianggap negatif**, karena objeknya mungkin ada tetapi tidak dilabeli."],
        data_code='''CLS = {"Chair": 0, "Couch": 1, "Loveseat": 1, "Bed": 2}      # Couch dan Loveseat digabung


def oi_to_yolo(label, xmin, xmax, ymin, ymax):
    return CLS[label], (xmin + xmax) / 2, (ymin + ymax) / 2, xmax - xmin, ymax - ymin


print("contoh konversi:", oi_to_yolo("Loveseat", 0.10, 0.50, 0.30, 0.90))


def scored(status):
    """Evaluator adil: gambar U tidak dinilai untuk kelas itu."""
    return {"P": "dinilai, objek harus ditemukan", "N": "dinilai, deteksi = false positive", "U": "diabaikan"}[status]


for s in "PNU": print(s, "->", scored(s))''',
        note=["**Penting untuk hasil akhir:** `chair`, `couch`, dan `bed` sudah ada di COCO. Ultralytics menyalin baris bobot kelas yang namanya sama (`cls_remap`). Log run asli: 499 dari 499 tensor ditransfer, sehingga model mulai dari pengetahuan COCO yang lengkap untuk ketiga kelas ini."],
        val_note='print("Metrik Ultralytics menganggap gambar U sebagai negatif, jadi angka validation ini hanya indikatif.")', test='''t = pd.read_csv(ROOT / "test_ab.csv")
t = t[t["class"] != "mean"]
print("A = YOLO11n COCO tanpa fine-tuning, B = fine-tuned. Dinilai hanya pada gambar terverifikasi (P/N).")
print(t[["class", "verified_test_images", "gt_boxes", "A_AP50", "B_AP50", "B_minus_A_AP50_ci95_low", "B_minus_A_AP50_ci95_high"]].to_string(index=False))
x = np.arange(len(t)); plt.figure(figsize=(6, 3.2))
d = t["B_minus_A_AP50_median"]
plt.errorbar(x, d, yerr=[d - t["B_minus_A_AP50_ci95_low"], t["B_minus_A_AP50_ci95_high"] - d], fmt="o", capsize=5)
plt.axhline(0, color="red", ls="--"); plt.xticks(x, t["class"]); plt.ylabel("selisih AP50 (B - A)"); plt.title("Selang kepercayaan 95% memuat 0 di ketiga kelas"); plt.tight_layout(); plt.show()
assert ((t["B_minus_A_AP50_ci95_low"] < 0) & (t["B_minus_A_AP50_ci95_high"] > 0)).all()''',
        concl=["- **Fine-tuning tidak memberi peningkatan yang terukur.** Selang kepercayaan selisih AP50 memuat 0 untuk ketiga kelas, jadi baseline COCO tetap dipakai.", "- Ini hasil negatif yang sah: COCO sudah memuat ketiga kelas dengan data jauh lebih banyak.",
               "- Definisi kelas COCO dan Open Images berbeda (misalnya armchair), jadi sebagian selisih mengukur kecocokan definisi.", "- Data berupa foto web, bukan kamera dada dan bukan ruangan Indonesia. Satu seed.", "",
               "**Atribusi:** Open Images V7 (Google LLC), anotasi CC BY 4.0; gambar CC BY 2.0, atribusi per gambar di `ATTRIBUTION.csv`."]),
    "04": dict(
        exp=DO, data="oi_door_v1", run="yolo11n_oi_door_v1_s0-2", names=["door"], opt="AdamW lr 0,002", time_="2,00 jam", conf="0.40",
        title="04. Deteksi pintu: YOLO11n",
        intro=["**Tugas:** mendeteksi pintu. Kriteria lolos ditulis **sebelum** training: AP50 ≥ 0,50, precision ≥ 0,70 pada ambang 0,40, dan alarm palsu ≤ 10%.", "",
               "Data: **Open Images V7** (anotasi CC BY 4.0, gambar CC BY 2.0), split per fotografer, gambar yang memuat orang dikecualikan."],
        data_md=["## 2. Data negatif", "Selain gambar berisi pintu, split test memuat 254 gambar yang **terverifikasi tidak punya pintu**. Gambar ini mengukur alarm palsu, yang berbahaya jika diucapkan kepada pengguna tunanetra.", "", "File label kosong berarti tidak ada objek."],
        data_code='''for split in ("train_sample", "val"):
    L = list((ROOT / "data" / "labels" / split).glob("*.txt"))
    empty = sum(not p.read_text().strip() for p in L)
    print(f"{split}: {len(L)} gambar, {empty} tanpa kotak pintu")


def oi_to_yolo(xmin, xmax, ymin, ymax):
    return 0, (xmin + xmax) / 2, (ymin + ymax) / 2, xmax - xmin, ymax - ymin


print("contoh konversi:", oi_to_yolo(0.20, 0.45, 0.10, 0.95))''',
        note=["COCO tidak punya kelas pintu. Lapisan klasifikasi terakhir dilatih dari awal. Log run asli: 493 dari 499 tensor ditransfer."],
        val_note="", test='''t = json.load(open(ROOT / "test_metrics.json"))
u, o = t["ultralytics_val_test"], t["operating_point_conf0.40_iou0.45"]
print(pd.DataFrame([("AP50", f"{u['AP50']:.3f}", ">= 0,50", t["gate"]["AP50>=0.50"]), ("precision @0,40", f"{o['precision']:.3f}", ">= 0,70", t["gate"]["precision@0.40>=0.70"]),
                    ("alarm palsu pada gambar tanpa pintu", f"{o['false_alarm_share']:.3f}", "<= 0,10", t["gate"]["false_alarm_share<=0.10"])], columns=["kriteria", "hasil", "syarat", "lolos"]).to_string(index=False))
print(f"recall @0,40: {o['recall']:.3f} dari {o['gt']} kotak")
print("Keputusan:", "lolos" if t["gate_passed"] else "TIDAK lolos, model tidak dipasang di aplikasi")''',
        concl=["- **Model tidak lolos ketiga kriteria** dan tidak dipasang di aplikasi. Pintu tetap dilaporkan sebagai belum dapat dideteksi.", "- Sepertiga gambar tanpa pintu menghasilkan alarm palsu.",
               "- Dugaan penyebab (belum diuji): pintu mirip jendela dan lemari, definisi kelas bercampur, label salah, dan data sedikit (2.405 gambar).", "- Menetapkan kriteria sebelum training mencegah ambang diubah setelah melihat hasil.", "",
               "**Atribusi:** Open Images V7 (Google LLC), anotasi CC BY 4.0; gambar CC BY 2.0, atribusi per gambar di `ATTRIBUTION.csv`."]),
}


# ------------------------------------------------------------------ packages
def cp(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def strip_json(src, dst):
    d = json.load(open(src, encoding="utf-8"))
    dst.write_text(json.dumps({k: v for k, v in d.items() if k not in ("run_dir", "best_checkpoint", "weights")}))


def label_stats(d, split, names):
    n, boxes = 0, {k: 0 for k in names}
    for p in (d / "labels" / split).glob("*.txt"):
        n += 1
        for line in p.read_text().split("\n"):
            if line.strip():
                boxes[names[int(line.split()[0])]] += 1
    return {"gambar": n, **{f"kotak {k}": v for k, v in boxes.items()}}


def zip_dir(src, dst, arc=""):
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(q for q in src.rglob("*") if q.is_file()):
            z.write(p, arc + p.relative_to(src).as_posix())
    print(f"{dst.name}: {dst.stat().st_size / 1e6:.0f} MB", flush=True)


def pack_yolo(k, st, train):
    c = YOLO_CFG[k]
    d, run = c["exp"] / "data" / c["data"], c["exp"] / "runs" / c["run"]
    cp(BASE, st / "weights/yolo11n.pt")
    cp(run / "weights/best.pt", st / "weights/best.pt")
    cp(run / "results.csv", st / "results.csv")
    skip = ("model:", "data:", "project:", "save_dir:", "name:")
    (st / "args.yaml").write_text("".join(x for x in (run / "args.yaml").read_text().splitlines(True) if not x.startswith(skip)))
    stats = {s: label_stats(d, s, c["names"]) for s in ("train", "val", "test")}   # counts only for test
    (st / "counts.json").write_text(json.dumps(stats))
    for p in sorted((d / "images/val").glob("*.jpg")):
        cp(p, st / "data/images/val" / p.name)
        cp(d / "labels/val" / f"{p.stem}.txt", st / "data/labels/val" / f"{p.stem}.txt")
    pos = [p for p in sorted((d / "images/train").glob("*.jpg")) if (d / "labels/train" / f"{p.stem}.txt").read_text().strip()]
    for p in random.Random(3).sample(pos, 16):
        cp(p, st / "data/images/train_sample" / p.name)
        cp(d / "labels/train" / f"{p.stem}.txt", st / "data/labels/train_sample" / f"{p.stem}.txt")
    if k == "02":
        strip_json(run / "final_eval/final_eval_summary.json", st / "test_metrics.json")
        (st / "ATTRIBUTION.txt").write_text(CITE_UGM, encoding="utf-8")
    else:
        strip_json(run / "test_eval/report.json", st / "test_metrics.json") if k == "04" else cp(G / "NETRA_VISION_Training_Evidence_2026-10-20/evidence/indoor/06_ab_table_FAIR_evaluator.csv", st / "test_ab.csv")
        keep = {p.stem for s in ("train", "val") for p in (d / "images" / s).glob("*.jpg")}
        rows = list(csv.DictReader(open(c["exp"] / "manifests/ATTRIBUTION_images_used.csv", encoding="utf-8")))
        with open(st / "ATTRIBUTION.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(r for r in rows if r["ImageID"] in keep)
    if train:
        with zipfile.ZipFile(U / "packages" / f"{PKGS[k]}_TRAIN.zip", "w", zipfile.ZIP_STORED) as z:
            for p in sorted((d / "images/train").glob("*.jpg")):
                z.write(p, f"data/images/train/{p.name}")
                z.write(d / "labels/train" / f"{p.stem}.txt", f"data/labels/train/{p.stem}.txt")
        print(f"{PKGS[k]}_TRAIN.zip: {(U / 'packages' / f'{PKGS[k]}_TRAIN.zip').stat().st_size / 1e6:.0f} MB", flush=True)


def pack_sanpo(st, train):
    import cv2
    import numpy as np
    man = json.load(open(SEG / "cache/cache_manifest.json"))
    res = json.load(open(SEG / "runs/R1_A_pretrained_all/resolved_config.json"))
    cfg = {x: res["config"][x] for x in ("lr", "weight_decay", "warmup_epochs", "max_epochs", "batch_size", "zoom_range", "hflip_p", "color_jitter")}
    cfg.update(train_pixel_counts=man["train"]["pixel_counts_at_cache_size"], recorded_class_weights=res["class_weights"])
    st.mkdir(parents=True, exist_ok=True)
    (st / "config.json").write_text(json.dumps(cfg))
    for r, n in (("R1", "R1_A_pretrained_all"), ("R2", "R2_B_random_all"), ("R3", "R3_A_pretrained_exclQA10"), ("R4", "R4_B_random_exclQA10")):
        cp(SEG / "runs" / n / "log.csv", st / "logs" / f"{r}.csv")
        if r in ("R1", "R2"):
            cp(SEG / "runs" / n / "best.pt", st / "weights" / f"{r}_best.pt")
    cp(SEG / "weights/timm_mobilenetv3_large_100.ra_in1k/pytorch_model.bin", st / "weights/mobilenetv3_imagenet.bin")
    cp(P / "store/External_SANPO_v1/mapping/sanpo_to_netra_v1_curb_ignore.csv", st / "sanpo_to_netra.csv")
    pooled = json.load(open(SEG / "reports/test/test_metrics.json"))["pooled"]
    (st / "test_metrics.json").write_text(json.dumps({k: {a: b for a, b in v.items() if not isinstance(b, list)} for k, v in pooled.items()}))

    def dump(role, size, ids, folder, zf=None):
        im = np.load(SEG / f"cache/{role}_img_{size}.npy", mmap_mode="r")
        mk = np.load(SEG / f"cache/{role}_mask_{size}.npy", mmap_mode="r")
        idx = list(csv.DictReader(open(SEG / f"cache/{role}_index.csv", encoding="utf-8")))
        for i in (range(len(idx)) if ids is None else ids(idx)):
            name = f"{i:04d}__{idx[i]['session_id'][:9].replace('_', '-')}__{int(idx[i]['frame']):06d}"
            ok, a = cv2.imencode(".webp", np.ascontiguousarray(im[i][:, :, ::-1]), [cv2.IMWRITE_WEBP_QUALITY, 101])
            ok2, b = cv2.imencode(".png", mk[i])
            assert ok and ok2 and (cv2.imdecode(a, 1)[:, :, ::-1] == im[i]).all() and (cv2.imdecode(b, -1) == mk[i]).all()   # lossless
            for sub, ext, buf in (("img", "webp", a), ("mask", "png", b)):
                if zf:
                    zf.writestr(f"{folder}/{sub}/{name}.{ext}", buf.tobytes())
                else:
                    q = st / folder / sub / f"{name}.{ext}"
                    q.parent.mkdir(parents=True, exist_ok=True)
                    q.write_bytes(buf.tobytes())

    def sample(idx):
        rng = random.Random(3)
        s = [i for i, r in enumerate(idx) if r["has_stairs"] == "1"]
        o = [i for i, r in enumerate(idx) if r["has_stairs"] != "1"]
        return sorted(rng.sample(s, 16) + rng.sample(o, 32))
    dump("validation", "512x288", None, "val")
    dump("train", "768x432", sample, "train_sample")
    (st / "ATTRIBUTION.txt").write_text("Waghmare dkk., SANPO, WACV 2025 (Google Research), CC BY 4.0. Perubahan: subset sesi, kelas dipetakan ulang, ukuran diperkecil (lossless WebP).", encoding="utf-8")
    if train:
        z = U / "packages" / f"{PKGS['01']}_TRAIN.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:
            dump("train", "768x432", None, "train", zf)
        print(f"{z.name}: {z.stat().st_size / 1e6:.0f} MB", flush=True)


def packages(train):
    (U / "packages").mkdir(exist_ok=True)
    (U / "packages/.gitignore").write_text("*\n")
    for k, name in PKGS.items():
        with tempfile.TemporaryDirectory(dir=U) as td:
            st = Path(td) / name
            if k == "00":
                cp(BASE, st / "weights/yolo11n.pt")
                cp(PO / "runs/yolo11n_pothole_v1_s0/weights/best.pt", st / "weights/pothole_best.pt")
                for p in sorted((PO / "data/pothole_ugm_v1/images/val").glob("*.jpg"))[:3]:
                    cp(p, st / "images" / p.name)
                (st / "ATTRIBUTION.txt").write_text(CITE_UGM, encoding="utf-8")
            elif k == "01":
                pack_sanpo(st, train)
            elif k in YOLO_CFG:
                pack_yolo(k, st, train)
            else:
                for r in ("natural", "balanced"):
                    d = OLD / f"yolo11n_{r}_full"
                    cp(d / "results.csv", st / f"{r}_results.csv")
                    cp(d / "args.yaml", st / f"{r}_args.yaml")
                    cp(d / "weights/best.pt", st / f"weights/{r}_best.pt")
                cp(OLD / "indoor_experiments_summary.csv", st / "summary.csv")
                cp(P / "store/DataSet/prepared_v1/class_distribution.csv", st / "class_distribution.csv")
            zip_dir(st, U / "packages" / f"{name}.zip")


# ------------------------------------------------------------------ notebooks
SETUP = '''# Persiapan: di Colab, unggah {pkg}.zip ke MyDrive/NETRA_UAS/ lalu jalankan sel ini.
import os, sys, subprocess, zipfile
from pathlib import Path
IN_COLAB = "google.colab" in sys.modules
PKG = "{pkg}"
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install"] + {pip}, check=True)
    from google.colab import drive
    drive.mount("/content/drive")
    SRC = Path("/content/drive/MyDrive/NETRA_UAS")
    ROOT = Path("/content") / PKG
else:
    SRC = Path(os.environ.get("NETRA_UAS_PACKAGES", "../packages"))
    ROOT = Path(os.environ.get("NETRA_UAS_WORK", "../work")) / PKG


def unpack(name):
    z = SRC / name
    assert z.exists(), f"{{z}} tidak ditemukan"
    with zipfile.ZipFile(z) as f:
        f.extractall(ROOT)


def get_train_package():
    unpack(PKG + "_TRAIN.zip")


unpack(PKG + ".zip")
print("paket siap:", ROOT.name, "| Colab:", IN_COLAB)'''
PIP = {"00": ["ultralytics==8.4.182"], "01": ["timm==1.0.22"], "05": ["ultralytics==8.4.182"]}


def source(k):
    if k not in YOLO_CFG:
        return (U / "src" / f"{TITLES[k]}.py").read_text(encoding="utf-8")
    c, t = YOLO_CFG[k], (U / "src/yolo_template.py").read_text(encoding="utf-8")
    md = lambda lines: "\n".join(("# " + x).rstrip() for x in lines)  # noqa: E731
    rep = {"TITLE": c["title"], "INTRO": md(c["intro"]), "NAMES": repr(c["names"]), "NC": str(len(c["names"])),
           "DATA_SECTION": "# %% [markdown]\n" + md(c["data_md"]) + "\n# %%\n" + c["data_code"], "TRANSFER_NOTE": md(c["note"]), "N_SAMPLE": "16",
           "OPT": c["opt"], "FULL_TIME": c["time_"], "PKG": PKGS[k], "VAL_NOTE": c["val_note"], "TEST_CODE": c["test"], "CONF": c["conf"], "CONCLUSION": md(c["concl"])}
    for a, b in rep.items():
        t = t.replace("{{" + a + "}}", b)
    assert "{{" not in t, t[t.find("{{"):][:60]
    return t


def cells_of(text):
    cells, cur, kind = [], [], None
    for line in text.split("\n"):
        if line.startswith("# %%"):
            if kind:
                cells.append((kind, cur))
            kind, cur = ("markdown" if "[markdown]" in line else "code"), []
        else:
            cur.append(line)
    cells.append((kind, cur))
    out = []
    for kind, cur in cells:
        s = "\n".join(x[2:] if x.startswith("# ") else x.lstrip("#") for x in cur) if kind == "markdown" else "\n".join(cur)
        out.append((kind, s.strip("\n")))
    return out


class Tee(io.StringIO):
    pass


def clean(t):
    """Replace the temporary working folder by <kerja> in printed text; drop terminal colour codes."""
    w = os.environ.get("NETRA_UAS_WORK", "")
    for v in {w, w.replace("\\", "/"), os.path.realpath(w), os.path.realpath(w).replace("\\", "/")} - {""}:
        t = t.replace(v, "<kerja>")
    t = re.sub(chr(27) + "[[][0-9;]*[A-Za-z]", "", t)
    return chr(10).join(x.rstrip(chr(13)).split(chr(13))[-1] for x in t.split(chr(10)))


def run_one(k):
    """Executed in a fresh process: run all cells and write the notebook."""
    import warnings
    warnings.filterwarnings("ignore")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = cells_of(source(k))
    note = ("Keluaran yang tersimpan di notebook ini berasal dari eksekusi lokal (Windows, GTX 1650) terhadap paket ZIP yang sama dengan yang diunggah ke Colab. "
            "Menjalankan ulang di Colab menghasilkan waktu yang berbeda dan bisa menghasilkan selisih numerik kecil.")
    allc = [cells[0], ("markdown", f"> {note}"), ("code", SETUP.format(pkg=PKGS[k], pip=PIP.get(k, ["ultralytics==8.4.182"])))] + cells[1:]
    g, nb, n = {"__name__": "__main__"}, [], 0
    for kind, src in allc:
        c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(True), "id": f"c{len(nb):03d}"}
        if kind == "code":
            n += 1
            outs, buf = [], Tee()

            def show(*a, **kw):
                if buf.getvalue():
                    outs.append({"output_type": "stream", "name": "stdout", "text": clean(buf.getvalue()).splitlines(True)})
                    buf.seek(0)
                    buf.truncate(0)
                b = io.BytesIO()
                plt.gcf().savefig(b, format="png", dpi=80, bbox_inches="tight")
                plt.close("all")
                outs.append({"output_type": "display_data", "metadata": {}, "data": {"image/png": base64.b64encode(b.getvalue()).decode(), "text/plain": ["<Figure>"]}})
            plt.show = show
            ast.parse(src)
            t0 = time.time()
            with contextlib.redirect_stdout(buf):
                exec(compile(src, f"{TITLES[k]}[{n}]", "exec"), g)
            if buf.getvalue():
                outs.append({"output_type": "stream", "name": "stdout", "text": clean(buf.getvalue()).splitlines(True)})
            c.update(execution_count=n, outputs=outs)
            print(f"  cell {n} ok {time.time() - t0:.1f}s", file=sys.stderr, flush=True)
        nb.append(c)
    doc = {"cells": nb, "metadata": {"accelerator": "GPU", "colab": {"name": f"{TITLES[k]}.ipynb", "provenance": []},
                                     "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    s = json.dumps(doc, ensure_ascii=False, indent=1)
    for bad in (str(P), str(P).replace("\\", "/"), str(P).replace("\\", "\\\\"), "ASUS"):
        if any(bad in "".join(o.get("text", [])) for c in nb for o in c.get("outputs", [])) or any(bad in "".join(c["source"]) for c in nb):
            raise SystemExit(f"local path or user name {bad!r} leaked into the notebook output")
    (U / "notebooks").mkdir(exist_ok=True)
    (U / "notebooks" / f"{TITLES[k]}.ipynb").write_text(s, encoding="utf-8")


def notebooks(ids):
    for k in ids or PKGS:
        with tempfile.TemporaryDirectory() as td:
            env = dict(os.environ, NETRA_UAS_PACKAGES=str(U / "packages"), NETRA_UAS_WORK=td, PYTHONPATH=str(SEG / "vendor") if k == "01" else "",
                       YOLO_AUTOINSTALL="False", PYTHONIOENCODING="utf-8", YOLO_OFFLINE="true")
            print("==", TITLES[k], flush=True)
            r = subprocess.run([sys.executable, "-B", __file__, "_run", k], env=env, cwd=td, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if r.returncode:
                print(r.stderr[-2500:])
                sys.exit(f"FAILED {k}")
            print(f"   {r.stderr.count('ok ')} code cells ok")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "packages":
        packages("--train" in sys.argv)
    elif cmd == "notebooks":
        notebooks(sys.argv[2:])
    else:
        run_one(sys.argv[2])
