# %% [markdown]
# # {{TITLE}}
# **Proyek:** NETRA-VISION, UAS Deep Learning
#
{{INTRO}}
#
# Arsitektur YOLO11n dijelaskan baris demi baris di notebook **00**. Notebook ini menjelaskan bagaimana bobotnya dibentuk untuk tugas ini. Training asli berjalan di GTX 1650; angka hasil training dibaca dari log run asli.
# %%
import json, time, random
import numpy as np, cv2, torch, torch.nn as nn, pandas as pd, matplotlib.pyplot as plt, yaml
import ultralytics
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

DEV = 0 if torch.cuda.is_available() else "cpu"
NAMES = {{NAMES}}
print("Ultralytics", ultralytics.__version__, "| PyTorch", torch.__version__, "| perangkat:", torch.cuda.get_device_name(0) if DEV == 0 else "CPU")
# %% [markdown]
# ## 1. Data
# %%
counts = json.load(open(ROOT / "counts.json"))
print(pd.DataFrame(counts).T.to_string())
# %%
def read_yolo(lbl, W, H):
    out = []
    for line in lbl.read_text().split("\n"):
        if line.strip():
            c, x, y, w, h = map(float, line.split())
            out.append((int(c), (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
    return out


def show(ax, img, boxes, color="lime", scores=None):
    ax.imshow(img); ax.axis("off")
    for k, (c, x1, y1, x2, y2) in enumerate(boxes):
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=color, lw=2))
        ax.text(x1, max(y1 - 4, 8), NAMES[c] + (f" {scores[k]:.2f}" if scores else ""), color="black", backgroundcolor=color, fontsize=7)


S = ROOT / "data" / "images" / "train_sample"
files = sorted(S.glob("*.jpg"))
fig, ax = plt.subplots(1, 4, figsize=(16, 4))
for a, p in zip(ax, files[:4]):
    im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    show(a, im, read_yolo(ROOT / "data" / "labels" / "train_sample" / f"{p.stem}.txt", im.shape[1], im.shape[0]))
plt.suptitle("Contoh data train dan labelnya"); plt.tight_layout(); plt.show()
print("Isi satu file label (kelas, x tengah, y tengah, lebar, tinggi; semuanya dinormalisasi 0..1):")
print((ROOT / "data" / "labels" / "train_sample" / f"{files[0].stem}.txt").read_text())
{{DATA_SECTION}}
# %% [markdown]
# ## 3. Transfer learning: dari YOLO11n COCO (80 kelas) ke {{NC}} kelas
# 1. Bangun YOLO11n baru dengan {{NC}} kelas.
# 2. Salin bobot COCO yang bentuknya sama.
# 3. Lapisan klasifikasi terakhir menyesuaikan jumlah kelas.
#
{{TRANSFER_NOTE}}
# %%
base = YOLO(str(ROOT / "weights" / "yolo11n.pt"))
torch.manual_seed(0)
net = DetectionModel("yolo11n.yaml", nc=len(NAMES), verbose=False)
net.names = dict(enumerate(NAMES))
before = {k: v.clone() for k, v in net.state_dict().items()}
net.load(base.model, verbose=True)
src, after = base.model.float().state_dict(), net.state_dict()
diff = [k for k in after if k not in src or src[k].shape != after[k].shape]
print(f"tensor total {len(after)}; bentuknya sama dengan COCO {len(after) - len(diff)}; bentuknya berbeda {len(diff)}:")
for k in diff:
    print("  ", k, "COCO", tuple(src[k].shape), "-> baru", tuple(after[k].shape))
print(f"parameter: {sum(p.numel() for p in net.parameters()):,}")
assert len(after) == 499
coco = {v: k for k, v in base.names.items()}
w_new, w_old = after["model.23.cv3.0.2.weight"], src["model.23.cv3.0.2.weight"]
for i, name in enumerate(NAMES):
    if name in coco:
        print(f"kelas {name}: ada di COCO (id {coco[name]}), baris bobotnya sama dengan COCO: {torch.equal(w_new[i].cpu(), w_old[coco[name]].cpu())}")
    else:
        print(f"kelas {name}: tidak ada di COCO, baris bobotnya dimulai dari acak")
# %% [markdown]
# ## 4. Fungsi loss
# $$L = 7.5\,L_{box} + 0.5\,L_{cls} + 1.5\,L_{dfl}$$
# - **Box (CIoU):** selisih tumpang tindih, jarak pusat, dan rasio sisi.
# - **Kelas (BCE):** ya/tidak untuk tiap kelas.
# - **DFL:** posisi tiap sisi kotak diprediksi sebagai distribusi 16 bin.
#
# Sel yang "bertanggung jawab" atas objek dipilih oleh *Task-Aligned Assigner* dengan skor $s^{\alpha} \cdot IoU^{\beta}$.
# %%
def ciou(a, b, eps=1e-7):
    """CIoU dua kotak xyxy, ditulis langsung dari rumusnya."""
    w1, h1, w2, h2 = a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]
    inter = (torch.min(a[2], b[2]) - torch.max(a[0], b[0])).clamp(0) * (torch.min(a[3], b[3]) - torch.max(a[1], b[1])).clamp(0)
    iou = inter / (w1 * h1 + w2 * h2 - inter + eps)
    cw, ch = torch.max(a[2], b[2]) - torch.min(a[0], b[0]), torch.max(a[3], b[3]) - torch.min(a[1], b[1])
    rho2 = ((b[0] + b[2] - a[0] - a[2]) ** 2 + (b[1] + b[3] - a[1] - a[3]) ** 2) / 4
    v = 4 / np.pi ** 2 * (torch.atan(w2 / (h2 + eps)) - torch.atan(w1 / (h1 + eps))) ** 2
    return iou - rho2 / (cw ** 2 + ch ** 2 + eps) - v * v / (v - iou + 1 + eps)


from ultralytics.utils.metrics import bbox_iou
gt = torch.tensor([100., 100., 200., 180.])
for name, pr in (("tepat", [100., 100., 200., 180.]), ("bergeser", [120., 110., 220., 190.]), ("tidak bertemu", [300., 300., 380., 360.])):
    pr = torch.tensor(pr)
    mine, lib = ciou(pr, gt), bbox_iou(pr[None], gt[None], xywh=False, CIoU=True)[0, 0]
    print(f"{name:<14} CIoU rumus sendiri {mine:.4f} | pustaka {lib:.4f} | loss = 1 - CIoU = {1 - mine:.4f}")
    assert abs(mine - lib) < 1e-4
logits, target = torch.tensor([2.0, -1.0]), torch.tensor([1.0, 0.0])
p = logits.sigmoid()
print("BCE rumus sendiri", -(target * p.log() + (1 - target) * (1 - p).log()).sum().item(), "| pustaka", nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="sum").item())
# %% [markdown]
# ## 5. Loop training: satu langkah demi satu langkah
# Demo kecil pada {{N_SAMPLE}} gambar, 30 langkah, resolusi 320. Tujuannya memperlihatkan *forward → loss → backward → update*. **Angkanya bukan hasil model.**
# %%
from ultralytics.cfg import get_cfg
from ultralytics.utils.torch_utils import init_seeds


def make_batch(paths, size=320):
    imgs, cls, box, idx = [], [], [], []
    for i, p in enumerate(paths):
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        r = size / max(h, w)
        nh, nw = round(h * r), round(w * r)
        top, left = (size - nh) // 2, (size - nw) // 2
        pad = np.full((size, size, 3), 114, np.uint8)
        pad[top:top + nh, left:left + nw] = cv2.resize(im, (nw, nh))
        imgs.append(torch.from_numpy(pad).permute(2, 0, 1).float() / 255)
        for c, x1, y1, x2, y2 in read_yolo(ROOT / "data" / "labels" / "train_sample" / f"{p.stem}.txt", w, h):
            cls.append([c]); idx.append(i)
            box.append([((x1 + x2) / 2 * r + left) / size, ((y1 + y2) / 2 * r + top) / size, (x2 - x1) * r / size, (y2 - y1) * r / size])
    d = torch.device("cuda" if DEV == 0 else "cpu")
    return {"img": torch.stack(imgs).to(d), "cls": torch.tensor(cls, dtype=torch.float32).view(-1, 1).to(d),
            "bboxes": torch.tensor(box, dtype=torch.float32).view(-1, 4).to(d), "batch_idx": torch.tensor(idx, dtype=torch.float32).to(d)}


init_seeds(0)
net = net.to("cuda" if DEV == 0 else "cpu").train()
net.args = get_cfg()                                    # bobot loss bawaan: box 7.5, cls 0.5, dfl 1.5
for p in net.parameters(): p.requires_grad_(True)
for n_, p in net.named_parameters():
    if "dfl" in n_: p.requires_grad_(False)              # DFL adalah deret 0..15 yang tetap
opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-3, weight_decay=5e-4)
hist = []
for step in range(30):
    b = make_batch(random.Random(step).sample(files, min(8, len(files))))
    loss, items = net.loss(b)                            # 1. forward + hitung loss
    opt.zero_grad(); loss.sum().backward()               # 2. backpropagation
    torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    opt.step()                                           # 3. perbarui bobot
    vals = list(items.values()) if isinstance(items, dict) else list(items)
    hist.append([float(v) for v in vals[:3]])
hist = np.array(hist)
plt.figure(figsize=(7, 3))
for k, n_ in enumerate(("box", "cls", "dfl")): plt.plot(hist[:, k], label=n_)
plt.xlabel("langkah"); plt.ylabel("loss"); plt.legend(); plt.title("Demo training"); plt.tight_layout(); plt.show()
print("rata-rata 5 langkah pertama (box, cls, dfl):", hist[:5].mean(0).round(3), "-> 5 terakhir:", hist[-5:].mean(0).round(3))
del net, opt
if DEV == 0: torch.cuda.empty_cache()
# %% [markdown]
# ## 6. Training sebenarnya
# Konfigurasi di bawah dibaca dari `args.yaml` run asli. `optimizer=auto` memilih **{{OPT}}**.
# %%
args = yaml.safe_load(open(ROOT / "args.yaml"))
keys = ["epochs", "patience", "batch", "imgsz", "seed", "deterministic", "optimizer", "amp", "box", "cls", "dfl", "mosaic", "close_mosaic", "fliplr", "hsv_h", "hsv_s", "hsv_v", "scale", "translate"]
print(pd.Series({k: args[k] for k in keys}).to_string())
# %%
RUN_SMOKE = False   # True: 1 epoch pada data contoh, untuk membuktikan pipeline berjalan
RUN_FULL = False    # True: training penuh ({{FULL_TIME}} di GTX 1650), perlu paket {{PKG}}_TRAIN.zip


def write_yaml(split):
    p = ROOT / "data" / f"{split}.yaml"
    p.write_text(yaml.safe_dump({"path": str((ROOT / "data").resolve()), "train": f"images/{split}", "val": "images/val", "names": dict(enumerate(NAMES))}))
    return str(p)


if RUN_FULL or RUN_SMOKE:
    if RUN_FULL: get_train_package()
    YOLO(str(ROOT / "weights" / "yolo11n.pt")).train(
        data=write_yaml("train" if RUN_FULL else "train_sample"), epochs=args["epochs"] if RUN_FULL else 1, patience=args["patience"], batch=args["batch"] if RUN_FULL else 4,
        imgsz=640, seed=0, deterministic=True, optimizer="auto", workers=2 if IN_COLAB else 0, device=DEV, project=str(ROOT / "runs"), name="full" if RUN_FULL else "smoke")
else:
    print("Training dilewati. Hasil run asli ditampilkan di bagian berikut.")
# %% [markdown]
# ## 7. Kurva training run asli (dari `results.csv`)
# %%
df = pd.read_csv(ROOT / "results.csv"); df.columns = df.columns.str.strip()
fig, ax = plt.subplots(1, 4, figsize=(18, 3.6))
for a, k in zip(ax[:3], ("box_loss", "cls_loss", "dfl_loss")):
    a.plot(df.epoch, df[f"train/{k}"], label="train"); a.plot(df.epoch, df[f"val/{k}"], label="val"); a.set_title(k); a.legend(); a.grid(alpha=0.3)
ax[0].set_ylim(0, 3); ax[1].set_ylim(0, 4); ax[2].set_ylim(0, 3)
ax[3].plot(df.epoch, df["metrics/mAP50(B)"], label="mAP50"); ax[3].plot(df.epoch, df["metrics/mAP50-95(B)"], label="mAP50-95"); ax[3].set_title("mAP validation"); ax[3].legend(); ax[3].grid(alpha=0.3)
for a in ax: a.set_xlabel("epoch")
plt.tight_layout(); plt.show()
best = df.loc[df["metrics/mAP50-95(B)"].idxmax()]
print(f"epoch {len(df)} | terbaik epoch {int(best.epoch)} | mAP50 {best['metrics/mAP50(B)']:.4f} | mAP50-95 {best['metrics/mAP50-95(B)']:.4f}")
# %% [markdown]
# ## 8. Verifikasi: checkpoint asli dievaluasi ulang pada validation
# %%
model = YOLO(str(ROOT / "weights" / "best.pt"))
v = model.val(data=write_yaml("train_sample"), split="val", imgsz=640, batch=8, workers=0, device=DEV, plots=False, verbose=False, project=str(ROOT / "runs"), name="val_ulang", exist_ok=True)
print(f"dihitung ulang: mAP50 {v.box.map50:.4f}, mAP50-95 {v.box.map:.4f} | tercatat (epoch terbaik): {best['metrics/mAP50(B)']:.4f}, {best['metrics/mAP50-95(B)']:.4f}")
assert abs(v.box.map50 - best["metrics/mAP50(B)"]) < 0.03
{{VAL_NOTE}}
# %% [markdown]
# ## 9. Hasil test (satu kali evaluasi, tidak diulang)
# Notebook ini hanya menampilkan angka yang tercatat. Gambar test tidak disertakan dalam paket.
# %%
{{TEST_CODE}}
# %% [markdown]
# ## 10. Inferensi pada data validation
# Hijau = label, merah = prediksi (skor ≥ {{CONF}}). Gambar dipilih acak dengan seed tetap. Baris kedua adalah gambar dengan selisih jumlah kotak terbesar, yaitu contoh kegagalan.
# %%
vfiles = sorted((ROOT / "data" / "images" / "val").glob("*.jpg"))


def pair(p):
    r = model.predict(str(p), imgsz=640, conf={{CONF}}, device=DEV, verbose=False)[0]
    im = cv2.cvtColor(r.orig_img, cv2.COLOR_BGR2RGB)
    gt_ = read_yolo(ROOT / "data" / "labels" / "val" / f"{p.stem}.txt", im.shape[1], im.shape[0])
    pr = [(int(c), *map(float, b)) for c, b in zip(r.boxes.cls, r.boxes.xyxy)]
    return im, gt_, pr, [float(s) for s in r.boxes.conf]


rng = random.Random(7)
rand4 = rng.sample(vfiles, 4)
pool = rng.sample(vfiles, min(120, len(vfiles)))
worst = sorted(pool, key=lambda p: -abs(len(pair(p)[1]) - len(pair(p)[2])))[:4]
fig, ax = plt.subplots(2, 4, figsize=(17, 8.5))
for row, group in zip(ax, (rand4, worst)):
    for a, p in zip(row, group):
        im, g, pr, sc = pair(p)
        show(a, im, g, "lime"); show(a, im, pr, "red", sc); a.set_title(f"label {len(g)}, prediksi {len(pr)}", fontsize=9)
plt.tight_layout(); plt.show()
# %%
x = torch.rand(1, 3, 640, 640, device="cuda" if DEV == 0 else "cpu"); m = model.model.to(x.device).eval().float(); ts = []
with torch.no_grad():
    for k in range(50):
        t0 = time.perf_counter(); m(x)
        if DEV == 0: torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
print(f"waktu inferensi median {np.median(ts[10:]) * 1e3:.1f} ms per gambar di perangkat ini (bukan angka ponsel)")
# %% [markdown]
# ## Kesimpulan dan batasan
{{CONCLUSION}}
