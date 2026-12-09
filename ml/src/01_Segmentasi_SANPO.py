# %% [markdown]
# # 01. Segmentasi permukaan jalan: MobileNetV3 + LR-ASPP pada dataset SANPO
# **Proyek:** NETRA-VISION, UAS Deep Learning
#
# **Pertanyaan:** apakah bobot awal ImageNet (*transfer learning*) lebih baik daripada inisialisasi acak untuk segmentasi permukaan yang bisa dilalui pejalan kaki?
#
# **Ini bukan model pathfinding.** Model memberi kelas pada setiap piksel. Model tidak menghitung rute, jarak, atau arah, dan belum boleh dipakai sebagai panduan berjalan.
#
# | Kode | Inisialisasi backbone | Data train |
# | :-- | :-- | --: |
# | R1 | ImageNet (*pretrained*) | 1.721 frame |
# | R2 | acak | 1.721 frame |
# | R3 / R4 | sama dengan R1 / R2, tanpa 10 frame yang masih ragu | 1.711 frame |
#
# Data: **SANPO** (Google Research, CC BY 4.0). Training asli: GTX 1650, 8 November 2026. Angka hasil training di notebook ini dibaca dari log run asli.
# %%
import json, math, time, csv
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F, timm
import pandas as pd, matplotlib.pyplot as plt

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["walkable_surface", "not_walkable", "edge_dropoff (tangga)"]
IGNORE, IN_W, IN_H = 255, 512, 288
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
cfg = json.load(open(ROOT / "config.json"))
print("timm", timm.__version__, "| PyTorch", torch.__version__, "| perangkat:", torch.cuda.get_device_name(0) if DEV == "cuda" else "CPU")
# %% [markdown]
# ## 1. Data dan pembentukan label
# SANPO punya 31 kelas. Kelas itu dipetakan ke 3 kelas NETRA; sisanya `ignore` (255), tidak ikut dihitung.
# %%
mp = pd.read_csv(ROOT / "sanpo_to_netra.csv")
for k, g in mp.groupby("netra_class"):
    print(f"{k:<17}", ", ".join(g.sanpo_name))
pd.DataFrame({"split": ["train", "validation", "test"], "sesi": [20, 5, 2], "frame": [1721, 408, 194]}).pipe(lambda d: print("\n", d.to_string(index=False)))
print("\nSplit dilakukan per SESI rekaman, supaya frame yang berdekatan tidak bocor antara train dan test.")
# %%
def read_pair(folder, name):
    img = cv2.cvtColor(cv2.imread(str(ROOT / folder / "img" / f"{name}.webp"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return img, cv2.imread(str(ROOT / folder / "mask" / f"{name}.png"), cv2.IMREAD_UNCHANGED)


def load_folder(folder):
    names = sorted(p.stem for p in (ROOT / folder / "img").glob("*.webp"))
    pairs = [read_pair(folder, n) for n in names]
    return names, np.stack([a for a, _ in pairs]), np.stack([b for _, b in pairs])


COLORS = np.array([[0, 200, 0], [220, 0, 0], [255, 220, 0]], np.uint8)


def overlay(img, mask, a=0.45):
    out = img.copy()
    v = mask != IGNORE
    out[v] = ((1 - a) * img[v] + a * COLORS[mask[v]]).astype(np.uint8)
    return out


tn, timg, tmsk = load_folder("train_sample")
vn, vimg, vmsk = load_folder("val")
print("contoh train:", timg.shape, "| validation lengkap:", vimg.shape)
has = [i for i in range(len(tn)) if (tmsk[i] == 2).sum() > 3000][:2] + [0]
fig, ax = plt.subplots(len(has), 2, figsize=(11, 3.2 * len(has)))
for r, i in enumerate(has):
    ax[r, 0].imshow(timg[i]); ax[r, 1].imshow(overlay(timg[i], tmsk[i]))
    for a in ax[r]: a.axis("off")
ax[0, 0].set_title("Gambar"); ax[0, 1].set_title("Label: hijau walkable, merah not walkable, kuning tangga")
plt.tight_layout(); plt.show()
# %% [markdown]
# ## 2. Ketidakseimbangan kelas dan bobot loss
# Piksel tangga kurang dari 1%. Tanpa bobot, model bisa mengabaikan tangga dan tetap tampak akurat.
#
# $$w_c = \frac{f_c^{-0.5}}{\sum_k f_k \, f_k^{-0.5}}$$
# %%
cnt = cfg["train_pixel_counts"]
f = np.array([cnt["0"], cnt["1"], cnt["2"]], float); f /= f.sum()
w = f ** -0.5; w /= (f * w).sum()
for c, a, b in zip(CLASSES, f, w):
    print(f"{c:<24} proporsi {a * 100:6.2f}%   bobot {b:.3f}")
weights = torch.tensor(w, dtype=torch.float32, device=DEV)
assert np.allclose(w, cfg["recorded_class_weights"], atol=1e-6); print("Sama dengan bobot yang tercatat pada run asli.")
# %% [markdown]
# ## 3. Arsitektur
# ```
# gambar 3x288x512
#    │  MobileNetV3-Large (backbone, depthwise separable conv + squeeze-excite)
#    ├── fitur stride 8  : 40 channel  (detail tepi)
#    └── fitur stride 16 : 960 channel (konteks), dilated
#             │
#        LR-ASPP: conv 1x1 (128) × gerbang global-average-pool + sigmoid
#             │ upsample ke stride 8
#    klasifikasi(40) + klasifikasi(128) → upsample → 3x288x512
# ```
# %%
class LRASPPHead(nn.Module):
    """Lite R-ASPP (Howard dkk. 2019, 'Searching for MobileNetV3')."""

    def __init__(self, low_ch, high_ch, n_cls, inter=128):
        super().__init__()
        self.cbr = nn.Sequential(nn.Conv2d(high_ch, inter, 1, bias=False), nn.BatchNorm2d(inter), nn.ReLU(inplace=True))
        self.scale = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(high_ch, inter, 1, bias=False), nn.Sigmoid())
        self.low_classifier = nn.Conv2d(low_ch, n_cls, 1)
        self.high_classifier = nn.Conv2d(inter, n_cls, 1)

    def forward(self, low, high):
        x = self.cbr(high) * self.scale(high)                       # konteks × perhatian per channel
        x = F.interpolate(x, size=low.shape[-2:], mode="bilinear", align_corners=False)
        return self.low_classifier(low) + self.high_classifier(x)   # gabung detail dan konteks


class SegModel(nn.Module):
    def __init__(self, init):
        super().__init__()
        self.backbone = timm.create_model("mobilenetv3_large_100", pretrained=False, features_only=True, out_indices=(2, 4), output_stride=16)
        if init == "pretrained":
            sd = torch.load(ROOT / "weights" / "mobilenetv3_imagenet.bin", map_location="cpu", weights_only=True)
            own = self.backbone.state_dict()
            self.backbone.load_state_dict({k: sd[k] for k in own}, strict=True)   # kepala klasifikasi ImageNet dibuang
        self.head = LRASPPHead(*self.backbone.feature_info.channels(), 3)

    def forward(self, x):
        low, high = self.backbone(x)
        return F.interpolate(self.head(low, high), size=x.shape[-2:], mode="bilinear", align_corners=False)


torch.manual_seed(0)
m = SegModel("pretrained").eval()
with torch.no_grad():
    x = torch.zeros(1, 3, IN_H, IN_W)
    low, high = m.backbone(x)
    print("masukan", tuple(x.shape), "\nfitur stride 8 ", tuple(low.shape), "\nfitur stride 16", tuple(high.shape), "\nkeluaran", tuple(m(x).shape))
n = lambda z: sum(p.numel() for p in z.parameters())
print(f"parameter: backbone {n(m.backbone):,} + head {n(m.head):,} = {n(m):,}")
# %% [markdown]
# ## 4. Augmentasi
# *Zoom-crop* 1,0–1,5×, flip horizontal, dan jitter warna ±20%. Gambar memakai interpolasi bilinear; mask memakai *nearest* supaya ID kelas tidak tercampur.
# %%
def augment_batch(img, msk, gen):
    B, H, W, _ = img.shape
    oi, om = [], []
    zmin, zmax = cfg["zoom_range"]
    for b in range(B):
        r = torch.rand(6, generator=gen).tolist()
        z = zmin + (zmax - zmin) * r[0]
        cw, ch = int(round(W / z)), int(round(H / z))
        x0, y0 = int(r[1] * (W - cw)), int(r[2] * (H - ch))
        xi = img[b:b + 1, y0:y0 + ch, x0:x0 + cw].permute(0, 3, 1, 2).float()
        xm = msk[b:b + 1, y0:y0 + ch, x0:x0 + cw].unsqueeze(1).float()
        xi = F.interpolate(xi, size=(IN_H, IN_W), mode="bilinear", align_corners=False, antialias=True)
        xm = F.interpolate(xm, size=(IN_H, IN_W), mode="nearest")
        if r[3] < cfg["hflip_p"]:
            xi, xm = xi.flip(-1), xm.flip(-1)
        oi.append(xi); om.append(xm)
    x, y = torch.cat(oi) / 255.0, torch.cat(om)[:, 0].long()
    u = ((torch.rand(B, 3, generator=gen) * 2 - 1) * cfg["color_jitter"] + 1).to(x.device)
    x = x * u[:, 0].view(B, 1, 1, 1)                                             # kecerahan
    mu = x.mean(dim=(1, 2, 3), keepdim=True); x = (x - mu) * u[:, 1].view(B, 1, 1, 1) + mu    # kontras
    g = 0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:]; x = ((x - g) * u[:, 2].view(B, 1, 1, 1) + g).clamp(0, 1)   # saturasi
    return normalize01(x).contiguous(), y.contiguous()


def normalize01(x):
    return (x - torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)) / torch.tensor(STD, device=x.device).view(1, 3, 1, 1)


def to_input(a):
    return normalize01(torch.from_numpy(np.ascontiguousarray(a)).to(DEV).permute(0, 3, 1, 2).contiguous().float() / 255)


i = has[0]
ax_, ay_ = augment_batch(torch.from_numpy(timg[[i] * 4]), torch.from_numpy(tmsk[[i] * 4]), torch.Generator().manual_seed(1))
fig, ax = plt.subplots(1, 4, figsize=(15, 2.6))
for k in range(4):
    im = ((ax_[k] * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)).permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
    ax[k].imshow(overlay(im, ay_[k].numpy().astype(np.uint8), 0.3)); ax[k].axis("off")
plt.suptitle("Satu gambar, empat hasil augmentasi"); plt.tight_layout(); plt.show()
# %% [markdown]
# ## 5. Metrik
# - **IoU** per kelas: $\frac{TP}{TP+FP+FN}$; **mIoU** = rata-rata tiga kelas.
# - **Near-field FWR** (*false walkable rate*): dari piksel sepertiga bawah yang diprediksi walkable, berapa yang sebenarnya bukan. Ini kesalahan paling berbahaya.
# %%
def confusion(pred, gt):
    v = gt != IGNORE
    return torch.bincount(gt[v].long() * 3 + pred[v].long(), minlength=9).view(3, 3).cpu().double().numpy()


def iou_from(c):
    tp = np.diag(c)
    return tp / np.maximum(c.sum(0) + c.sum(1) - tp, 1)


@torch.no_grad()
def validate(model, imgs, msks, bs=16):
    model.eval()
    c, nf, y0 = np.zeros((3, 3)), np.zeros((3, 3)), 2 * IN_H // 3
    for s in range(0, len(imgs), bs):
        y = torch.from_numpy(msks[s:s + bs]).to(DEV)
        with torch.autocast(DEV, dtype=torch.float16 if DEV == "cuda" else torch.bfloat16):
            p = model(to_input(imgs[s:s + bs])).argmax(1)
        c += confusion(p, y); nf += confusion(p[:, y0:], y[:, y0:])
    iou = iou_from(c)
    return {"iou": iou, "miou": iou.mean(), "near_fwr": (nf[1, 0] + nf[2, 0]) / nf[:, 0].sum(), "conf": c}
# %% [markdown]
# ## 6. Loop training lengkap
# AdamW, *warmup* linear 2 epoch lalu *cosine decay*, *mixed precision*, *class-weighted cross-entropy*, frame tangga diulang 2×, dan *early stopping* (patience 10) berdasarkan mIoU validation.
# %%
def lr_at(step, per_epoch, epochs, base):
    warm, total = per_epoch * min(cfg["warmup_epochs"], epochs), per_epoch * epochs
    if step < warm:
        return base * (step + 1) / warm
    return base * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def train(init, imgs, msks, epochs, batch, val=None, seed=0, patience=10, verbose=True):
    np.random.seed(seed); torch.manual_seed(seed)
    model = SegModel(init).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(DEV, enabled=DEV == "cuda")
    gen = torch.Generator().manual_seed(seed)
    stairs = [i for i in range(len(imgs)) if (msks[i] == 2).any()]
    per_epoch = math.ceil((len(imgs) + len(stairs)) / batch)
    hist, best, best_state, bad = [], -1, None, 0
    for ep in range(epochs):
        model.train(); t0, tot = time.time(), []
        order = np.array(list(range(len(imgs))) + stairs); np.random.default_rng(seed * 100003 + ep).shuffle(order)
        for k in range(per_epoch):
            for g in opt.param_groups:
                g["lr"] = lr_at(ep * per_epoch + k, per_epoch, epochs, cfg["lr"])
            ids = np.sort(order[k * batch:(k + 1) * batch])
            if len(ids) < 2:
                continue
            x, y = augment_batch(torch.from_numpy(imgs[ids]).to(DEV), torch.from_numpy(msks[ids]).to(DEV), gen)
            with torch.autocast(DEV, dtype=torch.float16 if DEV == "cuda" else torch.bfloat16):
                out = model(x)
            loss = F.cross_entropy(out.float(), y, weight=weights, ignore_index=IGNORE)   # 1. hitung loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()                                                  # 2. backpropagation
            scaler.step(opt); scaler.update()                                              # 3. perbarui bobot
            tot.append(loss.item())
        row = {"epoch": ep, "loss": float(np.mean(tot))}
        if val is not None:
            row["val_miou"] = validate(model, *val)["miou"]
            if row["val_miou"] > best:
                best, bad, best_state = row["val_miou"], 0, {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
        hist.append(row)
        if verbose:
            print({k: round(v, 4) for k, v in row.items()}, f"{time.time() - t0:.1f} s", flush=True)
        if val is not None and bad >= patience:
            print("early stopping"); break
    return model, pd.DataFrame(hist), best_state
# %% [markdown]
# ### 6a. Demo kecil: loop ini benar-benar belajar
# Hanya 48 gambar contoh dan 8 epoch, untuk memperlihatkan mekanismenya. **Angkanya bukan hasil penelitian** dan tidak dibandingkan dengan R1 atau R2.
# %%
demo = {}
for init in ("pretrained", "random"):
    _, demo[init], _ = train(init, timg, tmsk, epochs=8, batch=8, verbose=False)
    print(f"{init:<11} loss epoch pertama {demo[init].loss.iloc[0]:.3f} -> terakhir {demo[init].loss.iloc[-1]:.3f}")
plt.figure(figsize=(6, 3))
for k, d in demo.items(): plt.plot(d.epoch, d.loss, marker="o", label=k)
plt.yscale("log"); plt.xlabel("epoch"); plt.ylabel("train loss"); plt.legend(); plt.title("Demo 48 gambar"); plt.tight_layout(); plt.show()
# %% [markdown]
# ### 6b. Training penuh (opsional)
# Ubah `RUN_FULL = True`. Perlu paket `NETRA_UAS_01_SANPO_TRAIN.zip`. Di GTX 1650, R1 asli memakan sekitar 66 menit. Hasil di GPU lain bisa sedikit berbeda.
# %%
RUN_FULL = False
if RUN_FULL:
    get_train_package()
    _, fi, fm = load_folder("train")
    full, hist, state = train("pretrained", fi, fm, cfg["max_epochs"], cfg["batch_size"], val=(vimg, vmsk))
    torch.save(state, ROOT / "R1_ulang.pt")
else:
    print("Training penuh dilewati. Hasil run asli ditampilkan di bagian berikut.")
# %% [markdown]
# ## 7. Kurva training run asli (dari `log.csv`)
# %%
logs = {r: pd.read_csv(ROOT / "logs" / f"{r}.csv") for r in ("R1", "R2", "R3", "R4")}
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for r, d in logs.items():
    ax[0].plot(d.epoch, d.train_loss, label=r); ax[1].plot(d.epoch, d.val_miou, label=r); ax[2].plot(d.epoch, d.val_iou_edge_dropoff, label=r)
for a, t in zip(ax, ("Train loss", "mIoU validation", "IoU tangga validation")):
    a.set_title(t); a.set_xlabel("epoch"); a.grid(alpha=0.3); a.legend()
ax[0].set_yscale("log"); plt.tight_layout(); plt.show()
print(pd.DataFrame([{"run": r, "epoch terbaik": int(d.val_miou.idxmax()), "epoch terakhir": int(d.epoch.iloc[-1]), "mIoU val terbaik": round(d.val_miou.max(), 4)} for r, d in logs.items()]).to_string(index=False))
# %% [markdown]
# ## 8. Verifikasi: checkpoint asli dievaluasi ulang pada validation
# Seluruh 408 frame validation dihitung ulang dan dibandingkan dengan log.
# %%
models, res = {}, {}
for r in ("R1", "R2"):
    models[r] = SegModel("random").to(DEV)
    models[r].load_state_dict(torch.load(ROOT / "weights" / f"{r}_best.pt", map_location="cpu", weights_only=True)["model"])
    res[r] = validate(models[r], vimg, vmsk)
    print(f"{r}: mIoU dihitung ulang {res[r]['miou']:.4f} | tercatat di log {logs[r].val_miou.max():.4f} | IoU per kelas {np.round(res[r]['iou'], 3)} | near FWR {res[r]['near_fwr']:.3f}")
    assert abs(res[r]["miou"] - logs[r].val_miou.max()) < 0.003
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, r in zip(ax, res):
    c = res[r]["conf"] / res[r]["conf"].sum(1, keepdims=True)
    a.imshow(c, cmap="Blues", vmin=0, vmax=1); a.set_title(f"{r}: confusion matrix (per baris)"); a.set_xlabel("prediksi"); a.set_ylabel("label")
    lab = ["walkable", "not walk.", "tangga"]; a.set_xticks(range(3), lab); a.set_yticks(range(3), lab)
    for y in range(3):
        for x in range(3): a.text(x, y, f"{c[y, x]:.2f}", ha="center", va="center", color="white" if c[y, x] > 0.5 else "black")
plt.tight_layout(); plt.show()
# %% [markdown]
# ## 9. Hasil test (satu kali evaluasi, tidak diulang)
# Test dievaluasi sekali setelah model dibekukan. Notebook ini hanya menampilkan angka yang tercatat; gambar test tidak disertakan.
# %%
t = json.load(open(ROOT / "test_metrics.json"))
rows = [("mIoU", "macro_miou"), ("IoU walkable", "iou_walkable_surface"), ("IoU not walkable", "iou_not_walkable"), ("IoU tangga", "iou_edge_dropoff"),
        ("recall tangga", "recall_edge_dropoff"), ("near-field FWR", "near_pixel_fwr"), ("tangga dekat: terdeteksi", "edge_inst_detected_rate"), ("tangga dekat: dianggap walkable", "edge_inst_missed_rate")]
print(pd.DataFrame([{"metrik": a, "R1 (ImageNet)": round(t["R1_A_pretrained_all"][k], 3), "R2 (acak)": round(t["R2_B_random_all"][k], 3)} for a, k in rows]).to_string(index=False))
print("\nHanya 2 sesi test dan 1 seed, jadi besarnya selisih belum bisa dipastikan.")
# %% [markdown]
# ## 10. Contoh prediksi pada validation
# Tiga baris pertama dipilih karena paling banyak memuat tangga, baris terakhir karena R1 paling banyak keliru menyebut area dekat sebagai walkable.
# %%
@torch.no_grad()
def predict(model, img):
    return model(to_input(img[None])).argmax(1)[0].cpu().numpy().astype(np.uint8)


y0 = 2 * IN_H // 3
by_stairs = list(np.argsort([-(vmsk[k] == 2).sum() for k in range(len(vn))]))
sess = lambda k: vn[k].split("__")[1]
pick, seen = [], set()
for k in by_stairs:
    if sess(k) not in seen:
        pick.append(k); seen.add(sess(k))
    if len(pick) == 3: break
fw = [((predict(models["R1"], vimg[k])[y0:] == 0) & np.isin(vmsk[k][y0:], (1, 2))).sum() for k in range(len(vn))]
pick.append(int(np.argmax(fw)))
fig, ax = plt.subplots(len(pick), 4, figsize=(17, 2.7 * len(pick)))
for r, k in enumerate(pick):
    for a, (t_, im) in zip(ax[r], (("Gambar", vimg[k]), ("Label", overlay(vimg[k], vmsk[k])), ("R1", overlay(vimg[k], predict(models["R1"], vimg[k]))), ("R2", overlay(vimg[k], predict(models["R2"], vimg[k]))))):
        a.imshow(im); a.axis("off")
        if r == 0: a.set_title(t_)
plt.tight_layout(); plt.show()
# %%
x = to_input(vimg[:1]); models["R1"].eval(); ts = []
with torch.no_grad():
    for k in range(60):
        t0 = time.perf_counter(); models["R1"](x).argmax(1)
        if DEV == "cuda": torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
print(f"waktu inferensi R1 median {np.median(ts[10:]) * 1e3:.1f} ms per gambar di perangkat ini (bukan angka ponsel)")
# %% [markdown]
# ## Kesimpulan dan batasan
# - **R1 lebih tinggi dari R2** pada validation dan test. Arahnya konsisten, tetapi selang selisih di validation masih memuat 0, test hanya 2 sesi, dan tiap run memakai satu seed.
# - **Tangga adalah kelas terlemah**, meskipun bobot loss-nya paling besar.
# - **Sebagian besar kesalahan walkable di validation** berasal dari permukaan berlabel `road`. Sebagian terlihat seperti jalur pejalan kaki, dan hal ini masih ditinjau manusia.
# - Data berasal dari luar ruangan di Amerika, kamera dada ZED. **Belum divalidasi untuk Indonesia, dalam ruangan, atau ponsel.**
# - Bobot ImageNet pada R1 hanya untuk riset dan belum boleh dibundel ke aplikasi.
#
# **Atribusi:** Waghmare dkk., "SANPO: A Scene Understanding, Accessibility and Human Navigation Dataset", WACV 2025. CC BY 4.0. Perubahan: subset sesi, kelas dipetakan ulang, dan ukuran diperkecil.
