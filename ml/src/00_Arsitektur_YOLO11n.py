# %% [markdown]
# # 00. Arsitektur YOLO11n, dibangun dari nol
# **Proyek:** NETRA-VISION, UAS Deep Learning
#
# Model pothole, indoor, dan pintu di notebook 02–05 semuanya memakai arsitektur **YOLO11n**. Di sini arsitekturnya ditulis ulang dengan PyTorch murni, lalu dibuktikan: bobot asli dimuat ke model buatan sendiri dan keluarannya dibandingkan dengan pustaka Ultralytics.
#
# **Alur:** gambar → *backbone* (ekstraksi fitur) → *neck* (gabung fitur multi-skala) → *head* (kotak + kelas).
#
# Arsitektur mengikuti definisi `yolo11.yaml` Ultralytics (AGPL-3.0). Kode di bawah adalah penulisan ulang untuk tujuan belajar.
# %%
import torch, torch.nn as nn
import numpy as np, cv2, matplotlib.pyplot as plt
print("PyTorch", torch.__version__)
# %% [markdown]
# ## 1. Blok dasar: `Conv` = Konvolusi + BatchNorm + SiLU
# - Konvolusi mengekstrak fitur lokal. `stride=2` mengecilkan resolusi setengahnya.
# - BatchNorm menstabilkan distribusi aktivasi. SiLU: $x \cdot \sigma(x)$.
# %%
class Conv(nn.Module):
    def __init__(self, c_in, c_out, k=1, s=1, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, padding=k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c_out, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


x = torch.randn(1, 3, 640, 640)
print("Conv stride 2:", tuple(x.shape), "->", tuple(Conv(3, 16, 3, 2)(x).shape))
# %% [markdown]
# ## 2. `Bottleneck`, `C3k`, dan `C3k2`
# - **Bottleneck**: dua konvolusi dengan *residual connection* (`x + f(x)`), supaya gradien mengalir lancar.
# - **C3k2**: channel dibelah dua. Sebagian diproses, sebagian dilewatkan, lalu semua digabung. Ini hemat parameter (ide CSP).
# %%
class Bottleneck(nn.Module):
    def __init__(self, c_in, c_out, e=0.5):
        super().__init__()
        c = int(c_out * e)
        self.cv1, self.cv2 = Conv(c_in, c, 3), Conv(c, c_out, 3)
        self.add = c_in == c_out

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C3k(nn.Module):
    def __init__(self, c_in, c_out, n=2):
        super().__init__()
        c = c_out // 2
        self.cv1, self.cv2, self.cv3 = Conv(c_in, c), Conv(c_in, c), Conv(2 * c, c_out)
        self.m = nn.Sequential(*[Bottleneck(c, c, e=1.0) for _ in range(n)])

    def forward(self, x):
        return self.cv3(torch.cat([self.m(self.cv1(x)), self.cv2(x)], 1))


class C3k2(nn.Module):
    def __init__(self, c_in, c_out, deep=False, e=0.5):
        super().__init__()
        c = int(c_out * e)
        self.cv1, self.cv2 = Conv(c_in, 2 * c), Conv(3 * c, c_out)
        self.m = nn.ModuleList([C3k(c, c) if deep else Bottleneck(c, c)])

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y += [m(y[-1]) for m in self.m]
        return self.cv2(torch.cat(y, 1))
# %% [markdown]
# ## 3. `SPPF` dan *attention* (`C2PSA`)
# - **SPPF**: max-pooling bertingkat, sehingga satu titik "melihat" area yang lebih luas.
# - **Attention**: $\text{softmax}\left(\frac{Q^T K}{\sqrt{d}}\right) V$. Setiap posisi memberi bobot pada posisi lain.
# %%
class SPPF(nn.Module):
    def __init__(self, c_in, c_out, first_act=True):
        super().__init__()
        c = c_in // 2
        self.cv1, self.cv2 = Conv(c_in, c, act=first_act), Conv(4 * c, c_out)
        self.m = nn.MaxPool2d(5, 1, 2)

    def forward(self, x):
        y = [self.cv1(x)]
        for _ in range(3):
            y.append(self.m(y[-1]))
        return self.cv2(torch.cat(y, 1))


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h, self.d = heads, dim // heads
        self.k = self.d // 2
        self.qkv = Conv(dim, dim + 2 * self.k * heads, act=False)
        self.proj = Conv(dim, dim, act=False)
        self.pe = Conv(dim, dim, 3, g=dim, act=False)          # positional encoding lewat depthwise conv

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(x).view(B, self.h, 2 * self.k + self.d, H * W).split([self.k, self.k, self.d], 2)
        a = (q.transpose(-2, -1) @ k * self.k ** -0.5).softmax(-1)
        out = (v @ a.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        return self.proj(out)


class PSABlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn = Attention(c, max(c // 64, 1))
        self.ffn = nn.Sequential(Conv(c, 2 * c), Conv(2 * c, c, act=False))

    def forward(self, x):
        x = x + self.attn(x)
        return x + self.ffn(x)


class C2PSA(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cv1, self.cv2 = Conv(c, c), Conv(c, c)
        self.m = nn.Sequential(PSABlock(c // 2))

    def forward(self, x):
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat([a, self.m(b)], 1))
# %% [markdown]
# ## 4. `Detect`: kepala deteksi
# Tiga skala (stride 8, 16, 32) untuk objek kecil, sedang, dan besar. Tiap sel memprediksi:
# - **kotak**: 4 sisi × 16 bin. Jarak ke tiap sisi dihitung sebagai nilai harapan distribusi (**DFL**), $\sum_i i \cdot \text{softmax}(z)_i$;
# - **kelas**: satu skor sigmoid per kelas.
# %%
class DFL(nn.Module):
    def __init__(self, bins=16):
        super().__init__()
        self.conv = nn.Conv2d(bins, 1, 1, bias=False).requires_grad_(False)
        self.conv.weight.data[:] = torch.arange(bins, dtype=torch.float).view(1, bins, 1, 1)
        self.bins = bins

    def forward(self, x):
        b, _, a = x.shape
        return self.conv(x.view(b, 4, self.bins, a).transpose(2, 1).softmax(1)).view(b, 4, a)


class Detect(nn.Module):
    def __init__(self, nc, ch, c_cls):
        super().__init__()
        self.nc, self.bins = nc, 16
        c_box = max(16, ch[0] // 4, 64)
        self.cv2 = nn.ModuleList(nn.Sequential(Conv(c, c_box, 3), Conv(c_box, c_box, 3), nn.Conv2d(c_box, 64, 1)) for c in ch)
        self.cv3 = nn.ModuleList(nn.Sequential(
            nn.Sequential(Conv(c, c, 3, g=c), Conv(c, c_cls)),                 # depthwise separable
            nn.Sequential(Conv(c_cls, c_cls, 3, g=c_cls), Conv(c_cls, c_cls)),
            nn.Conv2d(c_cls, nc, 1)) for c in ch)
        self.dfl = DFL()

    def forward(self, feats, strides=(8, 16, 32)):
        boxes, scores = [], []
        for f, box, cls, s in zip(feats, self.cv2, self.cv3, strides):
            b, _, h, w = f.shape
            ltrb = self.dfl(box(f).view(b, 64, -1))                            # jarak kiri, atas, kanan, bawah
            gy, gx = torch.meshgrid(torch.arange(h, device=f.device) + 0.5, torch.arange(w, device=f.device) + 0.5, indexing="ij")
            c = torch.stack([gx.flatten(), gy.flatten()])[None]
            x1y1, x2y2 = c - ltrb[:, :2], c + ltrb[:, 2:]
            boxes.append(torch.cat([(x1y1 + x2y2) / 2, x2y2 - x1y1], 1) * s)   # xywh dalam piksel
            scores.append(cls(f).view(b, self.nc, -1).sigmoid())
        return torch.cat([torch.cat(boxes, 2), torch.cat(scores, 2)], 1)
# %% [markdown]
# ## 5. Merangkai seluruh YOLO11n
# Huruf **n** (nano) berarti kedalaman × 0,50 dan lebar × 0,25 dari definisi dasar.
# %%
class YOLO11n(nn.Module):
    def __init__(self, nc=80, c_cls=80, sppf_act=True):
        super().__init__()
        U, K = lambda: nn.Upsample(scale_factor=2), nn.Identity      # K = penanda Concat
        self.model = nn.ModuleList([
            Conv(3, 16, 3, 2),                 # 0  P1/2
            Conv(16, 32, 3, 2),                # 1  P2/4
            C3k2(32, 64, e=0.25),              # 2
            Conv(64, 64, 3, 2),                # 3  P3/8
            C3k2(64, 128, e=0.25),             # 4
            Conv(128, 128, 3, 2),              # 5  P4/16
            C3k2(128, 128, deep=True),         # 6
            Conv(128, 256, 3, 2),              # 7  P5/32
            C3k2(256, 256, deep=True),         # 8
            SPPF(256, 256, sppf_act),          # 9
            C2PSA(256),                        # 10
            U(), K(), C3k2(384, 128),          # 11-13 naik ke P4
            U(), K(), C3k2(256, 64),           # 14-16 naik ke P3  -> skala kecil
            Conv(64, 64, 3, 2), K(), C3k2(192, 128),             # 17-19 -> skala sedang
            Conv(128, 128, 3, 2), K(), C3k2(384, 256, deep=True),  # 20-22 -> skala besar
            Detect(nc, (64, 128, 256), c_cls)])  # 23
        self.concat_with = {12: 6, 15: 4, 18: 13, 21: 10}

    def forward(self, x, trace=None):
        saved = {}
        for i, layer in enumerate(self.model):
            if i == 23:
                x = layer([saved[16], saved[19], saved[22]])
            elif i in self.concat_with:
                x = torch.cat([x, saved[self.concat_with[i]]], 1)
            else:
                x = layer(x)
            saved[i] = x
            if trace is not None:
                name = "Concat" if i in self.concat_with else type(layer).__name__
                trace.append((i, name, tuple(x.shape), sum(p.numel() for p in layer.parameters())))
        return x


model = YOLO11n().eval()
trace = []
with torch.no_grad():
    model(torch.zeros(1, 3, 640, 640), trace)
print(f"{'no':>3} {'blok':<10} {'keluaran':<22} {'parameter':>10}")
for i, n, s, p in trace:
    print(f"{i:>3} {n:<10} {str(s):<22} {p:>10,}")
print("Total parameter:", f"{sum(p.numel() for p in model.parameters()):,}")
# %% [markdown]
# ## 6. Bukti: bobot asli dimuat ke model buatan sendiri
# Jika arsitektur kita benar, semua bobot harus pas dan keluarannya harus sama dengan Ultralytics.
# %%
from ultralytics import YOLO


def load_mine(path):
    ref = YOLO(str(path)).model.float().eval()
    sd = ref.state_dict()
    head = ref.model[-1]
    act = not isinstance(ref.model[9].cv1.act, nn.Identity)     # versi Ultralytics berbeda memakai aktivasi berbeda di sini
    mine = YOLO11n(nc=head.nc, c_cls=head.cv3[0][-1].in_channels, sppf_act=act).eval()
    mine.load_state_dict(sd, strict=True)                        # strict: semua nama dan ukuran tensor harus cocok
    return mine, ref, act


torch.manual_seed(0)
x = torch.rand(1, 3, 640, 640)
for name in ("yolo11n.pt", "pothole_best.pt"):
    mine, ref, act = load_mine(ROOT / "weights" / name)
    with torch.no_grad():
        a, b = mine(x), ref(x)[0]
    print(f"{name:<16} tensor cocok: {len(ref.state_dict())}  bentuk: {tuple(a.shape)}  aktivasi SPPF.cv1: {'SiLU' if act else 'tidak ada'}  "
          f"beda maksimum: {(a - b).abs().max().item():.6f}")
    assert a.shape == b.shape and (a - b).abs().max() < 1e-2
print("Arsitektur buatan sendiri menghasilkan keluaran yang sama.")
# %% [markdown]
# ## 7. Dari 8.400 kandidat ke deteksi akhir: ambang skor dan NMS
# 8.400 = 80×80 + 40×40 + 20×20. Kotak yang tumpang tindih dibuang dengan *Non-Maximum Suppression*.
# %%
def iou(a, b):
    x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[..., 2] - z[..., 0]) * (z[..., 3] - z[..., 1])
    return inter / (area(a) + area(b) - inter + 1e-9)


def nms(boxes, scores, thr=0.45):
    order, keep = scores.argsort()[::-1], []
    while len(order):
        i = order[0]
        keep.append(i)
        order = order[1:][iou(boxes[i], boxes[order[1:]]) < thr]
    return keep


def letterbox(img, size=640):
    h, w = img.shape[:2]
    r = size / max(h, w)
    nh, nw = round(h * r), round(w * r)
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
    return out


mine, _, _ = load_mine(ROOT / "weights" / "pothole_best.pt")
img = letterbox(cv2.cvtColor(cv2.imread(str(sorted((ROOT / "images").glob("*.jpg"))[0])), cv2.COLOR_BGR2RGB))
with torch.no_grad():
    p = mine(torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255)[0].numpy().T
score = p[:, 4:].max(1)
cand = p[score > 0.40]
xyxy = np.c_[cand[:, :2] - cand[:, 2:4] / 2, cand[:, :2] + cand[:, 2:4] / 2]
keep = nms(xyxy, cand[:, 4])
print(f"kandidat: {len(p)}  lolos ambang 0,40: {len(cand)}  setelah NMS: {len(keep)}")
fig, ax = plt.subplots(1, 2, figsize=(11, 5.5))
for a, idx, t in ((ax[0], range(len(xyxy)), "Sebelum NMS"), (ax[1], keep, "Setelah NMS")):
    a.imshow(img); a.set_title(t); a.axis("off")
    for k in idx:
        x1, y1, x2, y2 = xyxy[k]
        a.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="red", lw=2))
        if t.startswith("Set"):
            a.text(x1, y1 - 5, f"pothole {cand[k, 4]:.2f}", color="white", backgroundcolor="red", fontsize=9)
plt.tight_layout(); plt.show()
# %% [markdown]
# ## Ringkasan
# - YOLO11n terdiri dari 24 blok dengan sekitar 2,6 juta parameter.
# - Model buatan sendiri menerima semua bobot asli dan menghasilkan keluaran yang sama.
# - Notebook 02–04 menjelaskan bagaimana bobotnya dilatih untuk pothole, objek indoor, dan pintu.
#
# Gambar contoh: UGM Pothole Videos v3 (Ihsan, Harjoko, Amrizal), CC BY 4.0, doi:10.17632/5bwfg4v4cd.3.
