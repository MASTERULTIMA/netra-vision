# %% [markdown]
# # 05. Studi kasus: model indoor 5 kelas (Natural vs Balanced)
# **Proyek:** NETRA-VISION, UAS Deep Learning
#
# **Pertanyaan awal:** apakah menyeimbangkan kelas (*oversampling*) memperbaiki YOLO11n pada data yang didominasi kursi?
#
# **Status: hasil ini tidak valid sebagai bukti performa.** Setelah training, pemeriksaan visual menemukan jendela dan fasad bangunan berlabel `Chair`. Notebook ini dipakai sebagai pelajaran: metrik bisa tampak bagus walaupun labelnya salah.
#
# Training asli: Google Colab, 50 epoch maksimum dengan early stopping. Notebook training lengkapnya adalah `TRAIN.ipynb`. Gambar dataset ini tidak disertakan karena label dan perizinannya bermasalah.
# %%
import yaml, numpy as np, pandas as pd, matplotlib.pyplot as plt, torch, torch.nn as nn
from ultralytics import YOLO
NAMES = ["Chair", "Table", "Sofa", "Bed", "Cabinet"]
# %% [markdown]
# ## 1. Ketidakseimbangan kelas
# %%
cd = pd.read_csv(ROOT / "class_distribution.csv")
print(cd.to_string(index=False))
# %% [markdown]
# ## 2. Ide penyeimbangan: *minority oversampling*
# Pada tabel di atas, jumlah gambar berisi kursi dibatasi lebih dulu, lalu gambar berisi kelas langka diduplikasi: Cabinet 4×, Table 3×, Bed 2×, Sofa 1×. Kode berikut adalah **ilustrasi** langkah duplikasinya pada data mainan, bukan skrip asli:
# %%
MULT = {"Cabinet": 4, "Table": 3, "Bed": 2, "Sofa": 1, "Chair": 1}


def oversample(images):
    """images: daftar (nama, himpunan kelas). Faktor gambar = faktor terbesar dari kelas yang dikandungnya."""
    return [n for n, cls in images for _ in range(max(MULT[c] for c in cls))]


toy = [("img1", {"Chair"}), ("img2", {"Chair", "Table"}), ("img3", {"Cabinet"})]
print(oversample(toy))
print("Catatan: duplikasi menambah frekuensi, bukan keragaman. Kelas langka berisiko dihafal (overfit).")
# %% [markdown]
# ## 3. Konfigurasi training
# %%
a = {r: yaml.safe_load(open(ROOT / f"{r}_args.yaml")) for r in ("natural", "balanced")}
keys = ["model", "data", "epochs", "patience", "batch", "imgsz", "optimizer", "seed", "deterministic", "mosaic", "fliplr"]
print(pd.DataFrame({r: {k: v.get(k) for k in keys} for r, v in a.items()}).to_string())
# %% [markdown]
# ## 4. Kurva training (dari `results.csv`)
# %%
D = {r: pd.read_csv(ROOT / f"{r}_results.csv").rename(columns=str.strip) for r in ("natural", "balanced")}
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for r, d in D.items():
    ax[0].plot(d.epoch, d["train/cls_loss"], label=f"{r} train"); ax[0].plot(d.epoch, d["val/cls_loss"], "--", label=f"{r} val")
    ax[1].plot(d.epoch, d["metrics/mAP50(B)"], label=r); ax[2].plot(d.epoch, d["metrics/mAP50-95(B)"], label=r)
for x, t in zip(ax, ("cls loss", "mAP50 validation", "mAP50-95 validation")): x.set_title(t); x.set_xlabel("epoch"); x.legend(); x.grid(alpha=0.3)
plt.tight_layout(); plt.show()
for r, d in D.items(): print(r, "epoch:", len(d), "| mAP50 val terbaik:", round(d["metrics/mAP50(B)"].max(), 4))
# %% [markdown]
# ## 5. Hasil test per kelas (tercatat, tidak boleh diklaim sebagai performa)
# %%
s = pd.read_csv(ROOT / "summary.csv")
print(s.round(3).to_string(index=False))
x = np.arange(len(s)); plt.figure(figsize=(8, 3.4))
plt.bar(x - 0.2, s["Nat_mAP50"], 0.4, label="Natural"); plt.bar(x + 0.2, s["Bal_mAP50"], 0.4, label="Balanced")
plt.xticks(x, s["Class"]); plt.ylabel("mAP50"); plt.legend(); plt.title("mAP50 test per kelas, label bermasalah"); plt.tight_layout(); plt.show()
# %% [markdown]
# ## 6. Struktur checkpoint
# %%
for r in ("natural", "balanced"):
    m = YOLO(str(ROOT / "weights" / f"{r}_best.pt")).model
    print(r, "| kelas:", list(m.names.values()), "| parameter:", f"{sum(p.numel() for p in m.parameters()):,}")
# %% [markdown]
# ## 7. Mengapa metrik bisa menipu
# Simulasi: 100 objek benar dan 60 jendela. Jika jendela **salah dilabeli** sebagai kursi di train, val, dan test sekaligus, model yang meniru kesalahan itu mendapat skor sempurna.
# %%
truth = np.array([1] * 100 + [0] * 60)
wrong_label = np.ones(160, int)
pred = np.ones(160, int)                         # model memanggil semuanya "kursi"
prec = lambda y: (pred[y == 1].sum()) / pred.sum()
print(f"presisi terhadap label yang salah : {prec(wrong_label):.3f}")
print(f"presisi terhadap kenyataan        : {prec(truth):.3f}")
print("Angka di atas hanya simulasi; besarnya kesalahan label pada dataset asli belum diukur.")
# %% [markdown]
# ## Pelajaran
# 1. **Oversampling tidak memperbaiki hasil** pada eksperimen ini: mAP50 test Natural 0,632 dan Balanced 0,593. Karena labelnya bermasalah, arah ini pun tidak bisa dijadikan kesimpulan.
# 2. **Periksa data sebelum percaya metrik.** Label salah yang konsisten di semua split tidak terlihat dari mAP.
# 3. Temuan ini mendorong proyek membangun dataset baru dengan lisensi dan status label yang jelas (notebook 03), serta audit label pada SANPO (notebook 01).
