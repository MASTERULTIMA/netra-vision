# Notebook UAS Deep Learning: NETRA-VISION

Setiap notebook berdiri sendiri: kode data, arsitektur, loss, loop training, kurva run asli, evaluasi ulang pada validation, dan contoh kegagalan.

| Notebook | Isi | Paket wajib | Paket training (opsional) |
| :-- | :-- | :-- | :-- |
| `00_Arsitektur_YOLO11n` | YOLO11n ditulis dari nol; bobot asli dimuat dan keluarannya dibandingkan | `NETRA_UAS_00_ARSITEKTUR.zip` (13 MB) | – |
| `01_Segmentasi_SANPO` | MobileNetV3 + LR-ASPP; ImageNet vs inisialisasi acak | `NETRA_UAS_01_SANPO.zip` (130 MB) | `..._TRAIN.zip` (595 MB) |
| `02_Pothole_YOLO11n` | Deteksi lubang jalan | `NETRA_UAS_02_POTHOLE.zip` (149 MB) | `..._TRAIN.zip` (376 MB) |
| `03_Indoor_OpenImages_YOLO11n` | Chair, couch, bed; fine-tuned vs COCO | `NETRA_UAS_03_INDOOR.zip` (223 MB) | `..._TRAIN.zip` (1,0 GB) |
| `04_Pintu_YOLO11n` | Deteksi pintu; tidak lolos kriteria | `NETRA_UAS_04_PINTU.zip` (174 MB) | `..._TRAIN.zip` (827 MB) |
| `05_Studi_Kasus_Indoor_Lama` | Natural vs Balanced; hasil tidak valid karena label | `NETRA_UAS_05_INDOOR_LAMA.zip` (11 MB) | – |

**Catatan repositori:** paket ZIP (`packages/`) **tidak** disimpan di Git karena berisi dataset dan bobot dengan syarat lisensi. Notebook di `notebooks/` sudah memuat keluaran eksekusi, jadi hasilnya bisa dibaca tanpa paket. Folder `dataset/` berisi skrip dan metadata sumber data (lisensi di `dataset/metadata/sources.csv`). `tools/build.py` masih memakai path workspace pengembangan asli.

## Menjalankan di Colab
1. Buat folder `NETRA_UAS` di My Drive. Unggah paket ZIP wajib dari `packages/`. **Jangan diekstrak.**
2. Buka notebook dari `notebooks/` lewat *File > Upload notebook*.
3. *Runtime > Change runtime type > T4 GPU*, lalu *Run all*.
4. Untuk training: ubah `RUN_SMOKE` atau `RUN_FULL` menjadi `True`. `RUN_FULL` membutuhkan paket `_TRAIN.zip`.

## Yang sudah dan belum diuji
- **Sudah:** semua sel dijalankan berurutan di laptop (GTX 1650) dari ZIP yang sama. Keluaran di notebook berasal dari eksekusi itu. Jalur training juga diuji: smoke 1 epoch untuk notebook 02 dan 03, jalur `RUN_FULL` dengan 1 epoch untuk 01, dan 1 epoch pada 2% data untuk 04.
- **Belum:** dijalankan di Google Colab. Versi PyTorch Colab berbeda, jadi coba sekali sebelum presentasi.
- **Test tidak diulang.** Angka test dibaca dari hasil evaluasi yang tercatat, dan tidak ada gambar test di dalam paket.

## Batasan pemakaian
- Simpan paket di Drive pribadi. Jangan dibagikan publik: dataset punya syarat atribusi (file `ATTRIBUTION` di tiap paket), dan bobot ImageNet pada SANPO R1 hanya untuk riset.
- Ultralytics dan YOLO11n berlisensi AGPL-3.0.
- Segmentasi SANPO **bukan** pathfinding dan belum divalidasi untuk Indonesia, dalam ruangan, atau ponsel.

## Membangun ulang
`tools/build.py packages --train` lalu `tools/build.py notebooks` (memakai `envs/netra_yolo`). Sumber sel ada di `src/`.
