```markdown
---
title: "NETRA-VISION: Sistem Asistensi Tunanetra Multimoda Berbasis Edge-AI Menggunakan YOLO11 Nano dan 3D Spatial Audio dengan Mekanisme Sakelar Kontekstual"
date: 2026-09-07
tags:
  - proposal
  - edge-ai
  - computer-vision
  - yolo11
  - assistive-technology
  - accessibility
status: Draft
---

# NETRA-VISION: Sistem Asistensi Tunanetra Multimoda Berbasis Edge-AI Menggunakan YOLO11 Nano dan 3D Spatial Audio dengan Mekanisme Sakelar Kontekstual

> [!NOTE]
> Dokumen ini dirancang sebagai rujukan proposal teknis dan dokumentasi sistem untuk perlombaan inovasi teknologi, PKM-KC, maupun kompetisi prototipe aplikatif.

---

## 1. Deskripsi Konseptual

**NETRA-VISION** adalah sistem pemandu mandiri portabel yang mentransformasikan kamera ponsel pintar menjadi indra penglihatan artifisial dan earphone konduksi tulang (*bone-conduction*) sebagai indra pendengaran spasial bagi penyandang tunanetra.

Sistem beroperasi sepenuhnya secara luring (*offline*) pada perangkat ponsel (*on-device inference*) untuk menjamin latensi ultra-rendah dan perlindungan privasi. Keunggulan utamanya terletak pada **efisiensi komputasi dinamis** melalui **sakelar kontekstual (*dynamic mode-switching*)**, serta penyampaian arahan berbasis **audio 3D binaural** yang mengurangi beban kognitif pengguna dibandingkan instruksi suara sintetis konvensional.

---

## 2. Arsitektur & Tumpukan Teknologi (*Technology Stack*)

### A. Perangkat Keras (*Hardware Integration*)

| Komponen | Spesifikasi Teknis | Peran & Fungsi |
| :--- | :--- | :--- |
| **Ponsel Pintar** | Kamera *ultra-wide/wide*, Sensor IMU, Akselerator NPU | Unit komputasi utama (*edge engine*) dan penangkap citra real-time |
| **Earphone Konduksi Tulang** | Koneksi Bluetooth Low Latency (aptX/AAC), *Open-ear design* | Penghantar umpan balik audio spasial tanpa menutup liang telinga |
| **Chest Harness / Lanyard Mount** | Dudukan dada elastis dengan sudut kemiringan tetap ~75° | Menjaga stabilitas orientasi kamera sejajar arah langkah tubuh |

### B. Perangkat Lunak & Kecerdasan Buatan (*Software & AI Stack*)

* **Model Deteksi Objek & Rintangan:** YOLO11 Nano (`yolo11n`), dikuantisasi ke format **INT8** untuk pemrosesan berkecepatan tinggi dengan alokasi memori minimal.
* **Model Klasifikasi Ruangan & OCR:** Lightweight Scene Classifier (berbasis *MobileNetV4-Small*) dipadukan dengan *Edge-OCR* ringan untuk mendeteksi konteks tata ruang serta membaca papan penanda pintu (*doorplate signage*).
* **Kerangka Kerja Inferensi Edge:** TensorFlow Lite (TFLite) atau ONNX Runtime Mobile terakselerasi Android Neural Networks API (NNAPI).
* **Engine Audio Spasial:** Pustaka audio berbasis HRTF (*Head-Related Transfer Function*) seperti Google Resonance Audio atau OpenAL untuk merender koordinat 3D menjadi suara binaural.
* **Sensor Fusion:** Filter komplementer untuk menyelaraskan data kamera dengan sensor akselerometer dan giroskop (IMU).

---

## 3. Cara Kerja Fitur & Pipeline Teknis


```

[ Kamera Ponsel ] + [ Sensor IMU ]
│
▼
[ Pipeline Pra-Pemrosesan Citra ] (Resizing ke 416x416 / INT8 Normalization)
│
▼
[ Modul Sakelar Kontekstual ] ── (Menerima input tombol earphone / gestur)
│
┌─────┴────────────────────────┬────────────────────────┐
▼                              ▼                        ▼
[ Mode 1: Navigasi ]    [ Mode 2: Ruangan ]     [ Mode 3: Pencarian ]
YOLO11n Hazard Engine   Room Identifier Engine  Target Locator Engine
│                              │                        │
└──────────────────────────────┼────────────────────────┘
▼
[ Dynamic Priority & Audio Engine ]
├─ Spatial 3D Earcon (Ketukan 3D)
└─ TTS Verbal Singkat (Deskripsi Ruang & Peringatan Kritis)
│
▼
[ Transmisi ke Bone-Conduction Earphone ]

```

### 1. Deteksi Rintangan Multiketinggian & Kedalaman
* Citra video ditangkap pada kecepatan 30 frame per detik.
* Frame diproses oleh YOLO11 Nano untuk mendeteksi rintangan:
  * **Area Kepala/Dada (*Overhead Hazards*):** Dahan pohon, plang toko, portal parkir.
  * **Area Langkah (*Ground Hazards*):** Lubang got, anak tangga turun (*drop-off*), tiang, batu pembatas.
* Estimasi kedalaman monokuler menghitung jarak rintangan secara matematis berdasarkan rasio dimensi kotak pembatas (*bounding box*) terhadap bidang fokal kamera.

### 2. Sintesis Navigasi Audio Spasial 3D (*Binaural Earcon*)
* Sistem tidak mengandalkan ucapan teks-ke-suara yang panjang saat bernavigasi.
* Ruang dengar dibagi menjadi koordinat azimuth virtual:
  * **Jalur Bersih:** Terdengar ketukan halus ritmis di telinga kanan jika area aman berada di sebelah kanan.
  * **Rintangan Mendekat:** Muncul sinyal audio (*earcon*) dengan frekuensi ketukan yang makin cepat seiring berkurangnya jarak fisik rintangan.
  * **Peringatan Kritis:** Terdengar sinyal nada tinggi darurat di kedua telinga secara simultan jika terdeteksi turunan tangga curam atau rintangan mendadak di jalur langkah.

---

## 4. Spesifikasi Tiga Mode Operasional (Mekanisme Sakelar Kontekstual)

> [!TIP]
> Sakelar kontekstual memastikan efisiensi baterai dan RAM ponsel karena sistem hanya mengeksekusi model deep learning yang relevan dengan skenario aktif.

### A. Mode Navigasi Jalan (*Moving Scenario*)
* **Status Kerja:** Mode bawaan (*default*).
* **Fokus Deteksi:** Deteksi rintangan dinamis, trotoar, jalur pemandu kuning (*guiding block*), penyeberangan jalan, dan estimasi jarak langkah.
* **Bentuk Output:** 90% Audio Spasial 3D (Earcon ritmis) dan 10% ucapan verbal singkat khusus kondisi bahaya mendesak.

### B. Mode Pengenal Ruangan (*Room Identifier Engine*)
* **Pemicu Perpindahan:** Tekan dua kali (*double click*) tombol media pada earphone.
* **Fokus Deteksi:**
  * **Klasifikasi Interior:** Mengenali tipe ruangan berdasarkan ciri tata letak dan perabot utama (misal: "Kamar Mandi/Toilet", "Dapur", "Ruang Rapat", "Lobi").
  * **Deteksi Pintu & Landmark:** Menemukan daun pintu terbuka/tertutup, kenop pintu, dan lorong keluar.
  * **Pembacaan Plang Pintu (*Signage OCR*):** Membaca teks penanda fasilitas publik (misal: tulisan "Toilet Pria", "Lift", "Pintu Darurat", "Ruang Dokter").
* **Bentuk Output:** *Text-to-Speech* (TTS) deskriptif ringkas saat memasuki zona baru (contoh: *"Memasuki area lobi, lift terdeteksi 3 meter arah jam 11"*) atau saat kamera membaca papan nama ruangan.

### C. Mode Pencarian Barang (*Find My Item*)
* **Pemicu Perpindahan:** Tekan lama (*long press*) tombol media earphone disertai input suara singkat (misal: *"Kunci"* atau *"Botol"*).
* **Fokus Deteksi:** Model memfilter keluaran deteksi hanya pada kelas objek target yang diminta pengguna di dalam ruangan.
* **Bentuk Output:** Sistem radar akustik. Bunyi titik-titik berulang yang intensitas dan temponya memuncak saat arah lensa kamera tegak lurus mengarah ke benda target.

---

## 5. Keunggulan Kompetitif Proyek

* **Zero Latency & Privacy-Preserving:** Seluruh pemrosesan berjalan di tingkat perangkat (*Edge Computing*), menghilangkan ketergantungan koneksi internet serta menjaga kerahasiaan visual lingkungan privasi pengguna (kamar pribadi/toilet).
* **Non-Obstructive Hearing Safety:** Pemanfaatan *bone-conduction earphone* mempertahankan sensitivitas liang telinga pengguna terhadap suara ambien lingkungan sekitar.
* **Context-Aware Indoor-Outdoor Transition:** Pengguna tidak tersesat di dalam gedung berkat transisi mulus antara panduan rintangan (*Mode Navigasi*) dan identifikasi fungsi ruang (*Mode Ruangan*).
* **Anti-Cognitive Overload:** Navigasi arah menggunakan kode spasial natural, sementara informasi verbal hanya dimunculkan saat dibutuhkan (identifikasi nama ruang atau peringatan kritis).
* **Resource-Aware Dynamic Execution:** Pembagian beban kerja ke dalam tiga mode mandiri menjaga ponsel tetap dingin, bebas *thermal throttling*, dan tahan digunakan seharian.

```