/// User-facing Indonesian text for the prototype, kept in one place so that
/// wording can be reviewed and tested without touching widgets.
class AppStrings {
  const AppStrings._();

  static const String appTitle = 'NETRA-VISION';

  /// Label shown by Android for this app (android:label in AndroidManifest.xml).
  /// Used when telling the user where to find the app in Android settings.
  static const String androidAppLabel = 'netra_vision';

  // Simulation disclosure.
  static const String demoBanner =
      'MODE DEMO: HASIL SIMULASI, BUKAN DETEKSI AI';
  static const String demoBannerDetail =
      'Tombol di bawah hanya memutar contoh keluaran. '
      'Kamera belum dipakai untuk mengenali objek.';
  static const String simulatedResultHeading = 'HASIL SIMULASI';
  static const String simulatedResultSubheading =
      'Bukan deteksi objek sungguhan';
  static const String simulatedSpeechPrefix =
      'Ini hasil simulasi, bukan deteksi objek sungguhan.';
  static const String exampleOutputLabel = 'Contoh keluaran';

  // Assistive-safety notice.
  static const String safetyNotice =
      'NETRA-VISION adalah alat bantu tambahan. '
      'Aplikasi ini tidak menggantikan tongkat putih '
      'maupun latihan orientasi dan mobilitas.';

  // Controls.
  static const String simulateButton = 'JALANKAN SIMULASI';
  static const String simulateButtonBusy = 'MENJALANKAN SIMULASI...';
  static const String simulateButtonSemantics =
      'Jalankan simulasi. Hasilnya hanya contoh, '
      'bukan deteksi objek sungguhan.';
  static const String detectButton = 'DETEKSI';
  static const String detectButtonBusy = 'MENDETEKSI...';
  static const String retryButton = 'COBA LAGI';
  static const String retryButtonSemantics = 'Coba lagi menyiapkan kamera';

  // Camera status.
  static const String previewSemantics = 'Pratinjau kamera';
  static const String cameraPreparingTitle = 'Menyiapkan kamera';
  static const String cameraPreparingMessage = 'Mohon tunggu sebentar.';
  static const String cameraReadyTitle = 'Kamera siap';
  static const String cameraReadyMessage = 'Pratinjau kamera aktif.';
  static const String permissionDeniedTitle = 'Izin kamera ditolak';
  static const String permissionDeniedMessage =
      'Aplikasi memerlukan izin kamera untuk menampilkan pratinjau. '
      'Tekan Coba lagi untuk meminta izin kembali.';
  static const String permissionBlockedTitle = 'Izin kamera belum diberikan';
  static const String permissionBlockedMessage =
      'Android mungkin tidak menampilkan dialog izin lagi. '
      'Berikan izin kamera melalui Pengaturan, lalu kembali ke aplikasi ini '
      'atau tekan Coba lagi.';
  static const String permissionSettingsHelp =
      'Cara memberi izin: buka Pengaturan Android, pilih Aplikasi, '
      'pilih $androidAppLabel, pilih Izin, pilih Kamera, lalu pilih Izinkan.';
  static const String restrictedTitle = 'Akses kamera dibatasi';
  static const String restrictedMessage =
      'Akses kamera dibatasi oleh pengaturan perangkat. '
      'Periksa pengaturan perangkat, lalu tekan Coba lagi.';
  static const String noCameraTitle = 'Kamera tidak ditemukan';
  static const String noCameraMessage =
      'Perangkat tidak melaporkan kamera yang dapat digunakan. '
      'Periksa perangkat, lalu tekan Coba lagi.';
  static const String cameraErrorTitle = 'Kamera bermasalah';
  static const String cameraErrorMessage =
      'Kamera tidak dapat dimulai atau berhenti bekerja. Tekan Coba lagi.';
  static const String technicalDetailLabel = 'Detail teknis';

  // Speech and results.
  static const String speechUnavailable =
      'Suara tidak tersedia. Hasil hanya ditampilkan di layar.';
  static const String speechNoIndonesian =
      'Suara Bahasa Indonesia belum terpasang di perangkat ini, jadi aplikasi '
      'tidak berbicara. Hasil hanya ditampilkan di layar. Pasang data suara '
      'Bahasa Indonesia di pengaturan Text-to-speech Android.';
  static const String noResult = 'Tidak ada hasil untuk ditampilkan.';
  static const String unknownObject = 'Objek tidak dikenal';
  static const String confidenceLabel = 'Tingkat keyakinan';
  static const String scoreLabel = 'skor model';
  static const String analysisTimeLabel = 'Waktu analisis';

  // Modes.
  static const String modeNavigation = 'NAVIGASI';
  static const String modeFindItem = 'CARI BARANG';
  static const String modeHazards = 'BAHAYA KHUSUS';
  static const String modeNavigationSemantics =
      'Mode navigasi: sebutkan objek yang dikenali di depan kamera';
  static const String modeFindItemSemantics =
      'Mode cari barang: cari satu barang pilihan pada gambar kamera';
  static const String modeHazardsSemantics =
      'Bahaya khusus: daftar bahaya yang belum dapat dideteksi';
  static const String modeChangedPrefix = 'Mode';

  // What produced a result.
  static const String kindSimulation =
      'SIMULASI: bukan deteksi objek sungguhan';
  static const String kindBaseline = 'BASELINE COCO YOLO11n, BELUM DIVALIDASI';
  static const String kindGated = 'MODEL KHUSUS DITAHAN';
  static const String baselineBannerDetail =
      'Model umum COCO yang belum diuji dengan kamera dada. '
      'Hasil bisa salah atau terlewat.';

  // Detector availability.
  static const String detectorLoadingTitle = 'Menyiapkan detektor';
  static const String detectorUnavailableTitle = 'Detektor tidak tersedia';
  static const String detectorNotPackaged =
      'File model atau mesin inferensi belum disertakan dalam versi aplikasi '
      'ini. Tidak ada hasil pengganti yang ditampilkan.';
  static const String detectorCorrupt =
      'File model rusak atau tidak cocok dengan catatan model, '
      'sehingga tidak dipakai.';
  static const String detectorGated =
      'Model ini ditahan sampai diuji dengan kamera dada yang menghadap '
      'ke depan.';
  static const String detectorLoadFailed =
      'Detektor gagal dimuat. Tidak ada hasil pengganti yang ditampilkan.';

  // Navigation awareness.
  static const String scanButton = 'PINDAI SEKITAR';
  static const String scanButtonBusy = 'MEMINDAI...';
  static const String scanButtonSemantics =
      'Pindai sekitar. Ambil satu gambar lalu sebutkan objek yang dikenali.';
  static const String autoScanLabel = 'Pindai otomatis setiap 3 detik';
  static const String navigationLimits =
      'Kiri, tengah, dan kanan dihitung dari letak objek pada gambar kamera. '
      'Aplikasi tidak mengukur jarak dan tidak menilai apakah jalur aman.';
  static const String navigationPossiblySeen = 'Kemungkinan terlihat:';
  static const String scanTextWithheld =
      'Hasil pindai tidak dibacakan karena pemeriksaan teks gagal. '
      'Lihat layar atau pindai lagi.';
  static const String andOtherObjects = 'dan objek lain';
  static const String navigationNothingRecognised =
      'Tidak ada objek dari daftar yang dikenali pada gambar ini. '
      'Ini bukan tanda jalur aman.';
  static const String navigationResultHeading = 'HASIL PINDAI';

  // Find My Item.
  static const String findSelectTitle = 'Pilih barang yang dicari';
  static const String findButton = 'AMBIL GAMBAR DAN CARI';
  static const String findButtonBusy = 'MENCARI...';
  static const String findButtonSemantics =
      'Ambil satu gambar lalu cari barang yang dipilih';
  static const String findNoTarget = 'Pilih barang terlebih dahulu.';
  static const String findNeedsRealDetector =
      'Cari Barang hanya berjalan dengan detektor sungguhan. '
      'Mode simulasi tidak dipakai untuk mencari barang.';
  static const String findUnsupportedNote =
      'Kunci dan dompet belum dapat dikenali oleh model.';
  static const String findNotVisible =
      'tidak terlihat pada gambar ini. Barang mungkin tertutup, terlalu kecil, '
      'atau di luar pandangan kamera. Arahkan kamera ke arah lain lalu coba lagi.';
  static const String findPossiblyVisible = 'kemungkinan terlihat';
  static const String findOfImage = 'gambar';
  static const String findSeveralPrefix = 'Ada';
  static const String findSeveralMiddle = 'kemungkinan';
  static const String findHighestScore = 'Yang skornya paling tinggi';
  static const String findResultHeading = 'HASIL PENCARIAN';
  static const String selectedSuffix = 'dipilih';

  // Specialist hazards.
  static const String hazardsTitle = 'Bahaya khusus';
  static const String hazardsIntro =
      'Bahaya berikut belum dapat dideteksi oleh aplikasi ini. Tetap gunakan '
      'tongkat putih serta teknik orientasi dan mobilitas.';
  static const String potholeStatus =
      'Lubang jalan: ada model eksperimen yang dilatih pada video jalan yang '
      'direkam dari atas. Model itu belum diuji dengan kamera dada yang '
      'menghadap ke depan, jadi tidak diaktifkan.';
  static const String unsupportedHeading = 'Belum didukung:';

  // Scan failures.
  static const String cameraNotReadyForScan =
      'Kamera belum siap, jadi gambar tidak dapat diambil.';
  static const String captureFailed =
      'Gagal mengambil gambar dari kamera. Coba lagi.';
  static const String detectionFailed =
      'Analisis gambar gagal, jadi tidak ada hasil.';

  // ENGINEERING PROTOTYPE: visual navigation demo for the team (debug and
  // profile builds only). Nothing here is spoken or given as guidance.
  static const String navigationDemoEntry = 'DEMO NAVIGASI (DEBUG, TIM)';
  static const String navDemoTitle = 'Demo navigasi: prototipe engineering';
  static const String navDemoWarning =
      'HANYA TAMPILAN TIM. Prediksi model, belum divalidasi. Bukan arahan '
      'berjalan dan bukan tanda jalur aman. Tidak ada yang diucapkan.';
  static const String navDemoSourceReplay =
      'SUMBER: REPLAY (hasil dihitung offline di laptop)';
  static const String navDemoSourceLive =
      'SUMBER: LiteRT LANGSUNG (model berjalan di perangkat ini)';
  static const String navDemoLiveUnavailable =
      'LiteRT langsung tidak tersedia; layar menampilkan replay.';
  static const String navDemoWalkable = 'Permukaan jalan (prediksi)';
  static const String navDemoBlocked = 'Terhalang (prediksi)';
  static const String navDemoEdge = 'Tepi/undakan (prediksi)';
  static const String navDemoNotJudged = 'Belum bisa dinilai / di luar cakupan';
  static const String navDemoNearZones = 'Zona dekat (sepertiga bawah gambar)';
  static const String navDemoLeft = 'KIRI';
  static const String navDemoCentre = 'TENGAH';
  static const String navDemoRight = 'KANAN';
}
