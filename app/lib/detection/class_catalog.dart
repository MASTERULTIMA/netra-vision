/// Class names, mode filters and Indonesian wording for the detectors.
///
/// Class keys are the exact class names stored in the model. For the COCO
/// baseline they were read from `yolo11n.pt` (Ultralytics 8.4.182) by
/// `tool/model_parity/generate_parity_fixtures.py` and written to
/// `assets/models/coco_yolo11n_baseline.json`; a test checks that the list
/// below matches that file.
library;

/// The 80 COCO class names of `yolo11n.pt`, in model index order.
const List<String> coco80ClassNames = <String>[
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', //
  'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
  'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
  'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag',
  'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
  'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
  'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon',
  'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
  'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant',
  'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
  'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
  'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
  'hair drier', 'toothbrush',
];

/// COCO classes announced in navigation-awareness mode: things that are
/// useful context or may stand in the way. A box only says the object may be
/// in the image; it does not say that it blocks the path or how far it is.
const List<String> navigationClassKeys = <String>[
  'person',
  'bicycle',
  'car',
  'motorcycle',
  'bus',
  'truck',
  'traffic light',
  'fire hydrant',
  'stop sign',
  'bench',
  'dog',
  'cat',
  // Animals that can stand in a street or lane (common on Indonesian roads).
  'cow',
  'horse',
  'chair',
  'couch',
  'bed',
  'dining table',
  'potted plant',
  'toilet',
  'sink',
  'refrigerator',
  'suitcase',
];

/// A personal item the user can ask the app to look for.
class FindItemTarget {
  const FindItemTarget(
    this.classKey,
    this.nameId, {
    this.alsoMatches = const <String>[],
  });

  /// Main model class key.
  final String classKey;

  /// Indonesian name used on screen and in speech.
  final String nameId;

  /// Further model class keys that answer the same request, e.g. COCO has
  /// both `cup` and `wine glass` for "cangkir atau gelas".
  final List<String> alsoMatches;

  /// Every class key that counts as this target.
  List<String> get classKeys => <String>[classKey, ...alsoMatches];
}

/// Short Find My Item list: small personal items that the COCO baseline was
/// trained on. Kept separate from [navigationClassKeys].
const List<FindItemTarget> findItemTargets = <FindItemTarget>[
  FindItemTarget('bottle', 'Botol'),
  FindItemTarget(
    'cup',
    'Cangkir atau gelas',
    alsoMatches: <String>['wine glass'],
  ),
  FindItemTarget('cell phone', 'Ponsel'),
  FindItemTarget('remote', 'Remote'),
  FindItemTarget('book', 'Buku'),
  FindItemTarget('laptop', 'Laptop'),
  FindItemTarget('backpack', 'Tas punggung'),
  FindItemTarget('handbag', 'Tas tangan'),
  FindItemTarget('umbrella', 'Payung'),
  FindItemTarget('scissors', 'Gunting'),
];

/// Things users may expect that the current models cannot detect. Listed in
/// the app so that missing announcements are not mistaken for absence.
const List<String> unsupportedObjectsId = <String>[
  'pintu',
  'tangga dan tepi turunan',
  'lubang jalan (model khusus belum divalidasi untuk kamera dada)',
  'tiang pembatas (bollard)',
  'jalur pemandu taktil',
  'rintangan setinggi kepala, misalnya dahan',
  'kondisi permukaan jalan',
  'kunci dan dompet',
];

const Map<String, String> _indonesianNames = <String, String>{
  'person': 'Orang',
  'bicycle': 'Sepeda',
  'car': 'Mobil',
  'motorcycle': 'Sepeda motor',
  'bus': 'Bus',
  'truck': 'Truk',
  'traffic light': 'Lampu lalu lintas',
  'fire hydrant': 'Hidran',
  'stop sign': 'Rambu berhenti',
  'bench': 'Bangku',
  'dog': 'Anjing',
  'cat': 'Kucing',
  'chair': 'Kursi',
  'couch': 'Sofa',
  'bed': 'Tempat tidur',
  'dining table': 'Meja',
  'potted plant': 'Tanaman pot',
  'toilet': 'Kloset',
  'sink': 'Wastafel',
  'refrigerator': 'Kulkas',
  'suitcase': 'Koper',
  'bottle': 'Botol',
  'cup': 'Cangkir atau gelas',
  'cell phone': 'Ponsel',
  'remote': 'Remote',
  'book': 'Buku',
  'laptop': 'Laptop',
  'backpack': 'Tas punggung',
  'handbag': 'Tas tangan',
  'tv': 'Televisi',
  'wine glass': 'Gelas',
  'umbrella': 'Payung',
  'scissors': 'Gunting',
  'cow': 'Sapi',
  'horse': 'Kuda',
  'pothole': 'Lubang jalan',
};

/// Indonesian name for a class key; unknown keys are returned unchanged.
String indonesianClassName(String classKey) {
  final name = _indonesianNames[classKey];
  if (name != null) {
    return name;
  }
  return classKey.trim().isEmpty ? 'Objek tidak dikenal' : classKey;
}

/// Mode filter keys that the model's [classNames] does not contain. A
/// non-empty result means the filter and the model disagree and the
/// detector must not be used for that mode.
List<String> missingClassKeys(
  Iterable<String> requiredKeys,
  List<String> classNames,
) {
  final available = classNames.toSet();
  return [
    for (final key in requiredKeys)
      if (!available.contains(key)) key,
  ];
}
