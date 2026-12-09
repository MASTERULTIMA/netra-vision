import 'dart:math' as math;
import 'dart:typed_data';

/// Units of the four box channels in a YOLO output tensor.
enum BoxUnits {
  /// Centre x, centre y, width, height in model-input pixels (PyTorch model).
  inputPixels,

  /// The same values divided by the input size (Ultralytics TFLite export).
  normalized,
}

/// Settings for decoding one YOLO detection output.
class YoloDecodeConfig {
  const YoloDecodeConfig({
    required this.numClasses,
    required this.inputSize,
    this.numAnchors = 8400,
    this.boxUnits = BoxUnits.normalized,
    this.confidenceThreshold = 0.40,
    this.iouThreshold = 0.45,
    this.maxDetections = 300,
  });

  final int numClasses;
  final int inputSize;
  final int numAnchors;
  final BoxUnits boxUnits;

  /// A candidate is kept only if its best class score is strictly greater.
  final double confidenceThreshold;

  /// Boxes of the same class overlapping more than this are suppressed.
  final double iouThreshold;
  final int maxDetections;

  int get expectedLength => (4 + numClasses) * numAnchors;
}

/// A detection in model-input pixels, before mapping back to the image.
class RawDetection {
  const RawDetection(
    this.classIndex,
    this.score,
    this.x1,
    this.y1,
    this.x2,
    this.y2,
  );

  final int classIndex;
  final double score;
  final double x1;
  final double y1;
  final double x2;
  final double y2;
}

/// Decodes a YOLOv8/YOLO11 detection output of shape
/// `1 x (4 + numClasses) x numAnchors`, stored channel-major, and applies
/// class-aware non-maximum suppression. Mirrors Ultralytics
/// `non_max_suppression` with `multi_label=False, agnostic=False`.
/// Results are sorted by score, highest first.
List<RawDetection> decodeYoloOutput(Float32List output, YoloDecodeConfig cfg) {
  if (output.length != cfg.expectedLength) {
    throw ArgumentError(
      'Output has ${output.length} values, expected ${cfg.expectedLength} '
      '(4 + ${cfg.numClasses} channels x ${cfg.numAnchors} anchors)',
    );
  }
  final n = cfg.numAnchors;
  final scale = cfg.boxUnits == BoxUnits.normalized
      ? cfg.inputSize.toDouble()
      : 1.0;
  // Ultralytics compares float32 scores with the threshold cast to float32;
  // comparing in double precision would accept a score equal to 0.40.
  final threshold = (Float32List(1)..[0] = cfg.confidenceThreshold)[0];
  final candidates = <RawDetection>[];
  for (var a = 0; a < n; a++) {
    var best = -1.0;
    var bestClass = -1;
    for (var c = 0; c < cfg.numClasses; c++) {
      final s = output[(4 + c) * n + a];
      if (s > best) {
        best = s;
        bestClass = c;
      }
    }
    if (!(best > threshold)) {
      continue;
    }
    final cx = output[a] * scale;
    final cy = output[n + a] * scale;
    final w = output[2 * n + a] * scale;
    final h = output[3 * n + a] * scale;
    candidates.add(
      RawDetection(
        bestClass,
        best,
        cx - w / 2,
        cy - h / 2,
        cx + w / 2,
        cy + h / 2,
      ),
    );
  }
  return nonMaxSuppression(
    candidates,
    iouThreshold: cfg.iouThreshold,
    maxDetections: cfg.maxDetections,
  );
}

/// Intersection over union of two boxes given as corners.
double iou(RawDetection a, RawDetection b) {
  final ix = math.max(0.0, math.min(a.x2, b.x2) - math.max(a.x1, b.x1));
  final iy = math.max(0.0, math.min(a.y2, b.y2) - math.max(a.y1, b.y1));
  final inter = ix * iy;
  final union =
      (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return union <= 0 ? 0 : inter / union;
}

/// Greedy non-maximum suppression within each class. A box is removed when
/// it overlaps a higher-scoring box of the same class by more than
/// [iouThreshold]. Boxes of different classes never suppress each other.
List<RawDetection> nonMaxSuppression(
  List<RawDetection> boxes, {
  required double iouThreshold,
  required int maxDetections,
}) {
  final sorted = [...boxes]..sort((a, b) => b.score.compareTo(a.score));
  final kept = <RawDetection>[];
  final removed = List<bool>.filled(sorted.length, false);
  for (var i = 0; i < sorted.length; i++) {
    if (removed[i]) {
      continue;
    }
    final box = sorted[i];
    kept.add(box);
    if (kept.length >= maxDetections) {
      break;
    }
    for (var j = i + 1; j < sorted.length; j++) {
      if (!removed[j] &&
          sorted[j].classIndex == box.classIndex &&
          iou(box, sorted[j]) > iouThreshold) {
        removed[j] = true;
      }
    }
  }
  return kept;
}
