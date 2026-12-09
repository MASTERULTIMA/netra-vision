import 'dart:typed_data';

/// Lifecycle of an [ObjectDetector].
enum DetectorState {
  /// [ObjectDetector.load] has not been called yet.
  uninitialized,

  /// The model and runtime are being prepared.
  loading,

  /// The detector can analyse images.
  ready,

  /// The detector cannot run in this build, for example because the model
  /// file or the inference runtime is not packaged. This is not a crash and
  /// the app must say so instead of using a stand-in.
  unavailable,

  /// Loading failed unexpectedly, for example a corrupt model file.
  error,
}

/// What produced a result. Always shown on screen and spoken, so that a
/// simulated or unvalidated result is never presented as validated detection.
enum DetectorKind {
  /// Fixed example output that does not analyse the image.
  simulation,

  /// A real model used unchanged as an internal baseline. It analyses the
  /// image but has not been validated on NETRA-VISION camera data.
  baselineUnvalidated,

  /// A specialist model that is withheld until it passes an evaluation on
  /// footage representative of the app.
  specialistGated,
}

/// Machine-readable reason why a detector cannot run or a call failed.
class DetectorFailure implements Exception {
  const DetectorFailure(this.code, [this.detail]);

  /// The inference runtime is not part of this build.
  static const String runtimeUnavailable = 'runtime_unavailable';

  /// The model descriptor names no model file, or the file is not packaged.
  static const String modelMissing = 'model_missing';

  /// The model file does not match the SHA-256 in its descriptor.
  static const String modelCorrupt = 'model_corrupt';

  /// The model descriptor could not be read or is inconsistent.
  static const String descriptorInvalid = 'descriptor_invalid';

  /// The runtime refused to load the model.
  static const String loadFailed = 'load_failed';

  /// The model is withheld until it passes an evaluation on footage
  /// representative of the app.
  static const String gated = 'gated';

  /// [ObjectDetector.detect] was called before the detector was ready.
  static const String notReady = 'not_ready';

  /// The image could not be decoded or is empty.
  static const String badInput = 'bad_input';

  /// The runtime failed or returned an output of the wrong size.
  static const String inferenceFailed = 'inference_failed';

  final String code;
  final String? detail;

  @override
  String toString() => detail == null
      ? 'DetectorFailure($code)'
      : 'DetectorFailure($code: $detail)';
}

/// Axis-aligned box in coordinates normalised to the upright image:
/// (0, 0) is the top-left corner and (1, 1) the bottom-right corner.
class NormalizedBox {
  const NormalizedBox(this.left, this.top, this.right, this.bottom)
    : assert(left <= right),
      assert(top <= bottom);

  /// Converts a box in pixels of an image of [width] x [height], clamping it
  /// to the image.
  factory NormalizedBox.fromPixels(
    double x1,
    double y1,
    double x2,
    double y2, {
    required int width,
    required int height,
  }) {
    if (width <= 0 || height <= 0) {
      throw ArgumentError('Image size must be positive: ${width}x$height');
    }
    double clamp01(double v) => v < 0 ? 0 : (v > 1 ? 1 : v);
    final l = clamp01(x1 / width);
    final r = clamp01(x2 / width);
    final t = clamp01(y1 / height);
    final b = clamp01(y2 / height);
    return NormalizedBox(
      l < r ? l : r,
      t < b ? t : b,
      l < r ? r : l,
      t < b ? b : t,
    );
  }

  final double left;
  final double top;
  final double right;
  final double bottom;

  double get width => right - left;
  double get height => bottom - top;
  double get centerX => (left + right) / 2;
  double get centerY => (top + bottom) / 2;
  double get area => width * height;

  @override
  String toString() =>
      'NormalizedBox(${left.toStringAsFixed(3)}, ${top.toStringAsFixed(3)}, '
      '${right.toStringAsFixed(3)}, ${bottom.toStringAsFixed(3)})';
}

/// One object reported by a detector, after non-maximum suppression.
class DetectedObject {
  const DetectedObject({
    required this.classKey,
    required this.classIndex,
    required this.confidence,
    required this.box,
  });

  /// Stable internal key, equal to the model's class name, e.g. `cell phone`.
  final String classKey;

  /// Index of the class in the model output.
  final int classIndex;

  /// Model score between 0 and 1. It is not a calibrated probability.
  final double confidence;

  final NormalizedBox box;
}

/// An 8-bit RGB image, row-major, three bytes per pixel.
class RgbImage {
  RgbImage(this.width, this.height, this.pixels) {
    if (width <= 0 || height <= 0) {
      throw ArgumentError('Image size must be positive: ${width}x$height');
    }
    if (pixels.length != width * height * 3) {
      throw ArgumentError(
        'Expected ${width * height * 3} bytes for ${width}x$height RGB, '
        'got ${pixels.length}',
      );
    }
  }

  final int width;
  final int height;
  final Uint8List pixels;
}

/// Image handed to a detector.
class DetectorInput {
  /// An encoded still image (JPEG or PNG) such as a captured photo. EXIF
  /// orientation is honoured by the decoder.
  const DetectorInput.encoded(Uint8List this.encodedImage)
    : image = null,
      rotationDegrees = 0;

  /// Raw pixels, for example from a frame stream, plus the clockwise rotation
  /// (0, 90, 180 or 270) needed to make them upright.
  const DetectorInput.pixels(RgbImage this.image, {this.rotationDegrees = 0})
    : encodedImage = null;

  final Uint8List? encodedImage;
  final RgbImage? image;
  final int rotationDegrees;
}

/// Everything a detector reports for one image.
class DetectionResult {
  const DetectionResult({
    required this.objects,
    required this.detectorId,
    required this.kind,
    required this.imageWidth,
    required this.imageHeight,
    required this.rotationAppliedDegrees,
    required this.inferenceTime,
    required this.totalTime,
    this.exifOrientation,
  });

  /// Objects above the detector's confidence threshold, highest score first.
  /// Boxes are normalised to the upright image.
  final List<DetectedObject> objects;

  final String detectorId;
  final DetectorKind kind;

  /// Size of the upright image the boxes refer to.
  final int imageWidth;
  final int imageHeight;

  /// Clockwise rotation applied by the pipeline to raw pixels.
  final int rotationAppliedDegrees;

  /// EXIF orientation tag of an encoded input (1..8), or null if absent.
  final int? exifOrientation;

  /// Time spent in the model runtime only.
  final Duration inferenceTime;

  /// Time from receiving the input to returning this result.
  final Duration totalTime;

  bool get isSimulated => kind == DetectorKind.simulation;
}
