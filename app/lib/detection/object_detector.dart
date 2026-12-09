import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:flutter/services.dart';

import 'class_catalog.dart';
import 'detection_types.dart';
import 'image_decoding.dart';
import 'inference_backend.dart';
import 'model_descriptor.dart';
import 'preprocess.dart';
import 'yolo_decoder.dart';

/// Model-neutral detector used by every mode.
abstract class ObjectDetector {
  /// Stable identifier, e.g. `coco-yolo11n-baseline` or `simulation-v1`.
  String get id;

  DetectorKind get kind;

  DetectorState get state;

  /// Why the detector is [DetectorState.unavailable] or
  /// [DetectorState.error]; null otherwise.
  DetectorFailure? get failure;

  /// Class names in model index order; empty until the detector knows them.
  List<String> get classNames;

  /// Prepares the detector. Never throws; the outcome is in [state] and
  /// [failure]. A failed load never switches to another detector.
  Future<void> load();

  /// Detects objects in one image. Throws [DetectorFailure].
  Future<DetectionResult> detect(DetectorInput input);

  Future<void> dispose();
}

/// Source of the model descriptor and model file.
abstract class ModelAssets {
  /// Text of an asset, or null when it is not packaged.
  Future<String?> loadText(String path);

  /// Bytes of an asset, or null when it is not packaged.
  Future<Uint8List?> loadBytes(String path);
}

/// [ModelAssets] reading from the app bundle.
class BundleModelAssets implements ModelAssets {
  BundleModelAssets([AssetBundle? bundle]) : _bundle = bundle ?? rootBundle;

  final AssetBundle _bundle;

  @override
  Future<String?> loadText(String path) async {
    try {
      return await _bundle.loadString(path, cache: false);
    } catch (_) {
      return null;
    }
  }

  @override
  Future<Uint8List?> loadBytes(String path) async {
    try {
      final data = await _bundle.load(path);
      return data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
    } catch (_) {
      return null;
    }
  }
}

/// Converts a raw YOLO output into objects with boxes normalised to the
/// upright source image described by [letterbox].
List<DetectedObject> postprocessYolo(
  Float32List output,
  YoloDecodeConfig config,
  LetterboxTransform letterbox,
  List<String> classNames,
) {
  final raw = decodeYoloOutput(output, config);
  return [
    for (final d in raw)
      DetectedObject(
        classKey: d.classIndex < classNames.length
            ? classNames[d.classIndex]
            : 'class_${d.classIndex}',
        classIndex: d.classIndex,
        confidence: d.score,
        box: () {
          final b = letterbox.restoreBox(d.x1, d.y1, d.x2, d.y2);
          return NormalizedBox.fromPixels(
            b[0],
            b[1],
            b[2],
            b[3],
            width: letterbox.sourceWidth,
            height: letterbox.sourceHeight,
          );
        }(),
      ),
  ];
}

/// YOLO detector: Dart pre- and post-processing around an [InferenceBackend].
class YoloDetector implements ObjectDetector {
  YoloDetector({
    required this.descriptorPath,
    required ModelAssets assets,
    required InferenceBackend backend,
    ImageDecoder decoder = const FlutterImageDecoder(),
    this.modelDirectory = 'assets/models',
    String fallbackId = 'coco-yolo11n-baseline',
  }) : _assets = assets,
       _backend = backend,
       _decoder = decoder,
       _id = fallbackId;

  final String descriptorPath;
  final String modelDirectory;
  final ModelAssets _assets;
  final InferenceBackend _backend;
  final ImageDecoder _decoder;

  String _id;
  DetectorKind _kind = DetectorKind.baselineUnvalidated;
  DetectorState _state = DetectorState.uninitialized;
  DetectorFailure? _failure;
  ModelDescriptor? _descriptor;

  /// Descriptor read by [load], for diagnostics.
  ModelDescriptor? get descriptor => _descriptor;

  @override
  String get id => _id;

  @override
  DetectorKind get kind => _kind;

  @override
  DetectorState get state => _state;

  @override
  DetectorFailure? get failure => _failure;

  @override
  List<String> get classNames => _descriptor?.classNames ?? const <String>[];

  @override
  Future<void> load() async {
    if (_state == DetectorState.loading || _state == DetectorState.ready) {
      return;
    }
    _state = DetectorState.loading;
    _failure = null;
    try {
      final text = await _assets.loadText(descriptorPath);
      if (text == null) {
        _fail(
          DetectorState.unavailable,
          DetectorFailure(
            DetectorFailure.modelMissing,
            'descriptor not packaged: $descriptorPath',
          ),
        );
        return;
      }
      final d = ModelDescriptor.parse(text);
      _descriptor = d;
      _id = d.detectorId;
      _kind = d.kind;
      if (d.kind == DetectorKind.specialistGated) {
        _fail(
          DetectorState.unavailable,
          const DetectorFailure(
            DetectorFailure.gated,
            'model withheld until validated on app footage',
          ),
        );
        return;
      }
      final file = d.modelFile;
      if (file == null) {
        _fail(
          DetectorState.unavailable,
          DetectorFailure(
            DetectorFailure.modelMissing,
            'no exported model packaged (export: ${d.exportStatus ?? 'unknown'}; runtime: ${_backend.name})',
          ),
        );
        return;
      }
      final bytes = await _assets.loadBytes('$modelDirectory/$file');
      if (bytes == null) {
        _fail(
          DetectorState.unavailable,
          DetectorFailure(
            DetectorFailure.modelMissing,
            'model file not packaged: $file',
          ),
        );
        return;
      }
      final expected = d.modelSha256;
      final actual = sha256.convert(bytes).toString();
      if (expected == null || expected.toLowerCase() != actual) {
        _fail(
          DetectorState.error,
          DetectorFailure(
            DetectorFailure.modelCorrupt,
            'sha256 $actual, expected $expected',
          ),
        );
        return;
      }
      if (!_backend.isAvailable) {
        _fail(
          DetectorState.unavailable,
          DetectorFailure(
            DetectorFailure.runtimeUnavailable,
            'runtime: ${_backend.name}',
          ),
        );
        return;
      }
      await _backend.load(bytes, d);
      _state = DetectorState.ready;
    } on DetectorFailure catch (f) {
      _fail(
        f.code == DetectorFailure.runtimeUnavailable
            ? DetectorState.unavailable
            : DetectorState.error,
        f,
      );
    } catch (e) {
      _fail(
        DetectorState.error,
        DetectorFailure(DetectorFailure.loadFailed, '$e'),
      );
    }
  }

  void _fail(DetectorState state, DetectorFailure failure) {
    _state = state;
    _failure = failure;
  }

  @override
  Future<DetectionResult> detect(DetectorInput input) async {
    final d = _descriptor;
    if (_state != DetectorState.ready || d == null) {
      throw DetectorFailure(DetectorFailure.notReady, _state.name);
    }
    final total = Stopwatch()..start();
    RgbImage image;
    int? exif;
    var rotation = 0;
    final encoded = input.encodedImage;
    if (encoded != null) {
      final decoded = await _decoder.decode(encoded);
      image = decoded.image;
      exif = decoded.exifOrientation;
    } else {
      final pixels = input.image;
      if (pixels == null) {
        throw const DetectorFailure(DetectorFailure.badInput, 'no image');
      }
      rotation = input.rotationDegrees;
      try {
        image = rotateClockwise(pixels, rotation);
      } on ArgumentError catch (e) {
        throw DetectorFailure(DetectorFailure.badInput, '${e.message}');
      }
    }
    final prepared = prepareInput(image, d.inputSize);
    final inference = Stopwatch()..start();
    Float32List output;
    try {
      final tensor = d.inputLayout == TensorLayout.nchw
          ? hwcToChw(prepared.tensor, d.inputSize)
          : prepared.tensor;
      output = await _backend.run(tensor);
    } on DetectorFailure {
      rethrow;
    } catch (e) {
      throw DetectorFailure(DetectorFailure.inferenceFailed, '$e');
    }
    inference.stop();
    List<DetectedObject> objects;
    try {
      objects = postprocessYolo(
        output,
        d.decodeConfig,
        prepared.letterbox,
        d.classNames,
      );
    } on ArgumentError catch (e) {
      throw DetectorFailure(DetectorFailure.inferenceFailed, '${e.message}');
    }
    total.stop();
    return DetectionResult(
      objects: objects,
      detectorId: d.detectorId,
      kind: d.kind,
      imageWidth: image.width,
      imageHeight: image.height,
      rotationAppliedDegrees: rotation,
      exifOrientation: exif,
      inferenceTime: inference.elapsed,
      totalTime: total.elapsed,
    );
  }

  @override
  Future<void> dispose() async {
    try {
      await _backend.close();
    } catch (_) {
      // Closing is best effort.
    }
    if (_state == DetectorState.ready) {
      _state = DetectorState.uninitialized;
    }
  }
}

/// Demo stand-in that returns one fixed example and ignores the image.
///
/// Only used when explicitly selected (`--dart-define=NETRA_DETECTOR=simulation`).
/// Its results are of kind [DetectorKind.simulation], which the app shows
/// and speaks as "SIMULASI". It is never used as a fallback.
class SimulatedDetector implements ObjectDetector {
  SimulatedDetector({this.delay = const Duration(milliseconds: 300)});

  final Duration delay;
  DetectorState _state = DetectorState.uninitialized;

  @override
  String get id => 'simulation-v1';

  @override
  DetectorKind get kind => DetectorKind.simulation;

  @override
  DetectorState get state => _state;

  @override
  DetectorFailure? get failure => null;

  @override
  List<String> get classNames => coco80ClassNames;

  @override
  Future<void> load() async {
    _state = DetectorState.ready;
  }

  @override
  Future<DetectionResult> detect(DetectorInput input) async {
    await Future<void>.delayed(delay);
    return const DetectionResult(
      objects: <DetectedObject>[
        DetectedObject(
          classKey: 'chair',
          classIndex: 56,
          confidence: 0.91,
          box: NormalizedBox(0.05, 0.40, 0.30, 0.90),
        ),
      ],
      detectorId: 'simulation-v1',
      kind: DetectorKind.simulation,
      imageWidth: 640,
      imageHeight: 480,
      rotationAppliedDegrees: 0,
      inferenceTime: Duration.zero,
      totalTime: Duration.zero,
    );
  }

  @override
  Future<void> dispose() async {}
}
