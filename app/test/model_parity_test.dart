// Parity between this app's Dart detection pipeline and the source PyTorch
// checkpoints, using reference outputs written by
// tool/model_parity/generate_parity_fixtures.py (Ultralytics 8.4.182).
//
// What is compared:
//  1. decoding + NMS + box restoration: the raw model output recorded from the
//     checkpoint is decoded in Dart and must reproduce Ultralytics'
//     non_max_suppression + scale_boxes result;
//  2. preprocessing: the fixture JPEG is decoded and letterboxed in Dart and
//     compared with Ultralytics' letterboxed input tensor at seeded points;
//  3. the full YoloDetector path with a backend that replays the recorded
//     output, in the normalised box units of an Ultralytics TFLite export.
// The exported LiteRT model with the real interpreter is compared in
// litert_runtime_test.dart.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:netra_vision/detection/detection_types.dart';
import 'package:netra_vision/detection/image_decoding.dart';
import 'package:netra_vision/detection/inference_backend.dart';
import 'package:netra_vision/detection/model_descriptor.dart';
import 'package:netra_vision/detection/object_detector.dart';
import 'package:netra_vision/detection/preprocess.dart';
import 'package:netra_vision/detection/yolo_decoder.dart';

class Fixture {
  Fixture(this.file)
    : json = jsonDecode(file.readAsStringSync()) as Map<String, dynamic>;

  final File file;
  final Map<String, dynamic> json;

  String get name => file.uri.pathSegments.last;
  List<String> get classNames => (json['class_names'] as List).cast<String>();
  int get width => json['orig_width'] as int;
  int get height => json['orig_height'] as int;
  int get imgsz => json['imgsz'] as int;
  double get conf => (json['conf_threshold'] as num).toDouble();
  double get iouThreshold => (json['iou_threshold'] as num).toDouble();
  int get maxDet => json['max_det'] as int;
  String get imagePath => 'test/fixtures/${json['image']}';
  List<Map<String, dynamic>> get reference =>
      (json['reference_detections'] as List).cast<Map<String, dynamic>>();

  int get channels => (json['output_shape'] as List)[1] as int;
  int get anchors => (json['output_shape'] as List)[2] as int;

  /// Full channel-major output; anchors not stored in the fixture are zero
  /// (their best score is below 0.01, so they can never pass 0.40).
  Float32List output({bool normalized = false}) {
    final sparse = json['sparse_anchors'] as Map<String, dynamic>;
    final indices = (sparse['indices'] as List).cast<int>();
    final values = (sparse['values'] as List).cast<List>();
    final out = Float32List(channels * anchors);
    for (var k = 0; k < indices.length; k++) {
      for (var c = 0; c < channels; c++) {
        var v = (values[k][c] as num).toDouble();
        if (normalized && c < 4) {
          v /= imgsz;
        }
        out[c * anchors + indices[k]] = v;
      }
    }
    return out;
  }

  YoloDecodeConfig config(BoxUnits units) => YoloDecodeConfig(
    numClasses: channels - 4,
    inputSize: imgsz,
    numAnchors: anchors,
    boxUnits: units,
    confidenceThreshold: conf,
    iouThreshold: iouThreshold,
    maxDetections: maxDet,
  );
}

List<Fixture> fixtures() =>
    Directory('test/fixtures/model_parity')
        .listSync()
        .whereType<File>()
        .where((f) => f.path.endsWith('.json'))
        .map(Fixture.new)
        .toList()
      ..sort((a, b) => a.name.compareTo(b.name));

void expectMatchesReference(Fixture fx, List<DetectedObject> objects) {
  final ref = fx.reference;
  expect(objects, hasLength(ref.length), reason: fx.name);
  for (var i = 0; i < ref.length; i++) {
    final r = ref[i];
    final o = objects[i];
    final why = '${fx.name} #$i';
    expect(o.classIndex, r['class_index'], reason: why);
    expect(o.classKey, r['class_name'], reason: why);
    expect(
      o.confidence,
      closeTo((r['score'] as num).toDouble(), 2e-6),
      reason: why,
    );
    // Reference boxes are rounded to 1e-4 px, raw outputs to 1e-6.
    expect(
      o.box.left * fx.width,
      closeTo((r['x1'] as num).toDouble(), 2e-3),
      reason: why,
    );
    expect(
      o.box.top * fx.height,
      closeTo((r['y1'] as num).toDouble(), 2e-3),
      reason: why,
    );
    expect(
      o.box.right * fx.width,
      closeTo((r['x2'] as num).toDouble(), 2e-3),
      reason: why,
    );
    expect(
      o.box.bottom * fx.height,
      closeTo((r['y2'] as num).toDouble(), 2e-3),
      reason: why,
    );
  }
}

/// Replays a recorded output; checks the input tensor shape it receives.
class ReplayBackend implements InferenceBackend {
  ReplayBackend(this.output, this.inputSize);

  final Float32List output;
  final int inputSize;
  Float32List? lastInput;

  @override
  String get name => 'replay';

  @override
  bool get isAvailable => true;

  @override
  Future<void> load(Uint8List modelBytes, ModelDescriptor descriptor) async {}

  @override
  Future<Float32List> run(Float32List input) async {
    expect(input.length, inputSize * inputSize * 3);
    lastInput = input;
    return output;
  }

  @override
  Future<void> close() async {}
}

class MapAssets implements ModelAssets {
  MapAssets(this.text, this.bytes);

  final Map<String, String> text;
  final Map<String, Uint8List> bytes;

  @override
  Future<String?> loadText(String path) async => text[path];

  @override
  Future<Uint8List?> loadBytes(String path) async => bytes[path];
}

void main() {
  final all = fixtures();

  test('fixtures are present for both checkpoints', () {
    final ids = all.map((f) => f.json['model_id']).toSet();
    expect(
      ids,
      containsAll(<String>['coco-yolo11n-baseline', 'pothole-ugm-yolo11n-v1']),
    );
    expect(
      all.map((f) => f.reference.length).reduce((a, b) => a + b),
      greaterThan(5),
    );
  });

  group('decoding, NMS and box restoration reproduce Ultralytics', () {
    for (final fx in all) {
      test(fx.name, () {
        final lb = LetterboxTransform.compute(fx.width, fx.height, fx.imgsz);
        final pixels = postprocessYolo(
          fx.output(),
          fx.config(BoxUnits.inputPixels),
          lb,
          fx.classNames,
        );
        expectMatchesReference(fx, pixels);

        // The same output in TFLite units (xywh / imgsz) gives the same result.
        final normalised = postprocessYolo(
          fx.output(normalized: true),
          fx.config(BoxUnits.normalized),
          lb,
          fx.classNames,
        );
        expectMatchesReference(fx, normalised);
      });
    }

    test('the pothole checkpoint finds the pothole in its UGM frame', () {
      final fx = all.firstWhere(
        (f) => f.json['model_id'] == 'pothole-ugm-yolo11n-v1',
      );
      expect(fx.classNames, <String>['pothole']);
      expect(fx.reference.single['class_name'], 'pothole');
    });

    test('the COCO baseline finds nothing in the same road frame', () {
      final fx = all.firstWhere(
        (f) =>
            f.json['model_id'] == 'coco-yolo11n-baseline' &&
            f.name.contains('ugm_test'),
      );
      expect(fx.reference, isEmpty);
    });
  });

  group('preprocessing matches Ultralytics on the fixture images', () {
    for (final fx in all.where(
      (f) => f.json['model_id'] == 'coco-yolo11n-baseline',
    )) {
      testWidgets(fx.name, (tester) async {
        final bytes = File(fx.imagePath).readAsBytesSync();
        expect(sha256.convert(bytes).toString(), fx.json['image_sha256']);
        final decoded = (await tester.runAsync(
          () => const FlutterImageDecoder().decode(bytes),
        ))!;
        expect(decoded.image.width, fx.width);
        expect(decoded.image.height, fx.height);
        expect(decoded.exifOrientation, isNull);

        final prepared = prepareInput(decoded.image, fx.imgsz);
        final samples = fx.json['preprocess_samples'] as Map<String, dynamic>;
        final points = (samples['points_y_x_c_value'] as List).cast<List>();
        var sum = 0.0;
        var max = 0.0;
        var over4 = 0;
        for (final p in points) {
          final y = p[0] as int;
          final x = p[1] as int;
          final c = p[2] as int;
          final expected = (p[3] as num).toDouble();
          final actual = prepared.tensor[(y * fx.imgsz + x) * 3 + c];
          final d = (actual - expected).abs();
          sum += d;
          if (d > max) {
            max = d;
          }
          if (d > 4 / 255 + 1e-6) {
            over4 += 1;
          }
        }
        final mean = sum / points.length;
        // ignore: avoid_print
        print(
          'preprocess ${fx.name}: mean |diff| ${(mean * 255).toStringAsFixed(3)} levels, '
          'max ${(max * 255).toStringAsFixed(1)} levels, '
          '${(100 * over4 / points.length).toStringAsFixed(2)}% of samples > 4 levels',
        );
        // Measured 2026-10-26: decoding is identical; OpenCV's fixed-point
        // resize differs from the Dart resize by at most one grey level.
        expect(mean, lessThan(0.25 / 255));
        expect(max, lessThanOrEqualTo(1 / 255 + 1e-6));
        expect(over4, 0);

        final means = (samples['channel_mean'] as List).cast<num>();
        for (var c = 0; c < 3; c++) {
          var s = 0.0;
          for (var i = c; i < prepared.tensor.length; i += 3) {
            s += prepared.tensor[i];
          }
          expect(
            s / (fx.imgsz * fx.imgsz),
            closeTo(means[c].toDouble(), 0.5 / 255),
          );
        }
      });
    }
  });

  group('full YoloDetector path with a replayed TFLite-style output', () {
    for (final fx in all.where(
      (f) => f.json['model_id'] == 'coco-yolo11n-baseline',
    )) {
      testWidgets(fx.name, (tester) async {
        final descriptorText = File(
          'assets/models/coco_yolo11n_baseline.json',
        ).readAsStringSync();
        final model = Uint8List.fromList(utf8.encode('stand-in model bytes'));
        final descriptor = jsonDecode(descriptorText) as Map<String, dynamic>
          ..['model_file'] = 'stand_in.tflite'
          ..['model_sha256'] = sha256.convert(model).toString();
        final backend = ReplayBackend(fx.output(normalized: true), fx.imgsz);
        final detector = YoloDetector(
          descriptorPath: 'assets/models/coco_yolo11n_baseline.json',
          assets: MapAssets(
            {
              'assets/models/coco_yolo11n_baseline.json': jsonEncode(
                descriptor,
              ),
            },
            {'assets/models/stand_in.tflite': model},
          ),
          backend: backend,
        );
        await detector.load();
        expect(detector.state, DetectorState.ready);
        expect(detector.kind, DetectorKind.baselineUnvalidated);

        final bytes = File(fx.imagePath).readAsBytesSync();
        final result = (await tester.runAsync(
          () => detector.detect(DetectorInput.encoded(bytes)),
        ))!;
        expect(result.detectorId, 'coco-yolo11n-baseline');
        expect(result.isSimulated, isFalse);
        expect(result.imageWidth, fx.width);
        expect(result.imageHeight, fx.height);
        // The descriptor asks for NCHW: the backend must receive channel
        // planes. Pixel (0,0) of the red plane equals HWC element 0.
        final input = backend.lastInput!;
        final decoded = (await tester.runAsync(
          () => const FlutterImageDecoder().decode(bytes),
        ))!;
        final hwc = prepareInput(decoded.image, fx.imgsz).tensor;
        final plane = fx.imgsz * fx.imgsz;
        for (final i in <int>[0, 12345, plane - 1]) {
          expect(input[i], hwc[i * 3]);
          expect(input[plane + i], hwc[i * 3 + 1]);
          expect(input[2 * plane + i], hwc[i * 3 + 2]);
        }
        expectMatchesReference(fx, result.objects);
      });
    }
  });
}
