// Real-runtime checks: the packaged LiteRT model run by the real LiteRT
// interpreter (flutter_litert, CPU) through the app's YoloDetector, compared
// with the Ultralytics reference detections of the source PyTorch checkpoint.
//
// On a Windows host, flutter_litert loads the LiteRT C library bundled in its
// package (windows/libtensorflowlite_c-win.dll). These tests therefore
// exercise the same model file, Dart pre-/post-processing and interpreter
// API as the Android app, but on the host CPU, not on a phone.
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:netra_vision/detection/detection_types.dart';
import 'package:netra_vision/detection/litert_backend.dart';
import 'package:netra_vision/detection/model_descriptor.dart';
import 'package:netra_vision/detection/object_detector.dart';

const descriptorPath = 'assets/models/coco_yolo11n_baseline.json';

/// Reads assets from the app folder, like the bundle does in the app.
class FileAssets implements ModelAssets {
  FileAssets([this.overrides = const <String, String>{}]);

  final Map<String, String> overrides;

  @override
  Future<String?> loadText(String path) async {
    final o = overrides[path];
    if (o != null) return o;
    final f = File(path);
    return f.existsSync() ? f.readAsStringSync() : null;
  }

  @override
  Future<Uint8List?> loadBytes(String path) async {
    final f = File(path);
    return f.existsSync() ? f.readAsBytesSync() : null;
  }
}

List<Map<String, dynamic>> cocoFixtures() =>
    Directory('test/fixtures/model_parity')
        .listSync()
        .whereType<File>()
        .where((f) => f.path.contains('coco-yolo11n-baseline__'))
        .map((f) => jsonDecode(f.readAsStringSync()) as Map<String, dynamic>)
        .toList()
      ..sort((a, b) => (a['image'] as String).compareTo(b['image'] as String));

/// Same detections as the PyTorch reference, within the tolerance proposed in
/// note 19 section 10: same classes in the same order, score within 0.02,
/// box corners within 2 px of the original image.
void expectCloseToReference(
  Map<String, dynamic> fx,
  List<DetectedObject> objects,
) {
  final ref = (fx['reference_detections'] as List).cast<Map>();
  final w = fx['orig_width'] as int;
  final h = fx['orig_height'] as int;
  final name = fx['image'];
  expect(
    objects.map((o) => o.classKey).toList(),
    ref.map((r) => r['class_name']).toList(),
    reason: '$name classes',
  );
  for (var i = 0; i < ref.length; i++) {
    final r = ref[i];
    final o = objects[i];
    expect(o.confidence, closeTo((r['score'] as num).toDouble(), 0.02));
    expect(o.box.left * w, closeTo((r['x1'] as num).toDouble(), 2.0));
    expect(o.box.top * h, closeTo((r['y1'] as num).toDouble(), 2.0));
    expect(o.box.right * w, closeTo((r['x2'] as num).toDouble(), 2.0));
    expect(o.box.bottom * h, closeTo((r['y2'] as num).toDouble(), 2.0));
  }
}

void main() {
  final descriptorText = File(descriptorPath).readAsStringSync();
  final descriptor = ModelDescriptor.parse(descriptorText);

  test('the descriptor names a packaged model whose SHA-256 matches', () {
    expect(descriptor.modelFile, isNotNull);
    final bytes = File(
      'assets/models/${descriptor.modelFile}',
    ).readAsBytesSync();
    expect(sha256.convert(bytes).toString(), descriptor.modelSha256);
    expect(descriptor.kind, DetectorKind.baselineUnvalidated);
    expect(descriptor.exportStatus, 'exported');
  });

  test('LiteRT loads the model; tensors match the descriptor', () async {
    final backend = LiteRtBackend(runInBackgroundIsolate: false);
    final bytes = File(
      'assets/models/${descriptor.modelFile}',
    ).readAsBytesSync();
    await backend.load(bytes, descriptor);
    final s = descriptor.inputSize;
    expect(backend.inputShape, <int>[1, 3, s, s]);
    expect(backend.outputShape, <int>[
      1,
      4 + descriptor.classNames.length,
      8400,
    ]);
    final out = await backend.run(Float32List(3 * s * s));
    expect(out.length, backend.outputLength);
    expect(out.every((v) => v.isFinite), isTrue);
    await backend.close();
  });

  test('a descriptor with the wrong layout is rejected, not guessed', () async {
    final json = jsonDecode(descriptorText) as Map<String, dynamic>;
    (json['input'] as Map<String, dynamic>)['layout'] = 'NHWC';
    final wrong = ModelDescriptor.parse(jsonEncode(json));
    final bytes = File(
      'assets/models/${descriptor.modelFile}',
    ).readAsBytesSync();
    await expectLater(
      LiteRtBackend(runInBackgroundIsolate: false).load(bytes, wrong),
      throwsA(
        isA<DetectorFailure>().having(
          (f) => f.code,
          'code',
          DetectorFailure.loadFailed,
        ),
      ),
    );
  });

  test('a wrong-length input is refused', () async {
    final backend = LiteRtBackend(runInBackgroundIsolate: false);
    await backend.load(
      File('assets/models/${descriptor.modelFile}').readAsBytesSync(),
      descriptor,
    );
    await expectLater(
      backend.run(Float32List(10)),
      throwsA(isA<DetectorFailure>()),
    );
    await backend.close();
  });

  for (final background in <bool>[false, true]) {
    group('YoloDetector + real LiteRT reproduces the PyTorch reference '
        '(${background ? 'background isolate' : 'calling isolate'})', () {
      for (final fx in cocoFixtures()) {
        testWidgets(fx['image'] as String, (tester) async {
          final detector = YoloDetector(
            descriptorPath: descriptorPath,
            assets: FileAssets(),
            backend: LiteRtBackend(runInBackgroundIsolate: background),
          );
          await tester.runAsync(detector.load);
          expect(detector.failure, isNull);
          expect(detector.state, DetectorState.ready);
          final bytes = File('test/fixtures/${fx['image']}').readAsBytesSync();
          final result = (await tester.runAsync(
            () => detector.detect(DetectorInput.encoded(bytes)),
          ))!;
          expect(result.isSimulated, isFalse);
          expect(result.kind, DetectorKind.baselineUnvalidated);
          expectCloseToReference(fx, result.objects);
          // ignore: avoid_print
          print(
            '${fx['image']}: ${result.objects.map((o) => '${o.classKey} ${o.confidence.toStringAsFixed(3)}').join(', ')}'
            ' | inference ${result.inferenceTime.inMilliseconds} ms,'
            ' total ${result.totalTime.inMilliseconds} ms (host CPU)',
          );
          await tester.runAsync(detector.dispose);
        });
      }
    });
  }
}
