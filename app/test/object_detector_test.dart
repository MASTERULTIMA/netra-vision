import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:netra_vision/detection/detection_types.dart';
import 'package:netra_vision/detection/inference_backend.dart';
import 'package:netra_vision/detection/model_descriptor.dart';
import 'package:netra_vision/detection/object_detector.dart';
import 'package:netra_vision/detection/preprocess.dart';
import 'package:netra_vision/detection/yolo_decoder.dart';

const String descriptorPath = 'assets/models/coco_yolo11n_baseline.json';

String packagedDescriptor() => File(descriptorPath).readAsStringSync();

class MapAssets implements ModelAssets {
  MapAssets({this.text = const {}, this.bytes = const {}});

  final Map<String, String> text;
  final Map<String, Uint8List> bytes;

  @override
  Future<String?> loadText(String path) async => text[path];

  @override
  Future<Uint8List?> loadBytes(String path) async => bytes[path];
}

class FakeBackend implements InferenceBackend {
  FakeBackend({this.available = true, this.loadError, this.output});

  final bool available;
  final Object? loadError;
  Float32List? output;
  int loads = 0;
  int runs = 0;
  int closes = 0;

  @override
  String get name => 'fake';

  @override
  bool get isAvailable => available;

  @override
  Future<void> load(Uint8List modelBytes, ModelDescriptor descriptor) async {
    loads += 1;
    final e = loadError;
    if (e != null) {
      throw e;
    }
  }

  @override
  Future<Float32List> run(Float32List input) async {
    runs += 1;
    return output ?? Float32List(84 * 8400);
  }

  @override
  Future<void> close() async {
    closes += 1;
  }
}

/// Packaged descriptor with an exported model file filled in.
({String text, Uint8List model}) withModel({String? sha}) {
  final model = Uint8List.fromList(List<int>.generate(64, (i) => i));
  final d = jsonDecode(packagedDescriptor()) as Map<String, dynamic>
    ..['model_file'] = 'coco.tflite'
    ..['model_sha256'] = sha ?? sha256.convert(model).toString();
  return (text: jsonEncode(d), model: model);
}

YoloDetector detectorWith(ModelAssets assets, InferenceBackend backend) =>
    YoloDetector(
      descriptorPath: descriptorPath,
      assets: assets,
      backend: backend,
    );

Future<DetectorFailure> failureOf(Future<Object?> call) async {
  try {
    await call;
  } on DetectorFailure catch (f) {
    return f;
  }
  fail('expected a DetectorFailure');
}

void main() {
  group('model descriptor', () {
    test('the packaged COCO descriptor parses and records its provenance', () {
      final d = ModelDescriptor.parse(packagedDescriptor());
      expect(d.detectorId, 'coco-yolo11n-baseline');
      expect(d.kind, DetectorKind.baselineUnvalidated);
      expect(d.classNames, hasLength(80));
      expect(d.inputSize, 640);
      expect(d.boxUnits, BoxUnits.normalized);
      // Ultralytics 8.4.182 LiteRT export traces the PyTorch NCHW graph.
      expect(d.inputLayout, TensorLayout.nchw);
      expect(d.confidenceThreshold, 0.40);
      expect(d.iouThreshold, 0.45);
      expect(
        d.sourceCheckpointSha256,
        '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1',
      );
      expect(d.license, contains('AGPL-3.0'));
      // Exported 2026-11-06 (tool/model_export/export_coco_litert.py); the
      // input layout was confirmed from the exported file: [1, 3, 640, 640].
      expect(d.modelFile, 'coco_yolo11n_baseline_fp32.tflite');
      expect(
        d.modelSha256,
        '6685a0ce9768b4b860e9976f4c059eb3cc240bf970b00b2350e00539a63217ac',
      );
      expect(d.exportStatus, 'exported');
    });

    test('malformed descriptors are rejected with descriptor_invalid', () {
      final good = jsonDecode(packagedDescriptor()) as Map<String, dynamic>;
      final cases = <String>[
        'not json',
        '[]',
        jsonEncode({...good}..remove('class_names')),
        jsonEncode({...good, 'class_names': <String>[]}),
        jsonEncode({...good, 'status': 'validated_by_magic'}),
        jsonEncode({
          ...good,
          'input': {...good['input'] as Map, 'height': 480},
        }),
        jsonEncode({
          ...good,
          'input': {...good['input'] as Map, 'layout': 'CHWN'},
        }),
        jsonEncode({
          ...good,
          'output': {'box_units': 'furlongs'},
        }),
      ];
      for (final text in cases) {
        expect(
          () => ModelDescriptor.parse(text),
          throwsA(
            isA<DetectorFailure>().having(
              (f) => f.code,
              'code',
              DetectorFailure.descriptorInvalid,
            ),
          ),
          reason: text.length > 40 ? text.substring(0, 40) : text,
        );
      }
    });
  });

  group('loading', () {
    test(
      'as packaged: the descriptor names the exported model; without its '
      'file the detector is unavailable (model_missing), not simulated',
      () async {
        final backend = FakeBackend();
        final det = detectorWith(
          MapAssets(text: {descriptorPath: packagedDescriptor()}),
          backend,
        );
        expect(det.state, DetectorState.uninitialized);
        await det.load();
        expect(det.state, DetectorState.unavailable);
        expect(det.failure!.code, DetectorFailure.modelMissing);
        expect(
          det.failure!.detail,
          contains('coco_yolo11n_baseline_fp32.tflite'),
        );
        expect(det.kind, DetectorKind.baselineUnvalidated);
        expect(det.classNames, hasLength(80));
        expect(backend.loads, 0);
      },
    );

    test('as packaged: the exported model file passes the SHA-256 check '
        'and is handed to the runtime', () async {
      final backend = FakeBackend();
      final det = detectorWith(
        MapAssets(
          text: {descriptorPath: packagedDescriptor()},
          bytes: {
            'assets/models/coco_yolo11n_baseline_fp32.tflite': File(
              'assets/models/coco_yolo11n_baseline_fp32.tflite',
            ).readAsBytesSync(),
          },
        ),
        backend,
      );
      await det.load();
      expect(det.failure, isNull);
      expect(det.state, DetectorState.ready);
      expect(backend.loads, 1);
    });

    test('a missing descriptor is reported, not replaced', () async {
      final det = detectorWith(MapAssets(), FakeBackend());
      await det.load();
      expect(det.state, DetectorState.unavailable);
      expect(det.failure!.code, DetectorFailure.modelMissing);
    });

    test('a corrupt descriptor is an error', () async {
      final det = detectorWith(
        MapAssets(text: {descriptorPath: '{'}),
        FakeBackend(),
      );
      await det.load();
      expect(det.state, DetectorState.error);
      expect(det.failure!.code, DetectorFailure.descriptorInvalid);
    });

    test('a model file named but not packaged is model_missing', () async {
      final m = withModel();
      final det = detectorWith(
        MapAssets(text: {descriptorPath: m.text}),
        FakeBackend(),
      );
      await det.load();
      expect(det.state, DetectorState.unavailable);
      expect(det.failure!.code, DetectorFailure.modelMissing);
    });

    test('a model whose SHA-256 does not match is refused', () async {
      final m = withModel(sha: 'ab' * 32);
      final backend = FakeBackend();
      final det = detectorWith(
        MapAssets(
          text: {descriptorPath: m.text},
          bytes: {'assets/models/coco.tflite': m.model},
        ),
        backend,
      );
      await det.load();
      expect(det.state, DetectorState.error);
      expect(det.failure!.code, DetectorFailure.modelCorrupt);
      expect(backend.loads, 0);
    });

    test('without an inference runtime the detector is unavailable', () async {
      final m = withModel();
      final det = detectorWith(
        MapAssets(
          text: {descriptorPath: m.text},
          bytes: {'assets/models/coco.tflite': m.model},
        ),
        const NoInferenceBackend(),
      );
      await det.load();
      expect(det.state, DetectorState.unavailable);
      expect(det.failure!.code, DetectorFailure.runtimeUnavailable);
    });

    test(
      'a runtime that rejects the model leaves the detector in error',
      () async {
        final m = withModel();
        final det = detectorWith(
          MapAssets(
            text: {descriptorPath: m.text},
            bytes: {'assets/models/coco.tflite': m.model},
          ),
          FakeBackend(loadError: StateError('bad flatbuffer')),
        );
        await det.load();
        expect(det.state, DetectorState.error);
        expect(det.failure!.code, DetectorFailure.loadFailed);
        expect(det.failure!.detail, contains('bad flatbuffer'));
      },
    );

    test('a gated specialist model is not loaded', () async {
      final d = jsonDecode(withModel().text) as Map<String, dynamic>
        ..['status'] = 'specialist_gated';
      final backend = FakeBackend();
      final det = detectorWith(
        MapAssets(text: {descriptorPath: jsonEncode(d)}),
        backend,
      );
      await det.load();
      expect(det.state, DetectorState.unavailable);
      expect(det.failure!.code, DetectorFailure.gated);
      expect(backend.loads, 0);
    });

    test('a complete package loads once', () async {
      final m = withModel();
      final backend = FakeBackend();
      final det = detectorWith(
        MapAssets(
          text: {descriptorPath: m.text},
          bytes: {'assets/models/coco.tflite': m.model},
        ),
        backend,
      );
      await det.load();
      await det.load();
      expect(det.state, DetectorState.ready);
      expect(det.failure, isNull);
      expect(backend.loads, 1);
      await det.dispose();
      expect(backend.closes, 1);
    });
  });

  group('detecting', () {
    Future<YoloDetector> ready(FakeBackend backend) async {
      final m = withModel();
      final det = detectorWith(
        MapAssets(
          text: {descriptorPath: m.text},
          bytes: {'assets/models/coco.tflite': m.model},
        ),
        backend,
      );
      await det.load();
      return det;
    }

    RgbImage grey(int w, int h) =>
        RgbImage(w, h, Uint8List(w * h * 3)..fillRange(0, w * h * 3, 100));

    test('detect before load fails with not_ready', () async {
      final det = detectorWith(MapAssets(), FakeBackend());
      final f = await failureOf(det.detect(DetectorInput.pixels(grey(4, 4))));
      expect(f.code, DetectorFailure.notReady);
    });

    test('an unavailable detector never returns results', () async {
      final det = detectorWith(
        MapAssets(text: {descriptorPath: packagedDescriptor()}),
        FakeBackend(),
      );
      await det.load();
      final f = await failureOf(det.detect(DetectorInput.pixels(grey(4, 4))));
      expect(f.code, DetectorFailure.notReady);
    });

    test(
      'raw pixels are rotated upright and boxes refer to the upright image',
      () async {
        // One chair (class 56) centred in the 640 input, 64 x 64 px.
        final out = Float32List(84 * 8400);
        out[0] = 0.5;
        out[8400] = 0.5;
        out[2 * 8400] = 0.1;
        out[3 * 8400] = 0.1;
        out[(4 + 56) * 8400] = 0.9;
        final backend = FakeBackend(output: out);
        final det = await ready(backend);
        final result = await det.detect(
          DetectorInput.pixels(grey(480, 640), rotationDegrees: 90),
        );
        expect(result.imageWidth, 640);
        expect(result.imageHeight, 480);
        expect(result.rotationAppliedDegrees, 90);
        expect(result.kind, DetectorKind.baselineUnvalidated);
        expect(result.isSimulated, isFalse);
        final o = result.objects.single;
        expect(o.classKey, 'chair');
        expect(o.classIndex, 56);
        expect(o.box.centerX, closeTo(0.5, 1e-6));
        expect(o.box.centerY, closeTo(0.5, 1e-6));
        expect(o.box.width, closeTo(0.1, 1e-6));
        expect(backend.runs, 1);
      },
    );

    test('an invalid rotation is bad input', () async {
      final det = await ready(FakeBackend());
      final f = await failureOf(
        det.detect(DetectorInput.pixels(grey(8, 8), rotationDegrees: 45)),
      );
      expect(f.code, DetectorFailure.badInput);
    });

    test('an output of the wrong size is an inference failure', () async {
      final det = await ready(FakeBackend(output: Float32List(10)));
      final f = await failureOf(det.detect(DetectorInput.pixels(grey(8, 8))));
      expect(f.code, DetectorFailure.inferenceFailed);
    });
  });

  group('simulation', () {
    test('is labelled as simulation and ignores the image', () async {
      final sim = SimulatedDetector(delay: Duration.zero);
      expect(sim.kind, DetectorKind.simulation);
      await sim.load();
      expect(sim.state, DetectorState.ready);
      final a = await sim.detect(DetectorInput.encoded(Uint8List(0)));
      final b = await sim.detect(
        DetectorInput.encoded(Uint8List.fromList(<int>[1, 2, 3])),
      );
      expect(a.isSimulated, isTrue);
      expect(a.detectorId, 'simulation-v1');
      expect(a.objects.single.classKey, 'chair');
      expect(b.objects.single.box.left, a.objects.single.box.left);
    });
  });
}
