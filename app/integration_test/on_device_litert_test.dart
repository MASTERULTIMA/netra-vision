// On-device check of the packaged COCO baseline: the model and descriptor are
// read from the app bundle (as in the app), run by LiteRT on the device CPU
// through YoloDetector, and compared with the Ultralytics PyTorch reference.
//
// The fixture photos and reference JSON are not part of the app. Copy them
// into the app's private files directory first (debug build only):
//   tool/on_device/push_fixtures.sh
// then run:
//   flutter test integration_test/on_device_litert_test.dart -d <device>
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:netra_vision/detection/detection_types.dart';
import 'package:netra_vision/detection/litert_backend.dart';
import 'package:netra_vision/detection/object_detector.dart';

const fixtureDir = '/data/user/0/com.example.netra_vision/files/netra_fixtures';

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('packaged model on device reproduces the PyTorch reference', (
    tester,
  ) async {
    final dir = Directory(fixtureDir);
    expect(
      dir.existsSync(),
      isTrue,
      reason: 'run tool/on_device/push_fixtures.sh first',
    );
    final fixtures =
        dir
            .listSync()
            .whereType<File>()
            .where((f) => f.path.endsWith('.json'))
            .toList()
          ..sort((a, b) => a.path.compareTo(b.path));
    expect(fixtures, hasLength(4));

    final detector = YoloDetector(
      descriptorPath: 'assets/models/coco_yolo11n_baseline.json',
      assets: BundleModelAssets(),
      backend: LiteRtBackend(),
    );
    await detector.load();
    debugPrint(
      'NETRA_ONDEVICE platform=${Platform.operatingSystem} '
      'abi=${Platform.version} state=${detector.state.name} '
      'failure=${detector.failure}',
    );
    expect(detector.failure, isNull);
    expect(detector.state, DetectorState.ready);

    for (final f in fixtures) {
      final fx = jsonDecode(f.readAsStringSync()) as Map<String, dynamic>;
      final image = File(
        '$fixtureDir/${(fx['image'] as String).split('/').last}',
      ).readAsBytesSync();
      DetectionResult? result;
      final times = <int>[];
      for (var run = 0; run < 3; run++) {
        result = await detector.detect(DetectorInput.encoded(image));
        times.add(result.inferenceTime.inMilliseconds);
      }
      final r = result!;
      final ref = (fx['reference_detections'] as List).cast<Map>();
      final w = fx['orig_width'] as int;
      final h = fx['orig_height'] as int;
      debugPrint(
        'NETRA_ONDEVICE ${fx['image']} '
        'objects=${r.objects.map((o) => '${o.classKey}:${o.confidence.toStringAsFixed(3)}').join(',')} '
        'reference=${ref.map((d) => '${d['class_name']}:${(d['score'] as num).toStringAsFixed(3)}').join(',')} '
        'inference_ms=$times total_ms=${r.totalTime.inMilliseconds}',
      );
      expect(r.isSimulated, isFalse);
      expect(
        r.objects.map((o) => o.classKey).toList(),
        ref.map((d) => d['class_name']).toList(),
      );
      for (var i = 0; i < ref.length; i++) {
        final d = ref[i];
        final o = r.objects[i];
        expect(o.confidence, closeTo((d['score'] as num).toDouble(), 0.02));
        expect(o.box.left * w, closeTo((d['x1'] as num).toDouble(), 2.0));
        expect(o.box.top * h, closeTo((d['y1'] as num).toDouble(), 2.0));
        expect(o.box.right * w, closeTo((d['x2'] as num).toDouble(), 2.0));
        expect(o.box.bottom * h, closeTo((d['y2'] as num).toDouble(), 2.0));
      }
    }
    await detector.dispose();
  });
}
