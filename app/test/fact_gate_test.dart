import 'dart:math';

import 'package:flutter_test/flutter_test.dart';
import 'package:netra_vision/core/app_strings.dart';
import 'package:netra_vision/core/recognition_text.dart';
import 'package:netra_vision/detection/class_catalog.dart';
import 'package:netra_vision/detection/detection_types.dart';
import 'package:netra_vision/explain/fact_gate.dart';

DetectedObject obj(String key, double conf, double cx) => DetectedObject(
  classKey: key,
  classIndex: coco80ClassNames.indexOf(key),
  confidence: conf,
  box: NormalizedBox(cx - 0.05, 0.3, cx + 0.05, 0.7),
);

DetectionResult result(
  List<DetectedObject> objects, {
  DetectorKind kind = DetectorKind.baselineUnvalidated,
}) => DetectionResult(
  objects: objects,
  detectorId: 'coco-yolo11n-baseline',
  kind: kind,
  imageWidth: 640,
  imageHeight: 480,
  rotationAppliedDegrees: 0,
  inferenceTime: Duration.zero,
  totalTime: Duration.zero,
);

VerifiedFacts navFacts(DetectionResult r) =>
    VerifiedFacts.fromResult(r, allowedKeys: navigationClassKeys);

void main() {
  group('every template sentence passes the gate', () {
    test('navigation: 2,000 random scans over all 80 COCO classes', () {
      final rng = Random(20261107);
      for (var i = 0; i < 2000; i++) {
        final n = rng.nextInt(7);
        final r = result([
          for (var k = 0; k < n; k++)
            obj(
              coco80ClassNames[rng.nextInt(80)],
              0.4 + rng.nextDouble() * 0.6,
              0.06 + rng.nextDouble() * 0.88,
            ),
        ]);
        final text = navigationSpokenSummary(r);
        final g = checkSpokenScanText(text, navFacts(r));
        expect(g.passed, isTrue, reason: '$text -> ${g.problems}');
      }
    });

    test('Find My Item: every target, found once, several times, or not', () {
      final rng = Random(7);
      for (final target in findItemTargets) {
        for (final key in target.classKeys) {
          for (final n in <int>[0, 1, 3]) {
            final r = result([
              for (var k = 0; k < n; k++) obj(key, 0.5, rng.nextDouble()),
              obj('chair', 0.9, 0.5),
            ]);
            final text = findItemSpokenSummary(matchFindItem(r, target));
            final facts = VerifiedFacts.fromResult(
              r,
              allowedKeys: target.classKeys,
              target: target,
            );
            final g = checkSpokenScanText(text, facts);
            expect(g.passed, isTrue, reason: '$text -> ${g.problems}');
          }
        }
      }
    });

    test('the labelled simulation passes', () {
      final r = result([
        obj('chair', 0.91, 0.17),
      ], kind: DetectorKind.simulation);
      expect(
        checkSpokenScanText(navigationSpokenSummary(r), navFacts(r)).passed,
        isTrue,
      );
    });

    test('the fallback sentence itself passes with empty facts', () {
      final r = result(const <DetectedObject>[]);
      expect(
        checkSpokenScanText(AppStrings.scanTextWithheld, navFacts(r)).passed,
        isTrue,
      );
    });
  });

  group('the gate rejects', () {
    final chairLeft = result([obj('chair', 0.8, 0.1)]);
    final facts = navFacts(chairLeft);

    void rejects(String text, String problem) {
      final g = checkSpokenScanText(text, facts);
      expect(g.passed, isFalse, reason: text);
      expect(g.problems.join(' | '), contains(problem), reason: text);
    }

    test('safety and free-path claims', () {
      rejects('Kemungkinan terlihat: kursi di kiri. Jalan aman.', 'aman');
      rejects('Kemungkinan kursi di kiri, jalur kosong.', 'kosong');
      rejects('Kemungkinan kursi di kiri. Tidak ada halangan.', 'halangan');
    });

    test('movement instructions and distances', () {
      rejects('Kemungkinan kursi di kiri, silakan maju.', 'maju');
      rejects('Kemungkinan kursi di kiri, belok kanan.', 'belok');
      rejects('Kemungkinan kursi di kiri, dua meter.', 'meter');
      rejects('Kemungkinan kursi dekat di kiri.', 'dekat');
    });

    test('objects the detector did not report', () {
      rejects('Kemungkinan terlihat: kursi dan orang di kiri.', 'orang');
      rejects('Kemungkinan terlihat: mobil di kanan.', 'mobil');
    });

    test('hazards no model in the app detects', () {
      rejects('Kemungkinan terlihat: kursi di kiri dan pintu.', 'pintu');
      rejects('Kemungkinan ada tangga turun.', 'tangga');
      rejects('Kemungkinan lubang di depan.', 'lubang');
    });

    test('a verified object without an uncertainty word', () {
      rejects('Kursi di kiri.', 'uncertainty');
    });

    test('only the fixed disclaimer may contain "aman"', () {
      expect(
        checkSpokenScanText(
          AppStrings.navigationNothingRecognised,
          navFacts(result(const <DetectedObject>[])),
        ).passed,
        isTrue,
      );
      rejects('Ini jalur aman.', 'aman');
    });
  });
}
