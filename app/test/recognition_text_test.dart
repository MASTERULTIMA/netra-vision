import 'package:flutter_test/flutter_test.dart';
import 'package:netra_vision/core/app_strings.dart';
import 'package:netra_vision/core/recognition_text.dart';
import 'package:netra_vision/detection/class_catalog.dart';
import 'package:netra_vision/detection/detection_types.dart';
import 'package:netra_vision/detection/spatial.dart';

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
  detectorId: kind == DetectorKind.simulation
      ? 'simulation-v1'
      : 'coco-yolo11n-baseline',
  kind: kind,
  imageWidth: 640,
  imageHeight: 480,
  rotationAppliedDegrees: 0,
  inferenceTime: Duration.zero,
  totalTime: Duration.zero,
);

const FindItemTarget bottle = FindItemTarget('bottle', 'Botol');

void main() {
  group('navigation awareness', () {
    test('only navigation classes are reported, highest score first', () {
      final items = navigationItems(
        result([
          obj('chair', 0.6, 0.1),
          obj('bottle', 0.95, 0.5), // a Find My Item class, not navigation
          obj('person', 0.8, 0.5),
        ]),
      );
      expect(items.map((i) => i.classKey), <String>['person', 'chair']);
      expect(items.first.zone, HorizontalZone.center);
      expect(items.last.zone, HorizontalZone.left);
    });

    test('several boxes of one class in one zone are merged', () {
      final items = navigationItems(
        result([
          obj('chair', 0.5, 0.1),
          obj('chair', 0.7, 0.2),
          obj('chair', 0.6, 0.9),
        ]),
      );
      expect(items, hasLength(2));
      expect(items.first.confidence, 0.7);
      expect(items.first.zone, HorizontalZone.left);
    });

    test('the spoken summary names objects and coarse directions', () {
      final s = navigationSpokenSummary(
        result([obj('chair', 0.6, 0.1), obj('person', 0.8, 0.5)]),
      );
      expect(
        s,
        '${AppStrings.navigationPossiblySeen} orang di tengah dan kursi di kiri.',
      );
    });

    test('at most three objects are read out', () {
      final s = navigationSpokenSummary(
        result([
          obj('chair', 0.9, 0.1),
          obj('person', 0.8, 0.5),
          obj('dog', 0.7, 0.9),
          obj('bench', 0.6, 0.5),
        ]),
      );
      expect(s, contains(AppStrings.andOtherObjects));
      expect(s, isNot(contains('bangku')));
    });

    test('no detection is never presented as a safe or clear path', () {
      final s = navigationSpokenSummary(result([obj('bottle', 0.9, 0.5)]));
      expect(s, AppStrings.navigationNothingRecognised);
      expect(s, contains('bukan tanda jalur aman'));
      for (final claim in <String>[
        'jalur aman.',
        'aman dilalui',
        'tidak ada rintangan',
        'jalan bebas',
      ]) {
        expect(s.toLowerCase().startsWith(claim), isFalse);
      }
    });

    test('a simulated result is spoken as a simulation', () {
      final s = navigationSpokenSummary(
        result([obj('chair', 0.91, 0.17)], kind: DetectorKind.simulation),
      );
      expect(s, startsWith(AppStrings.simulatedSpeechPrefix));
      expect(s, contains('${AppStrings.exampleOutputLabel}: Kursi di kiri'));
    });
  });

  group('Find My Item', () {
    test('a match is reported with its coarse direction', () {
      final o = matchFindItem(
        result([obj('bottle', 0.7, 0.85), obj('cup', 0.9, 0.5)]),
        bottle,
      );
      expect(o.found, isTrue);
      expect(o.matches, hasLength(1));
      expect(
        findItemSpokenSummary(o),
        'Botol ${AppStrings.findPossiblyVisible} di kanan gambar.',
      );
    });

    test('several matches: the highest score is described', () {
      final o = matchFindItem(
        result([obj('bottle', 0.5, 0.1), obj('bottle', 0.8, 0.5)]),
        bottle,
      );
      expect(o.best!.confidence, 0.8);
      expect(
        findItemSpokenSummary(o),
        'Ada 2 kemungkinan botol. Yang skornya paling tinggi di tengah gambar.',
      );
    });

    test('not found refers to this image only and suggests what to do', () {
      final o = matchFindItem(result([obj('cup', 0.9, 0.5)]), bottle);
      expect(o.found, isFalse);
      final s = findItemSpokenSummary(o);
      expect(s, startsWith('Botol tidak terlihat pada gambar ini.'));
      expect(s, contains('Arahkan kamera'));
      expect(s, isNot(contains('tidak ada di ruangan')));
    });

    test('other classes never count as the target', () {
      final o = matchFindItem(
        result([obj('wine glass', 0.99, 0.5)]),
        const FindItemTarget('cup', 'Cangkir atau gelas'),
      );
      expect(o.found, isFalse);
    });

    test('the app\'s cup target also accepts a glass labelled wine glass', () {
      final cup = findItemTargets.firstWhere((t) => t.classKey == 'cup');
      final o = matchFindItem(
        result([obj('wine glass', 0.6, 0.2), obj('bowl', 0.9, 0.5)]),
        cup,
      );
      expect(o.found, isTrue);
      expect(o.matches.single.classKey, 'wine glass');
      expect(
        findItemSpokenSummary(o),
        'Cangkir atau gelas ${AppStrings.findPossiblyVisible} di kiri gambar.',
      );
    });
  });

  group('detector labels', () {
    test('each kind has a label', () {
      expect(detectorKindLabel(DetectorKind.simulation), contains('SIMULASI'));
      expect(
        detectorKindLabel(DetectorKind.baselineUnvalidated),
        contains('BELUM DIVALIDASI'),
      );
      expect(
        detectorKindLabel(DetectorKind.specialistGated),
        AppStrings.kindGated,
      );
    });

    test('unavailable messages say that no substitute result is shown', () {
      expect(
        detectorUnavailableMessage(
          const DetectorFailure(DetectorFailure.modelMissing),
        ),
        AppStrings.detectorNotPackaged,
      );
      expect(
        detectorUnavailableMessage(
          const DetectorFailure(DetectorFailure.runtimeUnavailable),
        ),
        AppStrings.detectorNotPackaged,
      );
      expect(
        AppStrings.detectorNotPackaged,
        contains('Tidak ada hasil pengganti'),
      );
      expect(
        detectorUnavailableMessage(
          const DetectorFailure(DetectorFailure.modelCorrupt),
        ),
        AppStrings.detectorCorrupt,
      );
      expect(
        detectorUnavailableMessage(
          const DetectorFailure(DetectorFailure.gated),
        ),
        AppStrings.detectorGated,
      );
      expect(detectorUnavailableMessage(null), AppStrings.detectorLoadFailed);
    });
  });
}
