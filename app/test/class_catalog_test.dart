import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:netra_vision/detection/class_catalog.dart';

Map<String, dynamic> _descriptor() =>
    jsonDecode(
          File('assets/models/coco_yolo11n_baseline.json').readAsStringSync(),
        )
        as Map<String, dynamic>;

void main() {
  group('COCO class list', () {
    test('matches the class names read from yolo11n.pt', () {
      final names = (_descriptor()['class_names'] as List).cast<String>();
      expect(names, coco80ClassNames);
      expect(coco80ClassNames, hasLength(80));
      expect(coco80ClassNames.toSet(), hasLength(80));
    });

    test('has no door, stairs, pothole, bollard or tactile paving class', () {
      for (final absent in <String>[
        'door',
        'stairs',
        'stair',
        'pothole',
        'bollard',
        'pole',
        'tactile paving',
        'curb',
        'keys',
        'wallet',
      ]) {
        expect(coco80ClassNames, isNot(contains(absent)), reason: absent);
      }
    });
  });

  group('mode filters', () {
    test('every navigation class exists in the COCO model', () {
      expect(missingClassKeys(navigationClassKeys, coco80ClassNames), isEmpty);
    });

    test('every Find My Item target exists in the COCO model', () {
      expect(
        missingClassKeys(
          findItemTargets.expand((t) => t.classKeys),
          coco80ClassNames,
        ),
        isEmpty,
      );
    });

    test('Find My Item is a short list separate from navigation', () {
      final targets = findItemTargets.map((t) => t.classKey).toSet();
      expect(targets.length, findItemTargets.length);
      expect(findItemTargets.length, lessThanOrEqualTo(10));
      expect(targets.intersection(navigationClassKeys.toSet()), isEmpty);
    });

    test('a glass labelled wine glass counts for "cangkir atau gelas"', () {
      final cup = findItemTargets.firstWhere((t) => t.classKey == 'cup');
      expect(cup.classKeys, containsAll(<String>['cup', 'wine glass']));
    });

    test('road animals are announced in navigation', () {
      expect(navigationClassKeys, containsAll(<String>['cow', 'horse']));
    });

    test('a class is never in two Find My Item targets', () {
      final all = findItemTargets.expand((t) => t.classKeys).toList();
      expect(all.toSet().length, all.length);
    });

    test('missingClassKeys reports keys absent from a model', () {
      expect(
        missingClassKeys(<String>['chair', 'door'], coco80ClassNames),
        <String>['door'],
      );
      expect(missingClassKeys(<String>['chair'], <String>['pothole']), <String>[
        'chair',
      ]);
    });
  });

  group('Indonesian names', () {
    test('every navigation and Find My Item class has a name', () {
      for (final key in <String>[
        ...navigationClassKeys,
        ...findItemTargets.expand((t) => t.classKeys),
      ]) {
        expect(indonesianClassName(key), isNot(key), reason: key);
      }
    });

    test('unknown keys are returned unchanged; empty keys are named', () {
      expect(indonesianClassName('giraffe'), 'giraffe');
      expect(indonesianClassName('  '), 'Objek tidak dikenal');
    });

    test('the unsupported list names the hazards users may expect', () {
      final text = unsupportedObjectsId.join(' ');
      for (final word in <String>['pintu', 'tangga', 'lubang', 'taktil']) {
        expect(text, contains(word));
      }
    });
  });
}
