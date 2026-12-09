import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:netra_vision/detection/detection_types.dart';
import 'package:netra_vision/detection/image_decoding.dart';

Uint8List fixture(String name) =>
    File('test/fixtures/images/$name').readAsBytesSync();

List<int> rgbAt(RgbImage im, int x, int y) {
  final i = (y * im.width + x) * 3;
  return <int>[im.pixels[i], im.pixels[i + 1], im.pixels[i + 2]];
}

void main() {
  group('EXIF orientation reader', () {
    test('reads orientation 6', () {
      expect(readExifOrientation(fixture('exif_orientation_6.jpg')), 6);
    });

    test('returns null without EXIF or for non-JPEG data', () {
      expect(readExifOrientation(fixture('no_exif.jpg')), isNull);
      expect(
        readExifOrientation(Uint8List.fromList(<int>[1, 2, 3, 4])),
        isNull,
      );
      expect(readExifOrientation(Uint8List(0)), isNull);
    });

    test('truncated data does not throw', () {
      final b = fixture('exif_orientation_6.jpg');
      for (final n in <int>[3, 10, 30, 60]) {
        expect(
          () => readExifOrientation(Uint8List.sublistView(b, 0, n)),
          returnsNormally,
        );
      }
    });
  });

  group('Flutter decoder', () {
    testWidgets('applies EXIF orientation: a stored 64 x 32 image becomes '
        'an upright 32 x 64 image', (tester) async {
      final decoded = (await tester.runAsync(
        () => const FlutterImageDecoder().decode(
          fixture('exif_orientation_6.jpg'),
        ),
      ))!;
      expect(decoded.exifOrientation, 6);
      expect(decoded.image.width, 32);
      expect(decoded.image.height, 64);
      // Stored top-left (red) is displayed top-right after a 90 degree turn.
      final topRight = rgbAt(decoded.image, 31, 0);
      expect(topRight[0], greaterThan(200));
      expect(topRight[2], lessThan(60));
      // Stored bottom-right (blue) is displayed bottom-left.
      final bottomLeft = rgbAt(decoded.image, 0, 63);
      expect(bottomLeft[2], greaterThan(200));
      expect(bottomLeft[0], lessThan(60));
    });

    testWidgets('an image without EXIF keeps its stored orientation', (
      tester,
    ) async {
      final decoded = (await tester.runAsync(
        () => const FlutterImageDecoder().decode(fixture('no_exif.jpg')),
      ))!;
      expect(decoded.exifOrientation, isNull);
      expect(decoded.image.width, 64);
      expect(decoded.image.height, 32);
      expect(rgbAt(decoded.image, 0, 0)[0], greaterThan(200));
    });

    testWidgets('undecodable bytes are reported as bad input', (tester) async {
      Object? error;
      await tester.runAsync(() async {
        try {
          await const FlutterImageDecoder().decode(
            Uint8List.fromList(<int>[0xFF, 0xD8, 1, 2, 3]),
          );
        } catch (e) {
          error = e;
        }
      });
      expect(
        error,
        isA<DetectorFailure>().having(
          (f) => f.code,
          'code',
          DetectorFailure.badInput,
        ),
      );
    });

    testWidgets('empty and oversized images are rejected', (tester) async {
      final errors = <Object>[];
      await tester.runAsync(() async {
        for (final call in <Future<DecodedImage> Function()>[
          () => const FlutterImageDecoder().decode(Uint8List(0)),
          () => const FlutterImageDecoder(
            maxPixels: 100,
          ).decode(fixture('no_exif.jpg')),
        ]) {
          try {
            await call();
          } catch (e) {
            errors.add(e);
          }
        }
      });
      expect(errors, hasLength(2));
      for (final e in errors) {
        expect(
          e,
          isA<DetectorFailure>().having(
            (f) => f.code,
            'code',
            DetectorFailure.badInput,
          ),
        );
      }
    });
  });
}
