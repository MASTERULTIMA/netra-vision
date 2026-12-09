import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:netra_vision/detection/detection_types.dart';
import 'package:netra_vision/detection/preprocess.dart';

/// 2 x 3 image whose pixels encode their position: R = x, G = y, B = 7.
RgbImage positionImage(int w, int h) {
  final p = Uint8List(w * h * 3);
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      final i = (y * w + x) * 3;
      p[i] = x;
      p[i + 1] = y;
      p[i + 2] = 7;
    }
  }
  return RgbImage(w, h, p);
}

List<int> pixelAt(RgbImage im, int x, int y) {
  final i = (y * im.width + x) * 3;
  return <int>[im.pixels[i], im.pixels[i + 1], im.pixels[i + 2]];
}

void main() {
  group('pythonRound', () {
    test('rounds halves to even like Python', () {
      expect(pythonRound(0.5), 0);
      expect(pythonRound(1.5), 2);
      expect(pythonRound(2.5), 2);
      expect(pythonRound(106.5), 106);
      expect(pythonRound(107.5), 108);
      expect(pythonRound(-0.5), 0);
      expect(pythonRound(-1.5), -2);
    });

    test('rounds other values to the nearest integer', () {
      expect(pythonRound(106.9), 107);
      expect(pythonRound(426.24), 426);
      expect(pythonRound(79.9), 80);
      expect(pythonRound(-0.6), -1);
    });
  });

  group('letterbox', () {
    test('matches the Ultralytics parameters stored in every fixture', () {
      final files = Directory(
        'test/fixtures/model_parity',
      ).listSync().whereType<File>().where((f) => f.path.endsWith('.json'));
      expect(files, isNotEmpty);
      for (final f in files) {
        final j = jsonDecode(f.readAsStringSync()) as Map<String, dynamic>;
        final lb = j['letterbox'] as Map<String, dynamic>;
        final t = LetterboxTransform.compute(
          j['orig_width'] as int,
          j['orig_height'] as int,
          j['imgsz'] as int,
        );
        expect(t.ratio, closeTo((lb['ratio'] as num).toDouble(), 1e-12));
        expect(t.resizedWidth, lb['new_unpad_width'], reason: f.path);
        expect(t.resizedHeight, lb['new_unpad_height'], reason: f.path);
        expect(t.padLeft, lb['pad_left'], reason: f.path);
        expect(t.padTop, lb['pad_top'], reason: f.path);
      }
    });

    test('a 500 x 333 image is scaled up and padded 107 px on top', () {
      final t = LetterboxTransform.compute(500, 333, 640);
      expect(t.ratio, closeTo(1.28, 1e-12));
      expect(t.resizedWidth, 640);
      expect(t.resizedHeight, 426);
      expect(t.padLeft, 0);
      expect(t.padTop, 107);
    });

    test('restoreBox undoes padding and scaling and clips to the image', () {
      final t = LetterboxTransform.compute(1280, 720, 640); // r 0.5, pad 140
      expect(t.padTop, 140);
      final b = t.restoreBox(100, 140, 200, 500);
      expect(b[0], closeTo(200, 1e-9));
      expect(b[1], closeTo(0, 1e-9));
      expect(b[2], closeTo(400, 1e-9));
      expect(b[3], closeTo(720, 1e-9));
      final clipped = t.restoreBox(-10, 0, 700, 640);
      expect(clipped, <double>[0, 0, 1280, 720]);
    });

    test('invalid sizes are rejected', () {
      expect(() => LetterboxTransform.compute(0, 10, 640), throwsArgumentError);
    });
  });

  group('rotation', () {
    final im = positionImage(3, 2);

    test('0 degrees returns the same image', () {
      expect(identical(rotateClockwise(im, 0), im), isTrue);
      expect(identical(rotateClockwise(im, 360), im), isTrue);
    });

    test('90 degrees clockwise: the left column becomes the top row', () {
      final r = rotateClockwise(im, 90);
      expect(r.width, 2);
      expect(r.height, 3);
      // Source bottom-left (0,1) goes to the top-left.
      expect(pixelAt(r, 0, 0), <int>[0, 1, 7]);
      // Source top-left (0,0) goes to the top-right.
      expect(pixelAt(r, 1, 0), <int>[0, 0, 7]);
      expect(pixelAt(r, 1, 2), <int>[2, 0, 7]);
    });

    test('180 degrees swaps opposite corners', () {
      final r = rotateClockwise(im, 180);
      expect(r.width, 3);
      expect(r.height, 2);
      expect(pixelAt(r, 0, 0), <int>[2, 1, 7]);
      expect(pixelAt(r, 2, 1), <int>[0, 0, 7]);
    });

    test('270 degrees clockwise: the top row becomes the left column', () {
      final r = rotateClockwise(im, 270);
      expect(r.width, 2);
      expect(r.height, 3);
      expect(pixelAt(r, 0, 2), <int>[0, 0, 7]);
      expect(pixelAt(r, 0, 0), <int>[2, 0, 7]);
      expect(rotateClockwise(im, -90).pixels, r.pixels);
    });

    test('four quarter turns give the original image back', () {
      var r = im;
      for (var i = 0; i < 4; i++) {
        r = rotateClockwise(r, 90);
      }
      expect(r.pixels, im.pixels);
    });

    test('other angles are rejected', () {
      expect(() => rotateClockwise(im, 45), throwsArgumentError);
    });
  });

  group('bilinear resize', () {
    test('same size returns the image unchanged', () {
      final im = positionImage(4, 4);
      expect(identical(resizeBilinear(im, 4, 4), im), isTrue);
    });

    test('a uniform image stays uniform', () {
      final im = RgbImage(5, 3, Uint8List(45)..fillRange(0, 45, 90));
      final r = resizeBilinear(im, 11, 7);
      expect(r.pixels.every((v) => v == 90), isTrue);
    });

    test('doubling a two-pixel gradient follows OpenCV pixel centres', () {
      // OpenCV INTER_LINEAR: [0, 100] -> [0, 25, 75, 100].
      final im = RgbImage(
        2,
        1,
        Uint8List.fromList(<int>[0, 0, 0, 100, 100, 100]),
      );
      final r = resizeBilinear(im, 4, 1);
      expect(
        <int>[for (var x = 0; x < 4; x++) r.pixels[x * 3]],
        <int>[0, 25, 75, 100],
      );
    });
  });

  group('input tensor', () {
    test('letterbox padding is grey 114 and the image is copied in RGB', () {
      // 4 x 2 red image into an 8 x 8 input: resized to 8 x 4, padded 2 rows.
      final px = Uint8List(4 * 2 * 3);
      for (var i = 0; i < 8; i++) {
        px[i * 3] = 255;
      }
      final prepared = prepareInput(RgbImage(4, 2, px), 8);
      expect(prepared.letterbox.padTop, 2);
      expect(prepared.tensor.length, 8 * 8 * 3);
      double at(int x, int y, int c) => prepared.tensor[(y * 8 + x) * 3 + c];
      expect(at(0, 0, 0), closeTo(114 / 255, 1e-6));
      expect(at(7, 7, 2), closeTo(114 / 255, 1e-6));
      expect(at(3, 3, 0), closeTo(1.0, 1e-6));
      expect(at(3, 3, 1), closeTo(0.0, 1e-6));
      expect(at(3, 5, 2), closeTo(0.0, 1e-6));
    });
  });

  group('tensor layout', () {
    test('HWC to CHW puts each colour channel in its own plane', () {
      // 2 x 2 image: pixel i has R = i, G = 10 + i, B = 20 + i.
      final hwc = Float32List.fromList(<double>[
        0, 10, 20, 1, 11, 21, //
        2, 12, 22, 3, 13, 23,
      ]);
      expect(hwcToChw(hwc, 2), <double>[
        0,
        1,
        2,
        3,
        10,
        11,
        12,
        13,
        20,
        21,
        22,
        23,
      ]);
    });

    test('a tensor of the wrong size is rejected', () {
      expect(() => hwcToChw(Float32List(5), 2), throwsArgumentError);
    });
  });
}
