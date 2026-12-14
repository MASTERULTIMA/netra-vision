// ENGINEERING PROTOTYPE tests: walkable-surface segmentation (replay pack and
// live LiteRT on the host CPU) and the debug navigation demo screen.
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:netra_vision/detection/detection_types.dart';
import 'package:netra_vision/detection/image_decoding.dart';
import 'package:netra_vision/screen/navigation_demo_screen.dart';
import 'package:netra_vision/segmentation/replay_pack.dart';
import 'package:netra_vision/segmentation/seg_preprocess.dart';
import 'package:netra_vision/segmentation/segmentation_backend.dart';
import 'package:netra_vision/segmentation/segmentation_types.dart';
import 'package:netra_vision/services/camera_service.dart';

Future<Uint8List> fileBytes(String p) async => File(p).readAsBytesSync();

void expectZonesClose(NearZones a, NearZones b) {
  for (final (x, y) in [
    (a.left, b.left),
    (a.centre, b.centre),
    (a.right, b.right),
  ]) {
    expect(x.walkable, closeTo(y.walkable, 1e-4));
    expect(x.notWalkable, closeTo(y.notWalkable, 1e-4));
    expect(x.edgeDropoff, closeTo(y.edgeDropoff, 1e-4));
    expect(x.notJudged, closeTo(y.notJudged, 1e-4));
    expect(x.notCovered, closeTo(y.notCovered, 1e-4));
  }
}

// The replay pack (development-clip photos) and the R2 weights are local
// only and not committed; tests that need them are skipped without them.
final String? _noPack = File('assets/nav_demo/index.json').existsSync()
    ? null
    : 'replay pack not present (assets/nav_demo is local only)';
final String? _noModel =
    File(
      'assets/models/sanpo_seg_v1_R2_portrait_320x480_fp32.tflite',
    ).existsSync()
    ? null
    : 'R2 weights not present (local only, licence not cleared)';
final String? _noPackOrModel = _noPack ?? _noModel;

void main() {
  group('preprocessing', () {
    test('resizeArea keeps a constant image constant and averages blocks', () {
      final flat = RgbImage(
        6,
        9,
        Uint8List(6 * 9 * 3)..fillRange(0, 6 * 9 * 3, 77),
      );
      final r = resizeArea(flat, 4, 6);
      expect(r.pixels.every((v) => v == 77), isTrue);
      // 2x1 -> 1x1 averages the two pixels.
      final two = RgbImage(2, 1, Uint8List.fromList([0, 0, 0, 100, 200, 50]));
      expect(resizeArea(two, 1, 1).pixels, [50, 100, 25]);
      // 3 -> 2 (scale 1.5): weights 2/3, 1/3 and 1/3, 2/3.
      final three = RgbImage(
        3,
        1,
        Uint8List.fromList([0, 0, 0, 90, 90, 90, 180, 180, 180]),
      );
      expect(resizeArea(three, 2, 1).pixels, [30, 30, 30, 150, 150, 150]);
    });

    test('toNchwUnit puts R, G, B planes in order, 0..1', () {
      final img = RgbImage(2, 1, Uint8List.fromList([255, 0, 51, 0, 255, 102]));
      final t = toNchwUnit(img);
      expect(t, [1.0, 0.0, 0.0, 1.0, closeTo(0.2, 1e-6), closeTo(0.4, 1e-6)]);
    });

    test(
      'logitsToMap: argmax, first class on ties, low confidence not judged',
      () {
        // 3 classes x 4 pixels, planar.
        final l = Float32List.fromList([
          5, 0, 1, 0, // class 0
          0, 5, 1, 0, // class 1
          0, 0, 1, 9, // class 2
        ]);
        final m = logitsToMap(l, 3, 4, 1, confMin: 0.6);
        expect(m.values, [0, 1, SegValue.notJudged, 2]);
      },
    );

    test('cropToPortrait2x3 keeps the bottom rows or the centre columns', () {
      RgbImage rows(int w, int h) {
        final p = Uint8List(w * h * 3);
        for (var y = 0; y < h; y++) {
          for (var x = 0; x < w; x++) {
            p[(y * w + x) * 3] = y;
            p[(y * w + x) * 3 + 1] = x;
          }
        }
        return RgbImage(w, h, p);
      }

      final tall = cropToPortrait2x3(rows(4, 10)); // 2:3 of width 4 -> 4x6
      expect([tall.width, tall.height], [4, 6]);
      expect(tall.pixels[0], 4); // first kept row is y = 4
      final wide = cropToPortrait2x3(rows(10, 6)); // -> 4x6, centred
      expect([wide.width, wide.height], [4, 6]);
      expect(wide.pixels[1], 3); // first kept column is x = 3
      final same = rows(480, 720);
      expect(identical(cropToPortrait2x3(same), same), isTrue);
    });

    test('yuvToUprightRgb: colour and 90-degree rotation', () {
      // 4x2 landscape frame, grey Y=100, neutral chroma, one bright pixel at
      // source (x=3, y=0) -> after 90 CW it is at output (x=1, y=3) in 2x4.
      final y = Uint8List.fromList([100, 100, 100, 250, 100, 100, 100, 100]);
      final uv = Uint8List.fromList([128, 128]);
      final f = YuvFrame(
        width: 4,
        height: 2,
        y: y,
        u: uv,
        v: uv,
        yRowStride: 4,
        uvRowStride: 2,
        uvPixelStride: 1,
        rotationDegrees: 90,
      );
      final img = yuvToUprightRgb(f);
      expect([img.width, img.height], [2, 4]);
      expect(img.pixels.sublist(0, 3), [100, 100, 100]);
      expect(img.pixels.sublist((3 * 2 + 1) * 3, (3 * 2 + 1) * 3 + 3), [
        250,
        250,
        250,
      ]);
      // Pure red-ish chroma: V > 128 raises R and lowers G.
      final red = yuvToUprightRgb(
        YuvFrame(
          width: 2,
          height: 2,
          y: Uint8List.fromList([100, 100, 100, 100]),
          u: Uint8List.fromList([128]),
          v: Uint8List.fromList([200]),
          yRowStride: 2,
          uvRowStride: 1,
          uvPixelStride: 1,
          rotationDegrees: 0,
        ),
      );
      expect(red.pixels[0], 201);
      expect(red.pixels[1], 49);
      expect(red.pixels[2], 100);
    });

    test('NearZones uses the lower third and three columns', () {
      final v = Uint8List(6 * 3)..fillRange(0, 18, SegValue.notWalkable);
      // Lower third = last row (round(2*3/3) = 2).
      v.setAll(12, [0, 0, 2, 2, SegValue.notJudged, SegValue.notCovered]);
      final z = NearZones.of(SegClassMap(6, 3, v));
      expect(z.left.walkable, 1.0);
      expect(z.centre.edgeDropoff, 1.0);
      expect(z.right.notJudged, 0.5);
      expect(z.right.notCovered, 0.5);
    });
  });

  group('replay pack', () {
    test('loads 119 frames with the R2 portrait model identity', () async {
      final pack = await ReplayPack.load(loader: fileBytes);
      expect(pack.frames, hasLength(119));
      expect(pack.modelId, 'sanpo-seg-v1-R2_portrait');
      expect(pack.modelSha256, startsWith('6c6e2a47'));
      expect(pack.frames[pack.nearest(50.0)].tVideoS, closeTo(50.0, 0.3));
    });

    testWidgets('decoded maps reproduce the stored zone figures', (
      tester,
    ) async {
      await tester.runAsync(() async {
        final pack = await ReplayPack.load(loader: fileBytes);
        for (final s in [0.0, 11.0, 50.0, 52.0]) {
          final f = pack.frames[pack.nearest(s)];
          final r = await pack.result(f);
          expect(r.map.width, 320);
          expect(r.map.height, 480);
          expect(r.source, SegSource.replay);
          expectZonesClose(r.zones, f.zones);
        }
      });
    });
  }, skip: _noPack);

  group('live LiteRT on the host CPU', () {
    testWidgets('same photos give the replay maps (argmax agreement >= 0.98)', (
      tester,
    ) async {
      await tester.runAsync(() async {
        final pack = await ReplayPack.load(loader: fileBytes);
        final backend = LiteRtSegmentationBackend(
          loader: fileBytes,
          runInBackgroundIsolate: false,
        );
        await backend.load();
        const decoder = FlutterImageDecoder();
        var worst = 1.0;
        for (final s in [0.0, 11.0, 50.0, 52.0]) {
          final f = pack.frames[pack.nearest(s)];
          final photo = (await decoder.decode(await pack.photoBytes(f))).image;
          final live = await backend.segment(photo);
          final replay = await pack.result(f);
          final a = live.map.agreementWith(replay.map);
          worst = math.min(worst, a);
          // ignore: avoid_print
          print(
            'NAV_PARITY t=${f.tVideoS} agreement=${a.toStringAsFixed(5)} ms=${live.inferenceMs!.toStringAsFixed(1)}',
          );
          expect(live.source, SegSource.live);
          expect(live.modelId, pack.modelId);
        }
        expect(worst, greaterThanOrEqualTo(0.98));
        await backend.close();
      });
    });

    test('a wrong model hash is refused', () async {
      final b = LiteRtSegmentationBackend(
        loader: (p) async {
          final bytes = File(p).readAsBytesSync();
          if (p.endsWith('.tflite')) bytes[100] ^= 0xFF;
          return bytes;
        },
      );
      await expectLater(b.load(), throwsA(isA<SegmentationUnavailable>()));
    });

    test('a missing model file is reported, not replaced', () async {
      final b = LiteRtSegmentationBackend(
        loader: (p) async => p.endsWith('.tflite')
            ? throw const FileSystemException('missing')
            : File(p).readAsBytesSync(),
      );
      await expectLater(b.load(), throwsA(isA<SegmentationUnavailable>()));
    });
  }, skip: _noPackOrModel);

  group('navigation demo screen', () {
    testWidgets(
      'shows warning, REPLAY source, model, time, zones; examples jump',
      (tester) async {
        await tester.binding.setSurfaceSize(const Size(480, 1600));
        await tester.runAsync(() async {
          await tester.pumpWidget(
            MaterialApp(
              home: NavigationDemoScreen(
                packLoader: () => ReplayPack.load(loader: fileBytes),
              ),
            ),
          );
          for (
            var i = 0;
            i < 40 &&
                find.byKey(NavigationDemoScreen.timeKey).evaluate().isEmpty;
            i++
          ) {
            await Future<void>.delayed(const Duration(milliseconds: 100));
            await tester.pump();
          }
        });
        expect(find.byKey(NavigationDemoScreen.warningKey), findsOneWidget);
        expect(find.textContaining('Bukan arahan berjalan'), findsOneWidget);
        expect(find.textContaining('SUMBER: REPLAY'), findsOneWidget);
        expect(find.textContaining('sanpo-seg-v1-R2_portrait'), findsOneWidget);
        expect(find.textContaining('t = 00:00.0'), findsOneWidget);
        expect(find.byKey(NavigationDemoScreen.zonesKey), findsOneWidget);

        await tester.runAsync(() async {
          await tester.tap(
            find.byKey(NavigationDemoScreen.exampleKey('fail_step')),
          );
          for (
            var i = 0;
            i < 40 && find.textContaining('t = 00:50.0').evaluate().isEmpty;
            i++
          ) {
            await Future<void>.delayed(const Duration(milliseconds: 100));
            await tester.pump();
          }
        });
        expect(find.textContaining('t = 00:50.0'), findsOneWidget);
        expect(find.textContaining('bukan label'), findsOneWidget);
        // The screen never claims a clear or safe path.
        expect(
          find.textContaining('jalur aman'),
          findsOneWidget,
        ); // only inside the "bukan ... jalur aman" warning
        await tester.binding.setSurfaceSize(null);
      },
    );
  }, skip: _noPack);
}
