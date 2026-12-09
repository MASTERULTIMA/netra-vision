import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:netra_vision/detection/yolo_decoder.dart';

/// Builds a channel-major output for [anchors] anchors and [classes] classes.
/// Each entry: (anchor, cx, cy, w, h, class, score).
Float32List output(int classes, int anchors, List<List<num>> entries) {
  final out = Float32List((4 + classes) * anchors);
  for (final e in entries) {
    final a = e[0].toInt();
    out[a] = e[1].toDouble();
    out[anchors + a] = e[2].toDouble();
    out[2 * anchors + a] = e[3].toDouble();
    out[3 * anchors + a] = e[4].toDouble();
    out[(4 + e[5].toInt()) * anchors + a] = e[6].toDouble();
  }
  return out;
}

YoloDecodeConfig cfg({
  int classes = 3,
  int anchors = 10,
  BoxUnits units = BoxUnits.inputPixels,
  double conf = 0.40,
  double iou = 0.45,
  int maxDet = 300,
}) => YoloDecodeConfig(
  numClasses: classes,
  inputSize: 640,
  numAnchors: anchors,
  boxUnits: units,
  confidenceThreshold: conf,
  iouThreshold: iou,
  maxDetections: maxDet,
);

void main() {
  test('centre-size boxes become corners in input pixels', () {
    final dets = decodeYoloOutput(
      output(3, 10, [
        [0, 100, 200, 40, 60, 1, 0.9],
      ]),
      cfg(),
    );
    expect(dets, hasLength(1));
    final d = dets.single;
    expect(d.classIndex, 1);
    expect(d.score, closeTo(0.9, 1e-6));
    expect(<double>[d.x1, d.y1, d.x2, d.y2], <double>[80, 170, 120, 230]);
  });

  test('normalised outputs are scaled by the input size', () {
    final dets = decodeYoloOutput(
      output(3, 10, [
        [3, 0.5, 0.25, 0.1, 0.2, 2, 0.8],
      ]),
      cfg(units: BoxUnits.normalized),
    );
    final d = dets.single;
    expect(d.x1, closeTo(288, 1e-3));
    expect(d.y1, closeTo(96, 1e-3));
    expect(d.x2, closeTo(352, 1e-3));
    expect(d.y2, closeTo(224, 1e-3));
  });

  test('a score equal to the threshold is rejected, as in Ultralytics', () {
    final out = output(3, 10, [
      [0, 50, 50, 10, 10, 0, 0.40],
      [1, 150, 150, 10, 10, 0, 0.4001],
    ]);
    final dets = decodeYoloOutput(out, cfg());
    expect(dets, hasLength(1));
    expect(dets.single.score, closeTo(0.4001, 1e-6));
  });

  test('only the best class of an anchor is used', () {
    final out = output(3, 10, [
      [0, 50, 50, 10, 10, 0, 0.6],
    ]);
    out[(4 + 2) * 10 + 0] = 0.7; // class 2 also scores on anchor 0
    final dets = decodeYoloOutput(out, cfg());
    expect(dets.single.classIndex, 2);
    expect(dets.single.score, closeTo(0.7, 1e-6));
  });

  test('overlapping boxes of the same class are suppressed', () {
    final dets = decodeYoloOutput(
      output(3, 10, [
        [0, 100, 100, 50, 50, 0, 0.9],
        [1, 104, 102, 50, 50, 0, 0.8], // IoU about 0.85
        [2, 300, 300, 50, 50, 0, 0.7], // far away
      ]),
      cfg(),
    );
    expect(dets.map((d) => d.score.toStringAsFixed(1)), <String>['0.9', '0.7']);
  });

  test('overlapping boxes of different classes are both kept', () {
    final dets = decodeYoloOutput(
      output(3, 10, [
        [0, 100, 100, 50, 50, 0, 0.9],
        [1, 100, 100, 50, 50, 1, 0.8],
      ]),
      cfg(),
    );
    expect(dets.map((d) => d.classIndex), <int>[0, 1]);
  });

  test('overlap exactly at the IoU threshold is kept (strictly greater)', () {
    // Two 10 x 10 boxes; shifted by 5 px gives IoU 50 / 150 = 1/3.
    final dets = decodeYoloOutput(
      output(3, 10, [
        [0, 100, 100, 10, 10, 0, 0.9],
        [1, 105, 100, 10, 10, 0, 0.8],
      ]),
      cfg(iou: 1 / 3),
    );
    expect(dets, hasLength(2));
  });

  test('results are sorted by score and limited to maxDetections', () {
    final dets = decodeYoloOutput(
      output(3, 10, [
        for (var i = 0; i < 6; i++)
          [i, 60.0 * i + 30, 30, 20, 20, 0, 0.5 + i * 0.05],
      ]),
      cfg(maxDet: 4),
    );
    expect(dets, hasLength(4));
    for (var i = 1; i < dets.length; i++) {
      expect(dets[i - 1].score, greaterThanOrEqualTo(dets[i].score));
    }
    expect(dets.first.score, closeTo(0.75, 1e-6));
  });

  test('an output of the wrong size is rejected', () {
    expect(() => decodeYoloOutput(Float32List(10), cfg()), throwsArgumentError);
  });

  test('iou of identical, disjoint and touching boxes', () {
    const a = RawDetection(0, 1, 0, 0, 10, 10);
    const b = RawDetection(0, 1, 20, 20, 30, 30);
    const c = RawDetection(0, 1, 10, 0, 20, 10);
    expect(iou(a, a), closeTo(1, 1e-12));
    expect(iou(a, b), 0);
    expect(iou(a, c), 0);
  });
}
