import 'package:flutter_test/flutter_test.dart';
import 'package:netra_vision/detection/detection_types.dart';
import 'package:netra_vision/detection/spatial.dart';

NormalizedBox boxCenteredAt(double x, {double halfWidth = 0.05}) =>
    NormalizedBox(x - halfWidth, 0.2, x + halfWidth, 0.6);

void main() {
  group('normalised boxes', () {
    test('pixels are divided by the image size', () {
      final box = NormalizedBox.fromPixels(
        64,
        48,
        320,
        240,
        width: 640,
        height: 480,
      );
      expect(box.left, closeTo(0.1, 1e-12));
      expect(box.top, closeTo(0.1, 1e-12));
      expect(box.right, closeTo(0.5, 1e-12));
      expect(box.bottom, closeTo(0.5, 1e-12));
      expect(box.centerX, closeTo(0.3, 1e-12));
      expect(box.area, closeTo(0.16, 1e-12));
    });

    test('boxes outside the image are clamped', () {
      final box = NormalizedBox.fromPixels(
        -20,
        -5,
        700,
        500,
        width: 640,
        height: 480,
      );
      expect(box.left, 0);
      expect(box.top, 0);
      expect(box.right, 1);
      expect(box.bottom, 1);
    });

    test('swapped corners are ordered', () {
      final box = NormalizedBox.fromPixels(
        300,
        200,
        100,
        50,
        width: 400,
        height: 400,
      );
      expect(box.left, lessThan(box.right));
      expect(box.top, lessThan(box.bottom));
    });

    test('an empty image size is rejected', () {
      expect(
        () => NormalizedBox.fromPixels(0, 0, 1, 1, width: 0, height: 10),
        throwsArgumentError,
      );
    });
  });

  group('left, centre, right', () {
    test('thirds of the image width', () {
      expect(horizontalZoneOf(boxCenteredAt(0.10)), HorizontalZone.left);
      expect(horizontalZoneOf(boxCenteredAt(0.50)), HorizontalZone.center);
      expect(horizontalZoneOf(boxCenteredAt(0.90)), HorizontalZone.right);
    });

    test('a centre exactly on a boundary counts as centre', () {
      expect(horizontalZoneOf(boxCenteredAt(1 / 3)), HorizontalZone.center);
      expect(horizontalZoneOf(boxCenteredAt(2 / 3)), HorizontalZone.center);
      expect(
        horizontalZoneOf(boxCenteredAt(1 / 3 - 1e-6)),
        HorizontalZone.left,
      );
      expect(
        horizontalZoneOf(boxCenteredAt(2 / 3 + 1e-6)),
        HorizontalZone.right,
      );
    });

    test('a wide box is placed by its centre, not its edges', () {
      const wide = NormalizedBox(0.0, 0.1, 0.9, 0.9); // centre 0.45
      expect(horizontalZoneOf(wide), HorizontalZone.center);
    });

    test('Indonesian phrases', () {
      expect(indonesianZone(HorizontalZone.left), 'di kiri');
      expect(indonesianZone(HorizontalZone.center), 'di tengah');
      expect(indonesianZone(HorizontalZone.right), 'di kanan');
    });
  });
}
