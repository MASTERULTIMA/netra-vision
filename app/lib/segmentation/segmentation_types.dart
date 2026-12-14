import 'dart:typed_data';

/// ENGINEERING PROTOTYPE (debug/profile builds only). Walkable-surface
/// segmentation types, kept separate from the YOLO object detector.
///
/// Nothing in this library is spoken or turned into walking guidance. A
/// prediction, a confidence value or an empty result is never a sign that a
/// path is clear.

/// Values of a [SegClassMap]. The same values are used by the offline replay
/// pack (`assets/nav_demo/maps/*.png`) and by the on-device LiteRT backend.
abstract final class SegValue {
  static const int walkable = 0;
  static const int notWalkable = 1;
  static const int edgeDropoff = 2;

  /// Highest class probability below the display threshold.
  static const int notJudged = 254;

  /// Pixel the model did not see.
  static const int notCovered = 255;
}

/// Where a [SegmentationResult] came from. The demo screen always shows it.
enum SegSource {
  /// Computed earlier, off the device, and played back.
  replay,

  /// Computed now by the LiteRT interpreter on this device.
  live,
}

/// Per-pixel class map at model resolution.
class SegClassMap {
  SegClassMap(this.width, this.height, this.values) {
    if (width <= 0 || height <= 0 || values.length != width * height) {
      throw ArgumentError(
        'class map ${width}x$height needs ${width * height} values, '
        'got ${values.length}',
      );
    }
  }

  final int width;
  final int height;
  final Uint8List values;

  /// Share of equal pixels with [other] (same size required).
  double agreementWith(SegClassMap other) {
    if (other.width != width || other.height != height) {
      throw ArgumentError('class maps differ in size');
    }
    var same = 0;
    for (var i = 0; i < values.length; i++) {
      if (values[i] == other.values[i]) same++;
    }
    return same / values.length;
  }
}

/// Shares of one near-field zone. They add up to 1.
class ZoneShares {
  const ZoneShares({
    required this.walkable,
    required this.notWalkable,
    required this.edgeDropoff,
    required this.notJudged,
    required this.notCovered,
  });

  factory ZoneShares.fromJson(Map<String, dynamic> j) => ZoneShares(
    walkable: (j['walkable_surface'] as num).toDouble(),
    notWalkable: (j['not_walkable'] as num).toDouble(),
    edgeDropoff: (j['edge_dropoff'] as num).toDouble(),
    notJudged: (j['not_judged'] as num).toDouble(),
    notCovered: (j['not_covered'] as num).toDouble(),
  );

  final double walkable;
  final double notWalkable;
  final double edgeDropoff;
  final double notJudged;
  final double notCovered;
}

/// The three near-field zones: lower third of the photo, split into left,
/// centre and right thirds (same rule as the replay pack and the prototype).
class NearZones {
  const NearZones(this.left, this.centre, this.right);

  final ZoneShares left;
  final ZoneShares centre;
  final ZoneShares right;

  static NearZones of(SegClassMap m) {
    final r0 = (2 * m.height / 3).round();
    final third = m.width ~/ 3;
    ZoneShares zone(int c0, int c1) {
      final counts = List<int>.filled(5, 0);
      for (var y = r0; y < m.height; y++) {
        for (var x = c0; x < c1; x++) {
          final v = m.values[y * m.width + x];
          switch (v) {
            case SegValue.walkable:
              counts[0]++;
            case SegValue.notWalkable:
              counts[1]++;
            case SegValue.edgeDropoff:
              counts[2]++;
            case SegValue.notJudged:
              counts[3]++;
            default:
              counts[4]++;
          }
        }
      }
      final n = (m.height - r0) * (c1 - c0);
      return ZoneShares(
        walkable: counts[0] / n,
        notWalkable: counts[1] / n,
        edgeDropoff: counts[2] / n,
        notJudged: counts[3] / n,
        notCovered: counts[4] / n,
      );
    }

    // Same column split as the prototype: w // 3 and 2 * w // 3.
    final twoThirds = (2 * m.width) ~/ 3;
    return NearZones(
      zone(0, third),
      zone(third, twoThirds),
      zone(twoThirds, m.width),
    );
  }
}

/// One segmentation result, from either source.
class SegmentationResult {
  const SegmentationResult({
    required this.map,
    required this.zones,
    required this.modelId,
    required this.modelSha256,
    required this.source,
    this.inferenceMs,
  });

  final SegClassMap map;
  final NearZones zones;
  final String modelId;
  final String modelSha256;
  final SegSource source;

  /// Model time on this device (live only).
  final double? inferenceMs;
}
