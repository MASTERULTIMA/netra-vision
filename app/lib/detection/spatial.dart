import 'detection_types.dart';

/// Coarse horizontal position of a box in the camera image.
///
/// This is the only spatial statement the app makes. It is computed from the
/// box centre, splits the image into equal thirds, and says nothing about
/// distance, about whether the object is in the walking path, or about the
/// direction relative to the user's body if the camera is not facing forward.
enum HorizontalZone { left, center, right }

/// Left edge of the centre third, as a fraction of the image width.
const double centerZoneStart = 1 / 3;

/// Right edge of the centre third, as a fraction of the image width.
const double centerZoneEnd = 2 / 3;

/// Zone of [box] from its horizontal centre. A centre exactly on a boundary
/// belongs to the centre zone.
HorizontalZone horizontalZoneOf(NormalizedBox box) {
  final x = box.centerX;
  if (x < centerZoneStart) {
    return HorizontalZone.left;
  }
  if (x > centerZoneEnd) {
    return HorizontalZone.right;
  }
  return HorizontalZone.center;
}

/// Short Indonesian phrase, e.g. "di kiri".
String indonesianZone(HorizontalZone zone) {
  switch (zone) {
    case HorizontalZone.left:
      return 'di kiri';
    case HorizontalZone.center:
      return 'di tengah';
    case HorizontalZone.right:
      return 'di kanan';
  }
}
