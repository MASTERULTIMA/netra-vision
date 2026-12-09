import 'dart:typed_data';
import 'dart:ui' as ui;

import 'detection_types.dart';

/// A decoded, upright image plus the EXIF orientation found in the file.
class DecodedImage {
  const DecodedImage(this.image, this.exifOrientation);

  final RgbImage image;

  /// EXIF orientation tag (1..8) of the encoded file, or null if absent.
  /// Reported for diagnostics; [image] is already upright.
  final int? exifOrientation;
}

/// Turns encoded image bytes into upright RGB pixels.
abstract class ImageDecoder {
  /// Throws [DetectorFailure] with [DetectorFailure.badInput] when the bytes
  /// cannot be decoded.
  Future<DecodedImage> decode(Uint8List bytes);
}

/// Decoder backed by the Flutter engine (`dart:ui`).
///
/// The engine applies the EXIF orientation while decoding. This was checked
/// with `test/fixtures/images/exif_orientation_6.jpg` on the Flutter 3.44.1
/// host test engine (see `test/image_decoding_test.dart`); it still has to
/// be confirmed with photos from the phone camera.
class FlutterImageDecoder implements ImageDecoder {
  const FlutterImageDecoder({this.maxPixels = 4096 * 4096});

  /// Larger images are rejected to bound memory use.
  final int maxPixels;

  @override
  Future<DecodedImage> decode(Uint8List bytes) async {
    if (bytes.isEmpty) {
      throw const DetectorFailure(DetectorFailure.badInput, 'empty image');
    }
    ui.Codec? codec;
    ui.Image? image;
    try {
      codec = await ui.instantiateImageCodec(bytes);
      final frame = await codec.getNextFrame();
      image = frame.image;
      final width = image.width;
      final height = image.height;
      if (width * height > maxPixels) {
        throw DetectorFailure(
          DetectorFailure.badInput,
          'image too large: ${width}x$height',
        );
      }
      final data = await image.toByteData(format: ui.ImageByteFormat.rawRgba);
      if (data == null) {
        throw const DetectorFailure(DetectorFailure.badInput, 'no pixel data');
      }
      final rgba = data.buffer.asUint8List(
        data.offsetInBytes,
        data.lengthInBytes,
      );
      final rgb = Uint8List(width * height * 3);
      for (var i = 0, j = 0; i < rgb.length; i += 3, j += 4) {
        rgb[i] = rgba[j];
        rgb[i + 1] = rgba[j + 1];
        rgb[i + 2] = rgba[j + 2];
      }
      return DecodedImage(
        RgbImage(width, height, rgb),
        readExifOrientation(bytes),
      );
    } on DetectorFailure {
      rethrow;
    } catch (e) {
      throw DetectorFailure(DetectorFailure.badInput, 'decode failed: $e');
    } finally {
      image?.dispose();
      codec?.dispose();
    }
  }
}

/// Reads the EXIF orientation tag (0x0112) from a JPEG, or returns null if
/// the file is not a JPEG or carries no orientation.
int? readExifOrientation(Uint8List jpeg) {
  if (jpeg.length < 4 || jpeg[0] != 0xFF || jpeg[1] != 0xD8) {
    return null;
  }
  var pos = 2;
  while (pos + 4 <= jpeg.length) {
    if (jpeg[pos] != 0xFF) {
      return null;
    }
    final marker = jpeg[pos + 1];
    if (marker == 0xDA || marker == 0xD9) {
      return null; // image data starts; no APP1 seen
    }
    final segmentLength = (jpeg[pos + 2] << 8) | jpeg[pos + 3];
    final start = pos + 4;
    final end = pos + 2 + segmentLength;
    if (segmentLength < 2 || end > jpeg.length) {
      return null;
    }
    if (marker == 0xE1 &&
        end - start >= 14 &&
        jpeg[start] == 0x45 && // E
        jpeg[start + 1] == 0x78 && // x
        jpeg[start + 2] == 0x69 && // i
        jpeg[start + 3] == 0x66 && // f
        jpeg[start + 4] == 0 &&
        jpeg[start + 5] == 0) {
      return _orientationFromTiff(jpeg, start + 6, end);
    }
    pos = end;
  }
  return null;
}

int? _orientationFromTiff(Uint8List b, int tiff, int end) {
  if (tiff + 8 > end) {
    return null;
  }
  final little = b[tiff] == 0x49 && b[tiff + 1] == 0x49;
  final big = b[tiff] == 0x4D && b[tiff + 1] == 0x4D;
  if (!little && !big) {
    return null;
  }
  int u16(int p) => little ? b[p] | (b[p + 1] << 8) : (b[p] << 8) | b[p + 1];
  int u32(int p) => little
      ? b[p] | (b[p + 1] << 8) | (b[p + 2] << 16) | (b[p + 3] << 24)
      : (b[p] << 24) | (b[p + 1] << 16) | (b[p + 2] << 8) | b[p + 3];
  final ifd = tiff + u32(tiff + 4);
  if (ifd + 2 > end) {
    return null;
  }
  final count = u16(ifd);
  for (var i = 0; i < count; i++) {
    final entry = ifd + 2 + i * 12;
    if (entry + 12 > end) {
      return null;
    }
    if (u16(entry) == 0x0112) {
      final value = u16(entry + 8);
      return value >= 1 && value <= 8 ? value : null;
    }
  }
  return null;
}
