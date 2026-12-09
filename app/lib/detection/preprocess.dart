import 'dart:math' as math;
import 'dart:typed_data';

import 'detection_types.dart';

/// Python's built-in `round`: halves go to the nearest even integer.
/// Ultralytics uses it for the letterbox size and padding, so it is copied
/// exactly to keep box coordinates identical.
int pythonRound(double value) {
  final floor = value.floorToDouble();
  final fraction = value - floor;
  final base = floor.toInt();
  if (fraction > 0.5) {
    return base + 1;
  }
  if (fraction < 0.5) {
    return base;
  }
  return base.isEven ? base : base + 1;
}

/// Square letterbox used by Ultralytics for a fixed-size export
/// (`LetterBox(new_shape=size, auto=False, scaleup=True, center=True)`):
/// scale the image to fit, keep its aspect ratio, pad the rest with grey.
class LetterboxTransform {
  const LetterboxTransform._({
    required this.sourceWidth,
    required this.sourceHeight,
    required this.size,
    required this.ratio,
    required this.resizedWidth,
    required this.resizedHeight,
    required this.padLeft,
    required this.padTop,
  });

  factory LetterboxTransform.compute(
    int sourceWidth,
    int sourceHeight,
    int size,
  ) {
    if (sourceWidth <= 0 || sourceHeight <= 0 || size <= 0) {
      throw ArgumentError('Sizes must be positive');
    }
    final ratio = math.min(size / sourceHeight, size / sourceWidth);
    final resizedWidth = pythonRound(sourceWidth * ratio);
    final resizedHeight = pythonRound(sourceHeight * ratio);
    final padLeft = pythonRound((size - resizedWidth) / 2 - 0.1);
    final padTop = pythonRound((size - resizedHeight) / 2 - 0.1);
    return LetterboxTransform._(
      sourceWidth: sourceWidth,
      sourceHeight: sourceHeight,
      size: size,
      ratio: ratio,
      resizedWidth: resizedWidth,
      resizedHeight: resizedHeight,
      padLeft: padLeft,
      padTop: padTop,
    );
  }

  final int sourceWidth;
  final int sourceHeight;
  final int size;
  final double ratio;
  final int resizedWidth;
  final int resizedHeight;
  final int padLeft;
  final int padTop;

  /// Grey value Ultralytics uses for padding.
  static const int padValue = 114;

  /// Maps a box from model-input pixels back to source-image pixels and
  /// clips it to the image, as Ultralytics `scale_boxes` does.
  List<double> restoreBox(double x1, double y1, double x2, double y2) {
    final gainX = resizedWidth / sourceWidth;
    final gainY = resizedHeight / sourceHeight;
    double clampX(double v) => v.clamp(0, sourceWidth).toDouble();
    double clampY(double v) => v.clamp(0, sourceHeight).toDouble();
    return <double>[
      clampX((x1 - padLeft) / gainX),
      clampY((y1 - padTop) / gainY),
      clampX((x2 - padLeft) / gainX),
      clampY((y2 - padTop) / gainY),
    ];
  }
}

/// Rotates [image] clockwise by 0, 90, 180 or 270 degrees.
RgbImage rotateClockwise(RgbImage image, int degrees) {
  final turns = ((degrees % 360) + 360) % 360;
  if (turns % 90 != 0) {
    throw ArgumentError('Rotation must be a multiple of 90 degrees: $degrees');
  }
  if (turns == 0) {
    return image;
  }
  final w = image.width;
  final h = image.height;
  final src = image.pixels;
  final outW = turns == 180 ? w : h;
  final outH = turns == 180 ? h : w;
  final out = Uint8List(outW * outH * 3);
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      int nx;
      int ny;
      switch (turns) {
        case 90:
          nx = h - 1 - y;
          ny = x;
          break;
        case 180:
          nx = w - 1 - x;
          ny = h - 1 - y;
          break;
        default: // 270
          nx = y;
          ny = w - 1 - x;
      }
      final s = (y * w + x) * 3;
      final d = (ny * outW + nx) * 3;
      out[d] = src[s];
      out[d + 1] = src[s + 1];
      out[d + 2] = src[s + 2];
    }
  }
  return RgbImage(outW, outH, out);
}

/// Bilinear resize with the same sampling grid as OpenCV `INTER_LINEAR`
/// (pixel centres aligned, edges clamped). Rounds to 8 bits like OpenCV;
/// OpenCV's fixed-point arithmetic can differ by one grey level.
RgbImage resizeBilinear(RgbImage image, int width, int height) {
  if (width == image.width && height == image.height) {
    return image;
  }
  final srcW = image.width;
  final srcH = image.height;
  final src = image.pixels;
  final out = Uint8List(width * height * 3);
  final scaleX = srcW / width;
  final scaleY = srcH / height;

  final x0s = Int32List(width);
  final x1s = Int32List(width);
  final fxs = Float64List(width);
  for (var dx = 0; dx < width; dx++) {
    var sx = (dx + 0.5) * scaleX - 0.5;
    var x0 = sx.floor();
    var fx = sx - x0;
    if (x0 < 0) {
      x0 = 0;
      fx = 0;
    }
    if (x0 >= srcW - 1) {
      x0 = srcW - 1;
      fx = 0;
    }
    x0s[dx] = x0;
    x1s[dx] = math.min(x0 + 1, srcW - 1);
    fxs[dx] = fx;
  }

  for (var dy = 0; dy < height; dy++) {
    var sy = (dy + 0.5) * scaleY - 0.5;
    var y0 = sy.floor();
    var fy = sy - y0;
    if (y0 < 0) {
      y0 = 0;
      fy = 0;
    }
    if (y0 >= srcH - 1) {
      y0 = srcH - 1;
      fy = 0;
    }
    final y1 = math.min(y0 + 1, srcH - 1);
    final row0 = y0 * srcW;
    final row1 = y1 * srcW;
    for (var dx = 0; dx < width; dx++) {
      final fx = fxs[dx];
      final a = (row0 + x0s[dx]) * 3;
      final b = (row0 + x1s[dx]) * 3;
      final c = (row1 + x0s[dx]) * 3;
      final d = (row1 + x1s[dx]) * 3;
      final o = (dy * width + dx) * 3;
      for (var ch = 0; ch < 3; ch++) {
        final top = src[a + ch] + (src[b + ch] - src[a + ch]) * fx;
        final bottom = src[c + ch] + (src[d + ch] - src[c + ch]) * fx;
        final v = top + (bottom - top) * fy;
        out[o + ch] = v.round().clamp(0, 255);
      }
    }
  }
  return RgbImage(width, height, out);
}

/// Memory layout of the model input tensor.
enum TensorLayout {
  /// `1 x size x size x 3` (channels last).
  nhwc,

  /// `1 x 3 x size x size` (channels first), as traced from PyTorch.
  nchw,
}

/// Converts a `size x size x 3` HWC tensor to `3 x size x size` CHW.
Float32List hwcToChw(Float32List hwc, int size) {
  final plane = size * size;
  if (hwc.length != plane * 3) {
    throw ArgumentError('Expected ${plane * 3} values, got ${hwc.length}');
  }
  final chw = Float32List(plane * 3);
  for (var i = 0; i < plane; i++) {
    chw[i] = hwc[i * 3];
    chw[plane + i] = hwc[i * 3 + 1];
    chw[2 * plane + i] = hwc[i * 3 + 2];
  }
  return chw;
}

/// Model input made from one upright image.
class PreparedInput {
  const PreparedInput(this.tensor, this.letterbox);

  /// `size x size x 3` floats, RGB, 0..1, row-major (NHWC without batch).
  final Float32List tensor;
  final LetterboxTransform letterbox;
}

/// Letterboxes [image] to a square of [size] and converts it to a float
/// tensor in HWC order with values 0..1.
PreparedInput prepareInput(RgbImage image, int size) {
  final lb = LetterboxTransform.compute(image.width, image.height, size);
  final resized = resizeBilinear(image, lb.resizedWidth, lb.resizedHeight);
  final tensor = Float32List(size * size * 3)
    ..fillRange(0, size * size * 3, LetterboxTransform.padValue / 255.0);
  final px = resized.pixels;
  for (var y = 0; y < lb.resizedHeight; y++) {
    final ty = y + lb.padTop;
    if (ty < 0 || ty >= size) {
      continue;
    }
    for (var x = 0; x < lb.resizedWidth; x++) {
      final tx = x + lb.padLeft;
      if (tx < 0 || tx >= size) {
        continue;
      }
      final s = (y * lb.resizedWidth + x) * 3;
      final d = (ty * size + tx) * 3;
      tensor[d] = px[s] / 255.0;
      tensor[d + 1] = px[s + 1] / 255.0;
      tensor[d + 2] = px[s + 2] / 255.0;
    }
  }
  return PreparedInput(tensor, lb);
}
