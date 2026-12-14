import 'dart:math' as math;
import 'dart:typed_data';

import '../detection/detection_types.dart';
import '../services/camera_service.dart';
import 'segmentation_types.dart';

/// Area-averaging resize, the same sampling as OpenCV `INTER_AREA` when
/// shrinking: each output pixel is the area-weighted mean of the input pixels
/// its footprint covers. Rounds to 8 bits; OpenCV's fixed-point path can
/// differ by one grey level.
RgbImage resizeArea(RgbImage src, int width, int height) {
  if (width > src.width || height > src.height) {
    throw ArgumentError('resizeArea only shrinks');
  }
  final wx = _weights(src.width, width);
  final wy = _weights(src.height, height);
  final tmp = Float64List(src.height * width * 3); // horizontal pass
  for (var y = 0; y < src.height; y++) {
    final row = y * src.width * 3;
    for (var x = 0; x < width; x++) {
      var r = 0.0, g = 0.0, b = 0.0;
      for (final (i, w) in wx[x]) {
        final o = row + i * 3;
        r += src.pixels[o] * w;
        g += src.pixels[o + 1] * w;
        b += src.pixels[o + 2] * w;
      }
      final t = (y * width + x) * 3;
      tmp[t] = r;
      tmp[t + 1] = g;
      tmp[t + 2] = b;
    }
  }
  final out = Uint8List(width * height * 3);
  for (var y = 0; y < height; y++) {
    for (var x = 0; x < width; x++) {
      var r = 0.0, g = 0.0, b = 0.0;
      for (final (i, w) in wy[y]) {
        final t = (i * width + x) * 3;
        r += tmp[t] * w;
        g += tmp[t + 1] * w;
        b += tmp[t + 2] * w;
      }
      final o = (y * width + x) * 3;
      out[o] = r.round().clamp(0, 255);
      out[o + 1] = g.round().clamp(0, 255);
      out[o + 2] = b.round().clamp(0, 255);
    }
  }
  return RgbImage(width, height, out);
}

List<List<(int, double)>> _weights(int n, int m) {
  final scale = n / m;
  return List.generate(m, (d) {
    final s0 = d * scale;
    final s1 = s0 + scale;
    final ws = <(int, double)>[];
    for (var i = s0.floor(); i < math.min(n, s1.ceil()); i++) {
      final a = math.max(s0, i.toDouble());
      final b = math.min(s1, i + 1.0);
      if (b > a) ws.add((i, (b - a) / scale));
    }
    return ws;
  });
}

/// RGB uint8 image at model size -> NCHW float32 0..1. No mean/std here: the
/// exported graph normalises (descriptor `in_graph_imagenet`).
Float32List toNchwUnit(RgbImage img) {
  final hw = img.width * img.height;
  final out = Float32List(3 * hw);
  for (var p = 0; p < hw; p++) {
    out[p] = img.pixels[p * 3] / 255.0;
    out[hw + p] = img.pixels[p * 3 + 1] / 255.0;
    out[2 * hw + p] = img.pixels[p * 3 + 2] / 255.0;
  }
  return out;
}

/// Logits `1 x C x H x W` -> class map. A pixel whose highest softmax
/// probability is below [confMin] becomes [SegValue.notJudged]. Ties keep the
/// first class, like `argmax` in PyTorch and NumPy.
SegClassMap logitsToMap(
  Float32List logits,
  int classes,
  int width,
  int height, {
  required double confMin,
}) {
  final hw = width * height;
  if (logits.length != classes * hw) {
    throw ArgumentError('logits length ${logits.length} != $classes x $hw');
  }
  final out = Uint8List(hw);
  for (var p = 0; p < hw; p++) {
    var best = 0;
    var bestV = logits[p];
    for (var c = 1; c < classes; c++) {
      final v = logits[c * hw + p];
      if (v > bestV) {
        bestV = v;
        best = c;
      }
    }
    var sum = 0.0;
    for (var c = 0; c < classes; c++) {
      sum += math.exp(logits[c * hw + p] - bestV);
    }
    out[p] = (1.0 / sum) < confMin ? SegValue.notJudged : best;
  }
  return SegClassMap(width, height, out);
}

/// Crops an upright frame to the model's 2:3 portrait shape the same way the
/// replay photos were made: a frame taller than 2:3 keeps its bottom rows
/// (the ground near the walker); a wider frame keeps its centre columns.
RgbImage cropToPortrait2x3(RgbImage src) {
  final w = src.width;
  final h = src.height;
  if (h * 2 == w * 3) return src;
  int x0 = 0, y0 = 0, cw = w, ch = h;
  if (h * 2 > w * 3) {
    ch = (w * 3) ~/ 2;
    cw = (ch * 2) ~/ 3;
    y0 = h - ch;
  } else {
    cw = (h * 2) ~/ 3;
    ch = (cw * 3) ~/ 2;
    x0 = (w - cw) ~/ 2;
    y0 = h - ch;
  }
  final out = Uint8List(cw * ch * 3);
  for (var y = 0; y < ch; y++) {
    final s = ((y0 + y) * w + x0) * 3;
    out.setRange(y * cw * 3, (y + 1) * cw * 3, src.pixels, s);
  }
  return RgbImage(cw, ch, out);
}

/// Converts a YUV 4:2:0 camera frame to upright RGB (full-range BT.601, the
/// JPEG convention used by the camera's photos) and applies the clockwise
/// rotation in [YuvFrame.rotationDegrees].
RgbImage yuvToUprightRgb(YuvFrame f) {
  final sw = f.width, sh = f.height;
  final rot = f.rotationDegrees % 360;
  final swap = rot == 90 || rot == 270;
  final ow = swap ? sh : sw;
  final oh = swap ? sw : sh;
  final out = Uint8List(ow * oh * 3);
  int clamp(double v) => v < 0 ? 0 : (v > 255 ? 255 : v.round());
  for (var sy = 0; sy < sh; sy++) {
    final yRow = sy * f.yRowStride;
    final uvRow = (sy >> 1) * f.uvRowStride;
    for (var sx = 0; sx < sw; sx++) {
      final yy = f.y[yRow + sx].toDouble();
      final uvi = uvRow + (sx >> 1) * f.uvPixelStride;
      final u = f.u[uvi] - 128.0;
      final v = f.v[uvi] - 128.0;
      int ox, oy;
      switch (rot) {
        case 90:
          ox = sh - 1 - sy;
          oy = sx;
        case 180:
          ox = sw - 1 - sx;
          oy = sh - 1 - sy;
        case 270:
          ox = sy;
          oy = sw - 1 - sx;
        default:
          ox = sx;
          oy = sy;
      }
      final o = (oy * ow + ox) * 3;
      out[o] = clamp(yy + 1.402 * v);
      out[o + 1] = clamp(yy - 0.344136 * u - 0.714136 * v);
      out[o + 2] = clamp(yy + 1.772 * u);
    }
  }
  return RgbImage(ow, oh, out);
}
