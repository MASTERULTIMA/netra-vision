import 'dart:typed_data';

import 'package:flutter/widgets.dart';

import '../models/camera_status.dart';

typedef CameraFailureListener = void Function(CameraFailure failure);

/// Camera access used by the screen.
///
/// Keeping this free of plugin types lets the permission, error and lifecycle
/// handling be tested with a fake camera.
abstract class CameraService {
  /// Opens the camera. Throws [CameraFailure] when it cannot be opened,
  /// including when the user denies the camera permission.
  Future<void> initialize();

  /// Live preview. Only meaningful after [initialize] has completed.
  Widget buildPreview();

  /// Takes one still photo and returns its encoded bytes (JPEG). The photo is
  /// kept in memory only: any temporary file is deleted before returning.
  /// Throws [CameraFailure] when the camera is not open or capture fails.
  Future<Uint8List> capture();

  /// Closes the camera. Safe to call repeatedly and when nothing is open.
  Future<void> release();

  /// Registers a listener for failures that happen after [initialize]
  /// succeeded. Pass null to remove it.
  void setErrorListener(CameraFailureListener? listener);

  /// Null for the real camera. Otherwise a short statement, shown and spoken
  /// with every result, that the input is not the live camera.
  String? get inputDisclosure;
}

/// One YUV 4:2:0 camera frame as delivered by the image stream, plus the
/// clockwise rotation that makes it upright.
class YuvFrame {
  const YuvFrame({
    required this.width,
    required this.height,
    required this.y,
    required this.u,
    required this.v,
    required this.yRowStride,
    required this.uvRowStride,
    required this.uvPixelStride,
    required this.rotationDegrees,
  });

  final int width;
  final int height;
  final Uint8List y;
  final Uint8List u;
  final Uint8List v;
  final int yRowStride;
  final int uvRowStride;
  final int uvPixelStride;

  /// 0, 90, 180 or 270.
  final int rotationDegrees;
}

/// Optional capability: a continuous stream of frames without taking photos.
/// Frames are held in memory only.
abstract class FrameStreamCamera {
  /// Starts delivering frames. Throws [CameraFailure] when unsupported.
  Future<void> startFrames(void Function(YuvFrame frame) onFrame);

  /// Stops the stream. Safe to call when no stream is running.
  Future<void> stopFrames();
}
