import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';

import '../models/camera_status.dart';
import 'camera_service.dart';

/// Banner shown over the preview whenever the test image replaces the camera.
const String testImageBanner = 'GAMBAR UJI — BUKAN KAMERA LANGSUNG';

/// DEBUG/PROFILE TEST INPUT ONLY. Replaces the camera with one image file on
/// the device, so the full app path after the camera (detector, result card,
/// speech) can be shown with a known picture when no phone camera can see
/// suitable objects. It never opens the camera, and the preview says so in a
/// large banner. `main.dart` ignores it in release builds.
///
/// Results obtained with it are fixture results, not live-camera results.
class TestImageCameraService implements CameraService {
  TestImageCameraService(this.path);

  /// Absolute path of a JPEG or PNG file on the device.
  final String path;

  Uint8List? _bytes;

  @override
  Future<void> initialize() async {
    final file = File(path);
    if (!file.existsSync()) {
      throw CameraFailure(
        CameraFailure.noCamera,
        'Test image not found: $path',
      );
    }
    _bytes = file.readAsBytesSync();
  }

  @override
  Widget buildPreview() {
    final bytes = _bytes;
    return Stack(
      fit: StackFit.expand,
      children: [
        if (bytes != null) Image.memory(bytes, fit: BoxFit.contain),
        // A thin marker on the top edge, so it never covers the middle of
        // the picture.
        Align(
          alignment: Alignment.topCenter,
          child: Container(
            color: Colors.orange.shade800,
            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
            child: const Text(
              testImageBanner,
              textAlign: TextAlign.center,
              style: TextStyle(
                color: Colors.white,
                fontSize: 13,
                fontWeight: FontWeight.bold,
              ),
            ),
          ),
        ),
      ],
    );
  }

  @override
  Future<Uint8List> capture() async {
    final bytes = _bytes;
    if (bytes == null) {
      throw const CameraFailure(
        CameraFailure.runtimeError,
        'Test image not loaded.',
      );
    }
    return Uint8List.fromList(bytes);
  }

  @override
  String? get inputDisclosure => testImageBanner;

  @override
  Future<void> release() async {}

  @override
  void setErrorListener(CameraFailureListener? listener) {}
}
