import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import '../models/camera_status.dart';
import 'camera_service.dart';

/// [CameraService] backed by the Flutter camera plugin.
class PluginCameraService implements CameraService, FrameStreamCamera {
  @override
  String? get inputDisclosure => null;

  CameraController? _controller;
  CameraFailureListener? _errorListener;
  bool _errorReported = false;

  @override
  Future<void> initialize() async {
    await release();
    _errorReported = false;

    try {
      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        throw const CameraFailure(
          CameraFailure.noCamera,
          'The device reported no cameras.',
        );
      }

      final camera = cameras.firstWhere(
        (candidate) => candidate.lensDirection == CameraLensDirection.back,
        orElse: () => cameras.first,
      );

      final controller = CameraController(
        camera,
        ResolutionPreset.medium,
        enableAudio: false,
      );
      _controller = controller;

      await controller.initialize();
      controller.addListener(_onControllerChanged);
    } on CameraFailure {
      await release();
      rethrow;
    } on CameraException catch (error) {
      await release();
      throw CameraFailure(error.code, error.description);
    } catch (error) {
      await release();
      throw CameraFailure(CameraFailure.unknown, error.toString());
    }
  }

  @override
  Widget buildPreview() {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) {
      return const SizedBox.shrink();
    }
    return CameraPreview(controller);
  }

  @override
  Future<Uint8List> capture() async {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) {
      throw const CameraFailure(
        CameraFailure.runtimeError,
        'The camera is not open.',
      );
    }
    if (controller.value.isTakingPicture) {
      throw const CameraFailure(
        CameraFailure.runtimeError,
        'A photo is already being taken.',
      );
    }
    XFile? file;
    try {
      file = await controller.takePicture();
      return await file.readAsBytes();
    } on CameraException catch (error) {
      throw CameraFailure(error.code, error.description);
    } catch (error) {
      throw CameraFailure(CameraFailure.runtimeError, error.toString());
    } finally {
      // The plugin writes the photo to a temporary file. It is not kept.
      final path = file?.path;
      if (path != null && path.isNotEmpty) {
        try {
          await File(path).delete();
        } catch (_) {
          // Already gone or not deletable; the OS clears the cache folder.
        }
      }
    }
  }

  @override
  Future<void> startFrames(void Function(YuvFrame frame) onFrame) async {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) {
      throw const CameraFailure(
        CameraFailure.runtimeError,
        'The camera is not open.',
      );
    }
    final sensor = controller.description.sensorOrientation;
    try {
      await controller.startImageStream((CameraImage image) {
        if (image.format.group != ImageFormatGroup.yuv420 ||
            image.planes.length < 3) {
          return;
        }
        final device = switch (controller.value.deviceOrientation) {
          DeviceOrientation.portraitUp => 0,
          DeviceOrientation.landscapeLeft => 90,
          DeviceOrientation.portraitDown => 180,
          DeviceOrientation.landscapeRight => 270,
        };
        final p = image.planes;
        onFrame(
          YuvFrame(
            width: image.width,
            height: image.height,
            y: p[0].bytes,
            u: p[1].bytes,
            v: p[2].bytes,
            yRowStride: p[0].bytesPerRow,
            uvRowStride: p[1].bytesPerRow,
            uvPixelStride: p[1].bytesPerPixel ?? 1,
            rotationDegrees: (sensor - device + 360) % 360,
          ),
        );
      });
    } on CameraException catch (error) {
      throw CameraFailure(error.code, error.description);
    }
  }

  @override
  Future<void> stopFrames() async {
    final controller = _controller;
    if (controller == null || !controller.value.isStreamingImages) return;
    try {
      await controller.stopImageStream();
    } catch (_) {
      // Stopping is best effort.
    }
  }

  @override
  Future<void> release() async {
    final controller = _controller;
    _controller = null;
    if (controller == null) {
      return;
    }
    controller.removeListener(_onControllerChanged);
    try {
      await controller.dispose();
    } catch (_) {
      // The camera is being abandoned; a failing dispose changes nothing.
    }
  }

  @override
  void setErrorListener(CameraFailureListener? listener) {
    _errorListener = listener;
  }

  void _onControllerChanged() {
    final controller = _controller;
    if (controller == null || _errorReported || !controller.value.hasError) {
      return;
    }
    _errorReported = true;
    final failure = CameraFailure(
      CameraFailure.runtimeError,
      controller.value.errorDescription,
    );
    // Reported after the controller has finished notifying, because the
    // listener is expected to release the camera.
    scheduleMicrotask(() => _errorListener?.call(failure));
  }
}
