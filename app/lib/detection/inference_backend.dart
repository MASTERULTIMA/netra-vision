import 'dart:typed_data';

import 'detection_types.dart';
import 'model_descriptor.dart';

/// On-device runtime that executes an exported model (for example TFLite).
///
/// The YOLO pre- and post-processing lives in Dart and does not depend on
/// the runtime, so a runtime only has to turn an input tensor into the raw
/// output tensor.
abstract class InferenceBackend {
  /// Short name shown in diagnostics, e.g. `none` or `tflite`.
  String get name;

  /// False when this build contains no usable runtime.
  bool get isAvailable;

  /// Loads the exported model. Throws [DetectorFailure] on failure.
  Future<void> load(Uint8List modelBytes, ModelDescriptor descriptor);

  /// Runs the model on a float input (RGB, 0..1) in the layout named by the
  /// descriptor (`1 x size x size x 3` for NHWC, `1 x 3 x size x size` for
  /// NCHW) and returns the `1 x (4 + nc) x anchors` output, channel-major.
  Future<Float32List> run(Float32List input);

  Future<void> close();
}

/// Placeholder used while no inference runtime is part of the app.
///
/// It reports itself as unavailable; it never returns made-up output.
class NoInferenceBackend implements InferenceBackend {
  const NoInferenceBackend();

  @override
  String get name => 'none';

  @override
  bool get isAvailable => false;

  @override
  Future<void> load(Uint8List modelBytes, ModelDescriptor descriptor) {
    throw const DetectorFailure(
      DetectorFailure.runtimeUnavailable,
      'no inference runtime is packaged in this build',
    );
  }

  @override
  Future<Float32List> run(Float32List input) {
    throw const DetectorFailure(
      DetectorFailure.runtimeUnavailable,
      'no inference runtime is packaged in this build',
    );
  }

  @override
  Future<void> close() async {}
}
