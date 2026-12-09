import 'dart:async';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:flutter_litert/flutter_litert.dart';

import 'detection_types.dart';
import 'inference_backend.dart';
import 'model_descriptor.dart';
import 'preprocess.dart';

/// [InferenceBackend] running an exported `.tflite` model with the LiteRT
/// interpreter from `flutter_litert`, on the CPU, fully on-device.
///
/// [load] checks the model's tensors against the descriptor (one float32
/// input of the declared layout and size, one float32 output of
/// `1 x (4 + nc) x anchors`) and fails instead of guessing when they differ.
/// No GPU or NPU delegate is used, so results do not depend on vendor
/// drivers.
class LiteRtBackend implements InferenceBackend {
  LiteRtBackend({this.threads = 2, this.runInBackgroundIsolate = true});

  /// CPU threads given to the interpreter.
  final int threads;

  /// Runs `invoke()` in a short-lived background isolate so a scan does not
  /// block the UI thread. The interpreter itself is created once.
  final bool runInBackgroundIsolate;

  Interpreter? _interpreter;
  int _inputLength = 0;
  int _outputLength = 0;
  Future<void>? _busy;

  /// Input shape reported by the loaded model, for diagnostics.
  List<int> inputShape = const <int>[];

  /// Output shape reported by the loaded model, for diagnostics.
  List<int> outputShape = const <int>[];

  @override
  String get name => 'litert-cpu';

  @override
  bool get isAvailable => true;

  @override
  Future<void> load(Uint8List modelBytes, ModelDescriptor descriptor) async {
    await close();
    Interpreter interpreter;
    try {
      final options = InterpreterOptions()..threads = threads;
      interpreter = Interpreter.fromBuffer(modelBytes, options: options);
    } catch (e) {
      throw DetectorFailure(DetectorFailure.loadFailed, 'LiteRT: $e');
    }
    try {
      final inputs = interpreter.getInputTensors();
      final outputs = interpreter.getOutputTensors();
      if (inputs.length != 1 || outputs.length != 1) {
        throw DetectorFailure(
          DetectorFailure.loadFailed,
          'expected 1 input and 1 output tensor, got '
          '${inputs.length} and ${outputs.length}',
        );
      }
      final input = inputs.single;
      final output = outputs.single;
      final size = descriptor.inputSize;
      final expectedInput = descriptor.inputLayout == TensorLayout.nchw
          ? <int>[1, 3, size, size]
          : <int>[1, size, size, 3];
      if (input.type != TensorType.float32 ||
          !_sameShape(input.shape, expectedInput)) {
        throw DetectorFailure(
          DetectorFailure.loadFailed,
          'model input ${input.type.name} ${input.shape} does not match '
          'descriptor float32 $expectedInput',
        );
      }
      final channels = 4 + descriptor.classNames.length;
      final outShape = output.shape;
      if (output.type != TensorType.float32 ||
          outShape.length != 3 ||
          outShape[0] != 1 ||
          outShape[1] != channels ||
          outShape[2] <= 0) {
        throw DetectorFailure(
          DetectorFailure.loadFailed,
          'model output ${output.type.name} $outShape does not match '
          'descriptor float32 [1, $channels, anchors]',
        );
      }
      inputShape = List<int>.unmodifiable(input.shape);
      outputShape = List<int>.unmodifiable(outShape);
      _inputLength = input.numElements();
      _outputLength = output.numElements();
      _interpreter = interpreter;
    } catch (e) {
      interpreter.close();
      if (e is DetectorFailure) rethrow;
      throw DetectorFailure(DetectorFailure.loadFailed, 'LiteRT: $e');
    }
  }

  @override
  Future<Float32List> run(Float32List input) async {
    // One inference at a time: the interpreter's tensors are shared.
    while (_busy != null) {
      await _busy;
    }
    final done = Completer<void>();
    _busy = done.future;
    try {
      return await _runNow(input);
    } finally {
      _busy = null;
      done.complete();
    }
  }

  Future<Float32List> _runNow(Float32List input) async {
    final interpreter = _interpreter;
    if (interpreter == null) {
      throw const DetectorFailure(
        DetectorFailure.notReady,
        'LiteRT model not loaded',
      );
    }
    if (input.length != _inputLength) {
      throw DetectorFailure(
        DetectorFailure.badInput,
        'input has ${input.length} values, model expects $_inputLength',
      );
    }
    if (!runInBackgroundIsolate) {
      return _invoke(interpreter, input);
    }
    final address = interpreter.address;
    return Isolate.run(
      () => _invoke(Interpreter.fromAddress(address), input),
      debugName: 'netra-litert',
    );
  }

  @override
  Future<void> close() async {
    final interpreter = _interpreter;
    _interpreter = null;
    if (interpreter == null) return;
    while (_busy != null) {
      await _busy;
    }
    interpreter.close();
  }

  /// Number of output values, for tests.
  int get outputLength => _outputLength;
}

Float32List _invoke(Interpreter interpreter, Float32List input) {
  interpreter.getInputTensor(0).asFloat32View().setAll(0, input);
  interpreter.invoke();
  return Float32List.fromList(interpreter.getOutputTensor(0).asFloat32View());
}

bool _sameShape(List<int> a, List<int> b) {
  if (a.length != b.length) return false;
  for (var i = 0; i < a.length; i++) {
    if (a[i] != b[i]) return false;
  }
  return true;
}
