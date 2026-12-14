import 'dart:convert';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:flutter_litert/flutter_litert.dart';

import '../detection/detection_types.dart';
import 'seg_preprocess.dart';
import 'segmentation_types.dart';

/// ENGINEERING PROTOTYPE. Walkable-surface segmentation, separate from the
/// YOLO [InferenceBackend]: a different model, tensor contract and output.
abstract class SegmentationBackend {
  String get modelId;
  String get modelSha256;

  /// Loads and checks the model. Throws [SegmentationUnavailable] on any
  /// mismatch instead of guessing.
  Future<void> load();

  /// Segments one upright 2:3 portrait photo (for example 480x720).
  Future<SegmentationResult> segment(RgbImage photo);

  Future<void> close();
}

class SegmentationUnavailable implements Exception {
  const SegmentationUnavailable(this.reason);
  final String reason;
  @override
  String toString() => 'SegmentationUnavailable: $reason';
}

/// Contract of an exported segmentation model (from a JSON descriptor).
class SegModelDescriptor {
  const SegModelDescriptor({
    required this.modelId,
    required this.modelAsset,
    required this.modelSha256,
    required this.inputWidth,
    required this.inputHeight,
    required this.classes,
    required this.confMinDisplay,
  });

  factory SegModelDescriptor.fromJson(Map<String, dynamic> j) {
    final input = j['input'] as Map<String, dynamic>;
    if (input['layout'] != 'NCHW' ||
        input['color'] != 'RGB' ||
        input['range'] != '0..1' ||
        input['normalization'] != 'in_graph_imagenet' ||
        input['resize'] != 'area') {
      throw SegmentationUnavailable('unsupported input contract $input');
    }
    return SegModelDescriptor(
      modelId: j['model_id'] as String,
      modelAsset: j['model_asset'] as String,
      modelSha256: j['model_sha256'] as String,
      inputWidth: input['width'] as int,
      inputHeight: input['height'] as int,
      classes: (j['classes'] as List).cast<String>(),
      confMinDisplay: (j['conf_min_display'] as num).toDouble(),
    );
  }

  final String modelId;
  final String modelAsset;
  final String modelSha256;
  final int inputWidth;
  final int inputHeight;
  final List<String> classes;
  final double confMinDisplay;
}

typedef AssetBytesLoader = Future<Uint8List> Function(String path);

Future<Uint8List> _bundleBytes(String path) async =>
    (await rootBundle.load(path)).buffer.asUint8List();

/// LiteRT (TFLite) CPU backend for the SANPO R2 portrait export.
class LiteRtSegmentationBackend implements SegmentationBackend {
  LiteRtSegmentationBackend({
    this.descriptorPath = 'assets/models/sanpo_seg_v1_R2_portrait.json',
    AssetBytesLoader? loader,
    this.threads = 2,
    this.runInBackgroundIsolate = true,
  }) : _loader = loader ?? _bundleBytes;

  final String descriptorPath;
  final AssetBytesLoader _loader;
  final int threads;
  final bool runInBackgroundIsolate;

  SegModelDescriptor? _desc;
  Interpreter? _interpreter;

  SegModelDescriptor get descriptor =>
      _desc ?? (throw const SegmentationUnavailable('not loaded'));

  @override
  String get modelId => descriptor.modelId;

  @override
  String get modelSha256 => descriptor.modelSha256;

  @override
  Future<void> load() async {
    await close();
    final SegModelDescriptor d;
    final Uint8List model;
    try {
      d = SegModelDescriptor.fromJson(
        jsonDecode(utf8.decode(await _loader(descriptorPath)))
            as Map<String, dynamic>,
      );
      model = await _loader(d.modelAsset);
    } on SegmentationUnavailable {
      rethrow;
    } catch (e) {
      throw SegmentationUnavailable('model file missing: $e');
    }
    final digest = sha256.convert(model).toString();
    if (digest != d.modelSha256) {
      throw SegmentationUnavailable(
        'model hash $digest differs from descriptor',
      );
    }
    final Interpreter it;
    try {
      it = Interpreter.fromBuffer(
        model,
        options: InterpreterOptions()..threads = threads,
      );
    } catch (e) {
      throw SegmentationUnavailable('LiteRT: $e');
    }
    final ins = it.getInputTensors();
    final outs = it.getOutputTensors();
    final wantIn = [1, 3, d.inputHeight, d.inputWidth];
    final wantOut = [1, d.classes.length, d.inputHeight, d.inputWidth];
    if (ins.length != 1 ||
        outs.length != 1 ||
        ins.single.type != TensorType.float32 ||
        outs.single.type != TensorType.float32 ||
        !_same(ins.single.shape, wantIn) ||
        !_same(outs.single.shape, wantOut)) {
      it.close();
      throw SegmentationUnavailable(
        'tensors ${ins.map((t) => t.shape)} / ${outs.map((t) => t.shape)} '
        'differ from descriptor $wantIn / $wantOut',
      );
    }
    _desc = d;
    _interpreter = it;
  }

  @override
  Future<SegmentationResult> segment(RgbImage photo) async {
    final it = _interpreter;
    final d = _desc;
    if (it == null || d == null) {
      throw const SegmentationUnavailable('not loaded');
    }
    // 2:3 portrait expected (the app photographs at 480x720).
    if (photo.width * 3 != photo.height * 2) {
      throw SegmentationUnavailable(
        'photo ${photo.width}x${photo.height} is not 2:3 portrait',
      );
    }
    final small = resizeArea(photo, d.inputWidth, d.inputHeight);
    final input = toNchwUnit(small);
    final clock = Stopwatch()..start();
    final Float32List logits;
    if (runInBackgroundIsolate) {
      final address = it.address;
      logits = await Isolate.run(
        () => _invoke(Interpreter.fromAddress(address), input),
        debugName: 'netra-seg',
      );
    } else {
      logits = _invoke(it, input);
    }
    final ms = clock.elapsedMicroseconds / 1000.0;
    final map = logitsToMap(
      logits,
      d.classes.length,
      d.inputWidth,
      d.inputHeight,
      confMin: d.confMinDisplay,
    );
    return SegmentationResult(
      map: map,
      zones: NearZones.of(map),
      modelId: d.modelId,
      modelSha256: d.modelSha256,
      source: SegSource.live,
      inferenceMs: ms,
    );
  }

  @override
  Future<void> close() async {
    _interpreter?.close();
    _interpreter = null;
  }
}

Float32List _invoke(Interpreter it, Float32List input) {
  it.getInputTensor(0).asFloat32View().setAll(0, input);
  it.invoke();
  return Float32List.fromList(it.getOutputTensor(0).asFloat32View());
}

bool _same(List<int> a, List<int> b) {
  if (a.length != b.length) return false;
  for (var i = 0; i < a.length; i++) {
    if (a[i] != b[i]) return false;
  }
  return true;
}
