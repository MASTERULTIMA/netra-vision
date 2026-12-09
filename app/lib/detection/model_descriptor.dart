import 'dart:convert';

import 'detection_types.dart';
import 'preprocess.dart';
import 'yolo_decoder.dart';

/// Contents of a model descriptor such as
/// `assets/models/coco_yolo11n_baseline.json`: identity, provenance, input
/// format, output format, thresholds and class names of one model.
class ModelDescriptor {
  const ModelDescriptor({
    required this.detectorId,
    required this.kind,
    required this.classNames,
    required this.inputSize,
    required this.boxUnits,
    required this.inputLayout,
    required this.confidenceThreshold,
    required this.iouThreshold,
    required this.maxDetections,
    this.modelFile,
    this.modelSha256,
    this.sourceCheckpointSha256,
    this.license,
    this.exportStatus,
  });

  /// Parses descriptor JSON. Throws [DetectorFailure] with
  /// [DetectorFailure.descriptorInvalid] if a field is missing or unusable.
  factory ModelDescriptor.parse(String text) {
    Object? decoded;
    try {
      decoded = jsonDecode(text);
    } on FormatException catch (e) {
      throw DetectorFailure(DetectorFailure.descriptorInvalid, e.message);
    }
    if (decoded is! Map<String, dynamic>) {
      throw const DetectorFailure(
        DetectorFailure.descriptorInvalid,
        'descriptor is not a JSON object',
      );
    }
    T need<T>(Object? value, String name) {
      if (value is T) {
        return value;
      }
      throw DetectorFailure(
        DetectorFailure.descriptorInvalid,
        'missing or wrong type: $name',
      );
    }

    final json = decoded;
    final input = need<Map<String, dynamic>>(json['input'], 'input');
    final output = need<Map<String, dynamic>>(json['output'], 'output');
    final thresholds = need<Map<String, dynamic>>(
      json['thresholds'],
      'thresholds',
    );
    final width = need<int>(input['width'], 'input.width');
    final height = need<int>(input['height'], 'input.height');
    if (width != height || width <= 0) {
      throw DetectorFailure(
        DetectorFailure.descriptorInvalid,
        'only square inputs are supported, got ${width}x$height',
      );
    }
    if (input['color'] != 'RGB') {
      throw const DetectorFailure(
        DetectorFailure.descriptorInvalid,
        'input must be RGB',
      );
    }
    final layout = switch (input['layout']) {
      'NHWC' => TensorLayout.nhwc,
      'NCHW' => TensorLayout.nchw,
      final other => throw DetectorFailure(
        DetectorFailure.descriptorInvalid,
        'unknown input.layout: $other',
      ),
    };
    final units = switch (output['box_units']) {
      'normalized_xywh' => BoxUnits.normalized,
      'input_pixels_xywh' => BoxUnits.inputPixels,
      final other => throw DetectorFailure(
        DetectorFailure.descriptorInvalid,
        'unknown output.box_units: $other',
      ),
    };
    final kind = switch (json['status']) {
      'simulation' => DetectorKind.simulation,
      'baseline_unvalidated' => DetectorKind.baselineUnvalidated,
      'specialist_gated' => DetectorKind.specialistGated,
      final other => throw DetectorFailure(
        DetectorFailure.descriptorInvalid,
        'unknown status: $other',
      ),
    };
    final names = need<List<dynamic>>(
      json['class_names'],
      'class_names',
    ).map((e) => need<String>(e, 'class_names[]')).toList(growable: false);
    if (names.isEmpty) {
      throw const DetectorFailure(
        DetectorFailure.descriptorInvalid,
        'class_names is empty',
      );
    }
    final source = json['source_checkpoint'];
    final export = json['export'];
    return ModelDescriptor(
      detectorId: need<String>(json['detector_id'], 'detector_id'),
      kind: kind,
      classNames: names,
      inputSize: width,
      boxUnits: units,
      inputLayout: layout,
      confidenceThreshold: need<num>(
        thresholds['confidence'],
        'thresholds.confidence',
      ).toDouble(),
      iouThreshold: need<num>(thresholds['iou'], 'thresholds.iou').toDouble(),
      maxDetections: need<int>(thresholds['max_det'], 'thresholds.max_det'),
      modelFile: json['model_file'] as String?,
      modelSha256: json['model_sha256'] as String?,
      sourceCheckpointSha256: source is Map<String, dynamic>
          ? source['sha256'] as String?
          : null,
      license: source is Map<String, dynamic>
          ? source['license'] as String?
          : null,
      exportStatus: export is Map<String, dynamic>
          ? export['status'] as String?
          : null,
    );
  }

  final String detectorId;
  final DetectorKind kind;
  final List<String> classNames;
  final int inputSize;
  final BoxUnits boxUnits;

  /// Layout the exported model expects; the pipeline prepares HWC and
  /// converts when the model is channels-first.
  final TensorLayout inputLayout;
  final double confidenceThreshold;
  final double iouThreshold;
  final int maxDetections;

  /// Asset path of the exported model, relative to `assets/models/`, or
  /// null when no exported model is packaged.
  final String? modelFile;
  final String? modelSha256;
  final String? sourceCheckpointSha256;
  final String? license;
  final String? exportStatus;

  YoloDecodeConfig get decodeConfig => YoloDecodeConfig(
    numClasses: classNames.length,
    inputSize: inputSize,
    boxUnits: boxUnits,
    confidenceThreshold: confidenceThreshold,
    iouThreshold: iouThreshold,
    maxDetections: maxDetections,
  );
}
