import '../core/app_strings.dart';

/// A camera problem reported by a camera service, independent of any plugin
/// type so that the screen logic can be tested without the camera plugin.
class CameraFailure implements Exception {
  const CameraFailure(this.code, [this.description]);

  /// Codes reported by the Flutter camera plugin.
  static const String accessDenied = 'CameraAccessDenied';
  static const String accessDeniedWithoutPrompt =
      'CameraAccessDeniedWithoutPrompt';
  static const String accessRestricted = 'CameraAccessRestricted';

  /// Codes defined by this app.
  static const String noCamera = 'NoCameraAvailable';
  static const String runtimeError = 'CameraRuntimeError';
  static const String unknown = 'UnknownCameraError';

  final String code;
  final String? description;

  bool get isPermissionDenial =>
      code == accessDenied || code == accessDeniedWithoutPrompt;

  @override
  String toString() {
    final detail = description;
    if (detail == null || detail.isEmpty) {
      return code;
    }
    return '$code: $detail';
  }
}

enum CameraPhase {
  initializing,
  ready,
  permissionDenied,
  permissionBlocked,
  restricted,
  noCamera,
  error,
}

/// What the screen should tell the user about the camera right now.
class CameraStatus {
  const CameraStatus._(this.phase, [this.technicalDetail]);

  const CameraStatus.initializing() : this._(CameraPhase.initializing);

  const CameraStatus.ready() : this._(CameraPhase.ready);

  /// Maps a failure to a status.
  ///
  /// [priorPermissionDenials] is the number of permission denials already seen
  /// in this app session. Android stops showing its permission dialog after
  /// repeated denials and the camera plugin does not report that case on
  /// Android, so a repeated denial is treated as "blocked" and the settings
  /// instructions are shown first.
  factory CameraStatus.fromFailure(
    CameraFailure failure, {
    int priorPermissionDenials = 0,
  }) {
    final detail = failure.toString();
    switch (failure.code) {
      case CameraFailure.accessDenied:
        return CameraStatus._(
          priorPermissionDenials > 0
              ? CameraPhase.permissionBlocked
              : CameraPhase.permissionDenied,
          detail,
        );
      case CameraFailure.accessDeniedWithoutPrompt:
        return CameraStatus._(CameraPhase.permissionBlocked, detail);
      case CameraFailure.accessRestricted:
        return CameraStatus._(CameraPhase.restricted, detail);
      case CameraFailure.noCamera:
        return CameraStatus._(CameraPhase.noCamera, detail);
      default:
        return CameraStatus._(CameraPhase.error, detail);
    }
  }

  final CameraPhase phase;

  /// Plugin code and description, shown in small print to help support.
  final String? technicalDetail;

  bool get isReady => phase == CameraPhase.ready;

  bool get isInitializing => phase == CameraPhase.initializing;

  bool get isFailure => !isReady && !isInitializing;

  /// Every failure can be retried; the retry asks the camera again.
  bool get canRetry => isFailure;

  String get title {
    switch (phase) {
      case CameraPhase.initializing:
        return AppStrings.cameraPreparingTitle;
      case CameraPhase.ready:
        return AppStrings.cameraReadyTitle;
      case CameraPhase.permissionDenied:
        return AppStrings.permissionDeniedTitle;
      case CameraPhase.permissionBlocked:
        return AppStrings.permissionBlockedTitle;
      case CameraPhase.restricted:
        return AppStrings.restrictedTitle;
      case CameraPhase.noCamera:
        return AppStrings.noCameraTitle;
      case CameraPhase.error:
        return AppStrings.cameraErrorTitle;
    }
  }

  String get message {
    switch (phase) {
      case CameraPhase.initializing:
        return AppStrings.cameraPreparingMessage;
      case CameraPhase.ready:
        return AppStrings.cameraReadyMessage;
      case CameraPhase.permissionDenied:
        return AppStrings.permissionDeniedMessage;
      case CameraPhase.permissionBlocked:
        return AppStrings.permissionBlockedMessage;
      case CameraPhase.restricted:
        return AppStrings.restrictedMessage;
      case CameraPhase.noCamera:
        return AppStrings.noCameraMessage;
      case CameraPhase.error:
        return AppStrings.cameraErrorMessage;
    }
  }

  /// Steps for granting the permission in Android settings, when relevant.
  String? get settingsHelp {
    switch (phase) {
      case CameraPhase.permissionDenied:
      case CameraPhase.permissionBlocked:
        return AppStrings.permissionSettingsHelp;
      case CameraPhase.initializing:
      case CameraPhase.ready:
      case CameraPhase.restricted:
      case CameraPhase.noCamera:
      case CameraPhase.error:
        return null;
    }
  }

  /// Text spoken for this status when no screen reader is running.
  String get spokenSummary {
    final help = phase == CameraPhase.permissionBlocked ? settingsHelp : null;
    if (help == null) {
      return '$title. $message';
    }
    return '$title. $message $help';
  }
}
