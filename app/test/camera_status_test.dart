import 'package:flutter_test/flutter_test.dart';
import 'package:netra_vision/core/app_strings.dart';
import 'package:netra_vision/models/camera_status.dart';

void main() {
  group('CameraFailure', () {
    test('recognises permission denials', () {
      expect(
        const CameraFailure(CameraFailure.accessDenied).isPermissionDenial,
        isTrue,
      );
      expect(
        const CameraFailure(
          CameraFailure.accessDeniedWithoutPrompt,
        ).isPermissionDenial,
        isTrue,
      );
      expect(
        const CameraFailure(CameraFailure.noCamera).isPermissionDenial,
        isFalse,
      );
      expect(
        const CameraFailure(CameraFailure.unknown).isPermissionDenial,
        isFalse,
      );
    });

    test('describes itself with code and description', () {
      expect(const CameraFailure('Code').toString(), 'Code');
      expect(const CameraFailure('Code', '').toString(), 'Code');
      expect(const CameraFailure('Code', 'why').toString(), 'Code: why');
    });
  });

  group('CameraStatus', () {
    test('initializing and ready are not failures', () {
      const initializing = CameraStatus.initializing();
      const ready = CameraStatus.ready();

      expect(initializing.isInitializing, isTrue);
      expect(initializing.isFailure, isFalse);
      expect(initializing.canRetry, isFalse);
      expect(initializing.title, AppStrings.cameraPreparingTitle);

      expect(ready.isReady, isTrue);
      expect(ready.isFailure, isFalse);
      expect(ready.canRetry, isFalse);
      expect(ready.settingsHelp, isNull);
      // Camera readiness says nothing about recognition; detector status
      // is shown separately.
      expect(ready.message, AppStrings.cameraReadyMessage);
      expect(ready.message, isNot(contains('mengenali')));
    });

    test('a first permission denial offers a retry and settings help', () {
      final status = CameraStatus.fromFailure(
        const CameraFailure(
          CameraFailure.accessDenied,
          'Camera access permission was denied.',
        ),
      );

      expect(status.phase, CameraPhase.permissionDenied);
      expect(status.isFailure, isTrue);
      expect(status.canRetry, isTrue);
      expect(status.title, AppStrings.permissionDeniedTitle);
      expect(status.message, AppStrings.permissionDeniedMessage);
      expect(status.settingsHelp, AppStrings.permissionSettingsHelp);
      expect(
        status.technicalDetail,
        'CameraAccessDenied: Camera access permission was denied.',
      );
    });

    test('a repeated denial is treated as blocked by the system', () {
      final status = CameraStatus.fromFailure(
        const CameraFailure(CameraFailure.accessDenied),
        priorPermissionDenials: 1,
      );

      expect(status.phase, CameraPhase.permissionBlocked);
      expect(status.canRetry, isTrue);
      expect(status.title, AppStrings.permissionBlockedTitle);
      expect(status.settingsHelp, AppStrings.permissionSettingsHelp);
      expect(status.spokenSummary, contains('Pengaturan Android'));
    });

    test('denial without a prompt is blocked on the first report', () {
      final status = CameraStatus.fromFailure(
        const CameraFailure(CameraFailure.accessDeniedWithoutPrompt),
      );

      expect(status.phase, CameraPhase.permissionBlocked);
      expect(status.settingsHelp, isNotNull);
    });

    test('restricted access has its own message and no settings steps', () {
      final status = CameraStatus.fromFailure(
        const CameraFailure(CameraFailure.accessRestricted),
      );

      expect(status.phase, CameraPhase.restricted);
      expect(status.title, AppStrings.restrictedTitle);
      expect(status.settingsHelp, isNull);
      expect(status.canRetry, isTrue);
    });

    test('a device without a camera is reported as such', () {
      final status = CameraStatus.fromFailure(
        const CameraFailure(CameraFailure.noCamera),
      );

      expect(status.phase, CameraPhase.noCamera);
      expect(status.title, AppStrings.noCameraTitle);
      expect(status.canRetry, isTrue);
    });

    test('unknown codes become a general, retryable camera error', () {
      final status = CameraStatus.fromFailure(
        const CameraFailure('cameraNotFound', 'No camera with id 7'),
      );

      expect(status.phase, CameraPhase.error);
      expect(status.title, AppStrings.cameraErrorTitle);
      expect(status.canRetry, isTrue);
      expect(status.settingsHelp, isNull);
      expect(status.technicalDetail, 'cameraNotFound: No camera with id 7');
    });

    test('the first-denial summary is title and message only', () {
      final status = CameraStatus.fromFailure(
        const CameraFailure(CameraFailure.accessDenied),
      );

      expect(
        status.spokenSummary,
        '${AppStrings.permissionDeniedTitle}. '
        '${AppStrings.permissionDeniedMessage}',
      );
    });

    test('every phase has a non-empty title and message', () {
      final statuses = <CameraStatus>[
        const CameraStatus.initializing(),
        const CameraStatus.ready(),
        CameraStatus.fromFailure(
          const CameraFailure(CameraFailure.accessDenied),
        ),
        CameraStatus.fromFailure(
          const CameraFailure(CameraFailure.accessDeniedWithoutPrompt),
        ),
        CameraStatus.fromFailure(
          const CameraFailure(CameraFailure.accessRestricted),
        ),
        CameraStatus.fromFailure(const CameraFailure(CameraFailure.noCamera)),
        CameraStatus.fromFailure(const CameraFailure(CameraFailure.unknown)),
      ];

      expect(
        statuses.map((status) => status.phase).toSet(),
        CameraPhase.values.toSet(),
      );
      for (final status in statuses) {
        expect(status.title, isNotEmpty, reason: '${status.phase}');
        expect(status.message, isNotEmpty, reason: '${status.phase}');
      }
    });
  });
}
