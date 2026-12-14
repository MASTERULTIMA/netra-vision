import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import 'core/app_strings.dart';
import 'detection/litert_backend.dart';
import 'detection/object_detector.dart';
import 'screen/camera_screen.dart';
import 'screen/navigation_demo_screen.dart';
import 'services/camera_service.dart';
import 'services/plugin_camera_service.dart';
import 'services/speech_service.dart';
import 'services/test_image_camera_service.dart';
import 'services/tts_service.dart';

/// Detector selected at build time:
/// `flutter run --dart-define=NETRA_DETECTOR=simulation` selects the labelled
/// simulation; anything else selects the COCO YOLO11n baseline.
const String detectorChoice = String.fromEnvironment(
  'NETRA_DETECTOR',
  defaultValue: 'coco-baseline',
);

/// Descriptor of the COCO baseline model packaged with the app.
const String cocoBaselineDescriptor =
    'assets/models/coco_yolo11n_baseline.json';

/// Builds the detector for [choice]. A real detector that cannot load stays
/// unavailable and is reported as such; it is never replaced by the
/// simulation.
ObjectDetector buildDetector(String choice) {
  if (choice == 'simulation') {
    return SimulatedDetector();
  }
  return YoloDetector(
    descriptorPath: cocoBaselineDescriptor,
    assets: BundleModelAssets(),
    // On-device LiteRT interpreter (CPU). The descriptor's SHA-256 and the
    // model's tensor shapes are checked before the detector becomes ready.
    backend: LiteRtBackend(),
  );
}

/// DEBUG/PROFILE TEST INPUT ONLY: absolute path of an image file on the
/// device that replaces the camera
/// (`--dart-define=NETRA_TEST_IMAGE=/data/user/0/...`). The preview then
/// carries the banner "GAMBAR UJI — BUKAN KAMERA LANGSUNG". Ignored in
/// release builds.
const String testImagePath = String.fromEnvironment('NETRA_TEST_IMAGE');

/// The real camera, unless a test image was requested in a non-release build.
CameraService buildCameraService(
  String imagePath, {
  bool release = kReleaseMode,
}) {
  if (imagePath.isNotEmpty && !release) {
    return TestImageCameraService(imagePath);
  }
  return PluginCameraService();
}

void main() {
  WidgetsFlutterBinding.ensureInitialized();

  runApp(
    NetraVisionApp(
      cameraService: buildCameraService(testImagePath),
      detector: buildDetector(detectorChoice),
      speechService: TtsService(),
    ),
  );
}

class NetraVisionApp extends StatelessWidget {
  NetraVisionApp({
    super.key,
    required this.cameraService,
    required this.detector,
    required this.speechService,
    this.navigationDemo = !kReleaseMode,
  });

  /// ENGINEERING PROTOTYPE: debug/profile builds show an entry to the visual
  /// navigation demo (owner permission 2026-12-10). Release builds never do.
  final bool navigationDemo;

  final GlobalKey<NavigatorState> _navigator = GlobalKey<NavigatorState>();

  final CameraService cameraService;
  final ObjectDetector detector;
  final SpeechService speechService;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      navigatorKey: _navigator,
      title: AppStrings.appTitle,
      theme: ThemeData(brightness: Brightness.dark, useMaterial3: true),
      home: CameraScreen(
        cameraService: cameraService,
        detector: detector,
        speechService: speechService,
        onOpenNavigationDemo: navigationDemo && !kReleaseMode
            ? () async {
                await _navigator.currentState?.push(
                  MaterialPageRoute<void>(
                    builder: (_) =>
                        NavigationDemoScreen(cameraService: cameraService),
                  ),
                );
              }
            : null,
      ),
    );
  }
}
