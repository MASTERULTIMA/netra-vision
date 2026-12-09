import 'dart:async';
import 'dart:typed_data';
import 'dart:ui' show Tristate;

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:netra_vision/core/app_strings.dart';
import 'package:netra_vision/detection/class_catalog.dart';
import 'package:netra_vision/detection/detection_types.dart';
import 'package:netra_vision/detection/object_detector.dart';
import 'package:netra_vision/models/camera_status.dart';
import 'package:netra_vision/screen/camera_screen.dart';
import 'package:netra_vision/services/camera_service.dart';
import 'package:netra_vision/services/speech_service.dart';

const Key _fakePreviewKey = Key('fake_preview');

const CameraFailure _denied = CameraFailure(
  CameraFailure.accessDenied,
  'Camera access permission was denied.',
);

/// Camera stand-in. Each call to [initialize] consumes the next outcome:
/// null opens the camera, anything else is thrown.
class FakeCameraService implements CameraService {
  FakeCameraService([List<Object?>? outcomes, this.inputDisclosure])
    : outcomes = outcomes ?? <Object?>[null];

  @override
  final String? inputDisclosure;

  final List<Object?> outcomes;

  /// When set, [initialize] waits for it before producing its outcome.
  Completer<void>? gate;

  int initializeCalls = 0;
  int releaseCalls = 0;
  int captureCalls = 0;
  bool open = false;
  Object? captureError;
  Uint8List photo = Uint8List.fromList(<int>[0xFF, 0xD8, 1, 2, 3]);
  CameraFailureListener? listener;

  @override
  Future<void> initialize() async {
    final index = initializeCalls;
    initializeCalls += 1;

    final pending = gate;
    if (pending != null) {
      await pending.future;
    }

    final outcome = index < outcomes.length ? outcomes[index] : outcomes.last;
    if (outcome != null) {
      throw outcome;
    }
    open = true;
  }

  @override
  Widget buildPreview() {
    return const ColoredBox(key: _fakePreviewKey, color: Color(0xFF224466));
  }

  @override
  Future<Uint8List> capture() async {
    captureCalls += 1;
    final error = captureError;
    if (error != null) {
      throw error;
    }
    if (!open) {
      throw const CameraFailure(CameraFailure.runtimeError, 'not open');
    }
    return photo;
  }

  @override
  Future<void> release() async {
    releaseCalls += 1;
    open = false;
  }

  @override
  void setErrorListener(CameraFailureListener? listener) {
    this.listener = listener;
  }
}

class FakeSpeechService implements SpeechService {
  @override
  String? unavailableReason;

  bool initializeResult = true;
  bool speakResult = true;
  bool throwOnInitialize = false;
  bool throwOnSpeak = false;

  final List<String> spoken = <String>[];
  int stopCalls = 0;

  @override
  Future<bool> initialize() async {
    if (throwOnInitialize) {
      throw StateError('speech engine missing');
    }
    return initializeResult;
  }

  @override
  Future<bool> speak(String text) async {
    if (throwOnSpeak) {
      throw StateError('speech engine failed');
    }
    spoken.add(text);
    return speakResult;
  }

  @override
  Future<void> stop() async {
    stopCalls += 1;
  }
}

DetectedObject obj(String key, double conf, double cx) => DetectedObject(
  classKey: key,
  classIndex: coco80ClassNames.indexOf(key),
  confidence: conf,
  box: NormalizedBox(cx - 0.05, 0.3, cx + 0.05, 0.7),
);

/// Detector stand-in with a configurable kind, load outcome and output.
class FakeDetector implements ObjectDetector {
  FakeDetector({
    this.kind = DetectorKind.simulation,
    this.stateAfterLoad = DetectorState.ready,
    this.loadFailure,
    List<DetectedObject>? objects,
    this.detectError,
  }) : objects = objects ?? <DetectedObject>[obj('chair', 0.91, 0.17)];

  @override
  final DetectorKind kind;
  final DetectorState stateAfterLoad;
  final DetectorFailure? loadFailure;
  List<DetectedObject> objects;
  Object? detectError;

  /// When set, [detect] waits for it.
  Completer<void>? gate;

  final List<DetectorInput> inputs = <DetectorInput>[];
  int detectCalls = 0;
  bool disposed = false;
  DetectorState _state = DetectorState.uninitialized;
  DetectorFailure? _failure;

  @override
  String get id => kind == DetectorKind.simulation
      ? 'simulation-v1'
      : 'coco-yolo11n-baseline';

  @override
  DetectorState get state => _state;

  @override
  DetectorFailure? get failure => _failure;

  @override
  List<String> get classNames => coco80ClassNames;

  @override
  Future<void> load() async {
    _state = stateAfterLoad;
    _failure = loadFailure;
  }

  @override
  Future<DetectionResult> detect(DetectorInput input) async {
    detectCalls += 1;
    inputs.add(input);
    final pending = gate;
    if (pending != null) {
      await pending.future;
    }
    final error = detectError;
    if (error != null) {
      throw error;
    }
    return DetectionResult(
      objects: objects,
      detectorId: id,
      kind: kind,
      imageWidth: 640,
      imageHeight: 480,
      rotationAppliedDegrees: 0,
      inferenceTime: const Duration(milliseconds: 40),
      totalTime: const Duration(milliseconds: 55),
    );
  }

  @override
  Future<void> dispose() async {
    disposed = true;
  }
}

FakeDetector realDetector({List<DetectedObject>? objects}) =>
    FakeDetector(kind: DetectorKind.baselineUnvalidated, objects: objects);

FakeDetector unavailableDetector([
  String code = DetectorFailure.modelMissing,
]) => FakeDetector(
  kind: DetectorKind.baselineUnvalidated,
  stateAfterLoad: DetectorState.unavailable,
  loadFailure: DetectorFailure(code, 'not packaged'),
);

void usePhoneScreen(WidgetTester tester) {
  tester.view.physicalSize = const Size(1080, 2400);
  tester.view.devicePixelRatio = 2.625;
  addTearDown(tester.view.reset);
}

Widget screen(
  CameraService camera,
  SpeechService speech,
  ObjectDetector detector, {
  Duration autoScanInterval = const Duration(seconds: 3),
}) => MaterialApp(
  home: CameraScreen(
    cameraService: camera,
    detector: detector,
    speechService: speech,
    autoScanInterval: autoScanInterval,
  ),
);

Future<void> pumpScreen(
  WidgetTester tester, {
  required CameraService camera,
  required SpeechService speech,
  ObjectDetector? detector,
}) async {
  usePhoneScreen(tester);
  await tester.pumpWidget(screen(camera, speech, detector ?? FakeDetector()));
  await tester.pumpAndSettle();
}

Future<void> tapByKey(WidgetTester tester, Key key) async {
  await tester.ensureVisible(find.byKey(key));
  await tester.pumpAndSettle();
  await tester.tap(find.byKey(key));
  await tester.pumpAndSettle();
}

bool buttonEnabled(WidgetTester tester, Key key) =>
    tester.widget<ElevatedButton>(find.byKey(key)).onPressed != null;

void main() {
  group('simulation disclosure and safety notice', () {
    testWidgets('the demo banner and the safety notice are always shown', (
      tester,
    ) async {
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: FakeSpeechService(),
      );

      expect(find.byKey(CameraScreen.demoBannerKey), findsOneWidget);
      expect(find.text(AppStrings.demoBanner), findsOneWidget);
      expect(find.text(AppStrings.demoBannerDetail), findsOneWidget);
      expect(find.byKey(CameraScreen.safetyNoticeKey), findsOneWidget);
      expect(find.text(AppStrings.safetyNotice), findsOneWidget);
    });

    testWidgets('they stay visible when the camera has failed', (tester) async {
      await pumpScreen(
        tester,
        camera: FakeCameraService(<Object?>[_denied]),
        speech: FakeSpeechService(),
      );

      expect(find.text(AppStrings.demoBanner), findsOneWidget);
      expect(find.text(AppStrings.safetyNotice), findsOneWidget);
    });

    testWidgets('the safety notice is spoken once at start-up', (tester) async {
      final speech = FakeSpeechService();

      await pumpScreen(tester, camera: FakeCameraService(), speech: speech);

      expect(speech.spoken, <String>[AppStrings.safetyNotice]);
    });

    testWidgets('a simulated result is labelled and spoken as a simulation', (
      tester,
    ) async {
      final speech = FakeSpeechService();
      final camera = FakeCameraService();
      await pumpScreen(tester, camera: camera, speech: speech);

      await tapByKey(tester, CameraScreen.detectButtonKey);

      expect(find.byKey(CameraScreen.resultCardKey), findsOneWidget);
      expect(find.text(AppStrings.simulatedResultHeading), findsOneWidget);
      expect(find.text(AppStrings.simulatedResultSubheading), findsOneWidget);
      expect(find.text('Contoh keluaran: Kursi di kiri'), findsOneWidget);
      // No score is shown for a made-up result.
      expect(find.textContaining('0.91'), findsNothing);
      expect(find.textContaining(AppStrings.scoreLabel), findsNothing);
      // The simulation does not take a photo.
      expect(camera.captureCalls, 0);

      expect(speech.spoken.last, startsWith(AppStrings.simulatedSpeechPrefix));
      expect(speech.spoken.last, contains('Contoh keluaran: Kursi di kiri'));
    });

    testWidgets('the button says it runs a simulation', (tester) async {
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: FakeSpeechService(),
      );

      expect(find.text(AppStrings.simulateButton), findsOneWidget);
      expect(find.text(AppStrings.scanButton), findsNothing);
    });

    testWidgets('a detector failure shows a notice and does not throw', (
      tester,
    ) async {
      final speech = FakeSpeechService();
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: speech,
        detector: FakeDetector(detectError: StateError('detector failed')),
      );

      await tapByKey(tester, CameraScreen.detectButtonKey);

      expect(tester.takeException(), isNull);
      expect(find.text(AppStrings.detectionFailed), findsOneWidget);
      expect(find.byKey(CameraScreen.resultCardKey), findsNothing);
      expect(speech.spoken.last, AppStrings.detectionFailed);
    });

    testWidgets('the simulation still runs while the camera has failed', (
      tester,
    ) async {
      final speech = FakeSpeechService();
      await pumpScreen(
        tester,
        camera: FakeCameraService(<Object?>[_denied]),
        speech: speech,
      );

      await tapByKey(tester, CameraScreen.detectButtonKey);

      expect(find.text(AppStrings.simulatedResultHeading), findsOneWidget);
      expect(find.text(AppStrings.permissionDeniedTitle), findsOneWidget);
      expect(speech.spoken.last, startsWith(AppStrings.simulatedSpeechPrefix));
    });

    testWidgets('Find My Item refuses to run on the simulation', (
      tester,
    ) async {
      final detector = FakeDetector();
      final speech = FakeSpeechService();
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: speech,
        detector: detector,
      );

      await tapByKey(tester, CameraScreen.modeFindItemKey);
      await tapByKey(tester, CameraScreen.findTargetKey('bottle'));
      await tapByKey(tester, CameraScreen.detectButtonKey);

      expect(detector.detectCalls, 0);
      expect(find.text(AppStrings.findNeedsRealDetector), findsWidgets);
      expect(find.byKey(CameraScreen.resultCardKey), findsNothing);
      expect(speech.spoken.last, AppStrings.findNeedsRealDetector);
    });
  });

  group('detector availability', () {
    testWidgets('an unavailable detector is shown and spoken, not replaced', (
      tester,
    ) async {
      final detector = unavailableDetector();
      final camera = FakeCameraService();
      final speech = FakeSpeechService();
      await pumpScreen(
        tester,
        camera: camera,
        speech: speech,
        detector: detector,
      );

      expect(find.byKey(CameraScreen.detectorStatusKey), findsOneWidget);
      expect(find.text(AppStrings.detectorUnavailableTitle), findsOneWidget);
      expect(
        find.textContaining(AppStrings.detectorNotPackaged),
        findsOneWidget,
      );
      expect(find.textContaining(DetectorFailure.modelMissing), findsOneWidget);
      expect(find.byKey(CameraScreen.demoBannerKey), findsNothing);
      expect(
        speech.spoken.single,
        contains(AppStrings.detectorUnavailableTitle),
      );
      expect(speech.spoken.single, endsWith(AppStrings.safetyNotice));

      await tapByKey(tester, CameraScreen.detectButtonKey);

      expect(detector.detectCalls, 0);
      expect(camera.captureCalls, 0);
      expect(find.byKey(CameraScreen.resultCardKey), findsNothing);
      expect(find.byKey(CameraScreen.scanNoticeKey), findsOneWidget);
      expect(speech.spoken.last, AppStrings.detectorNotPackaged);
    });

    testWidgets('a corrupt model has its own message', (tester) async {
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: FakeSpeechService(),
        detector: FakeDetector(
          kind: DetectorKind.baselineUnvalidated,
          stateAfterLoad: DetectorState.error,
          loadFailure: const DetectorFailure(DetectorFailure.modelCorrupt),
        ),
      );

      expect(find.textContaining(AppStrings.detectorCorrupt), findsOneWidget);
      expect(find.textContaining(DetectorFailure.modelCorrupt), findsOneWidget);
    });

    testWidgets('a ready baseline is labelled as unvalidated', (tester) async {
      final detector = realDetector();
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: FakeSpeechService(),
        detector: detector,
      );

      expect(find.byKey(CameraScreen.baselineBannerKey), findsOneWidget);
      expect(find.text(AppStrings.kindBaseline), findsOneWidget);
      expect(find.byKey(CameraScreen.demoBannerKey), findsNothing);
      expect(find.text(AppStrings.scanButton), findsOneWidget);
    });

    testWidgets('the detector is disposed with the screen', (tester) async {
      final detector = realDetector();
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: FakeSpeechService(),
        detector: detector,
      );

      await tester.pumpWidget(const MaterialApp(home: SizedBox.shrink()));
      await tester.pump();

      expect(detector.disposed, isTrue);
    });
  });

  group('navigation with a real detector', () {
    testWidgets('a scan sends the captured photo to the detector', (
      tester,
    ) async {
      final camera = FakeCameraService();
      final speech = FakeSpeechService();
      final detector = realDetector(
        objects: [obj('chair', 0.82, 0.15), obj('person', 0.7, 0.5)],
      );
      await pumpScreen(
        tester,
        camera: camera,
        speech: speech,
        detector: detector,
      );

      await tapByKey(tester, CameraScreen.detectButtonKey);

      expect(camera.captureCalls, 1);
      expect(detector.inputs.single.encodedImage, camera.photo);
      expect(find.byKey(CameraScreen.resultCardKey), findsOneWidget);
      expect(find.text(AppStrings.navigationResultHeading), findsOneWidget);
      expect(
        find.text('Kursi di kiri (${AppStrings.scoreLabel} 0.82)'),
        findsOneWidget,
      );
      expect(
        find.text('Orang di tengah (${AppStrings.scoreLabel} 0.70)'),
        findsOneWidget,
      );
      expect(
        speech.spoken.last,
        '${AppStrings.navigationPossiblySeen} kursi di kiri dan orang di tengah.',
      );
    });

    testWidgets('no recognised object: shown on screen, but nothing is said', (
      tester,
    ) async {
      final speech = FakeSpeechService();
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: speech,
        detector: realDetector(objects: [obj('bottle', 0.9, 0.5)]),
      );
      final before = speech.spoken.length;

      await tapByKey(tester, CameraScreen.detectButtonKey);

      expect(find.text(AppStrings.navigationNothingRecognised), findsOneWidget);
      expect(speech.spoken.length, before);
      expect(
        AppStrings.navigationNothingRecognised,
        contains('bukan tanda jalur aman'),
      );
      // Not announced to a screen reader either.
      expect(
        tester
            .getSemantics(find.byKey(CameraScreen.resultCardKey))
            .flagsCollection
            .isLiveRegion,
        isFalse,
      );
    });

    testWidgets('a recognised object is spoken and announced', (tester) async {
      final speech = FakeSpeechService();
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: speech,
        detector: realDetector(objects: [obj('chair', 0.9, 0.1)]),
      );

      await tapByKey(tester, CameraScreen.detectButtonKey);

      expect(speech.spoken.last, startsWith('Kemungkinan terlihat: kursi'));
      expect(
        tester
            .getSemantics(find.byKey(CameraScreen.resultCardKey))
            .flagsCollection
            .isLiveRegion,
        isTrue,
      );
    });

    testWidgets('without a working camera no photo is analysed', (
      tester,
    ) async {
      final detector = realDetector();
      await pumpScreen(
        tester,
        camera: FakeCameraService(<Object?>[_denied]),
        speech: FakeSpeechService(),
        detector: detector,
      );

      await tapByKey(tester, CameraScreen.detectButtonKey);

      expect(detector.detectCalls, 0);
      expect(find.text(AppStrings.cameraNotReadyForScan), findsOneWidget);
    });

    testWidgets('a failed capture is reported', (tester) async {
      final camera = FakeCameraService()
        ..captureError = const CameraFailure(
          CameraFailure.runtimeError,
          'busy',
        );
      final detector = realDetector();
      await pumpScreen(
        tester,
        camera: camera,
        speech: FakeSpeechService(),
        detector: detector,
      );

      await tapByKey(tester, CameraScreen.detectButtonKey);

      expect(tester.takeException(), isNull);
      expect(detector.detectCalls, 0);
      expect(find.text(AppStrings.captureFailed), findsOneWidget);
    });

    testWidgets('a detector error is reported without a result', (
      tester,
    ) async {
      final detector = realDetector()
        ..detectError = const DetectorFailure(DetectorFailure.inferenceFailed);
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: FakeSpeechService(),
        detector: detector,
      );

      await tapByKey(tester, CameraScreen.detectButtonKey);

      expect(find.text(AppStrings.detectionFailed), findsOneWidget);
      expect(find.byKey(CameraScreen.resultCardKey), findsNothing);
    });

    testWidgets('the button is disabled while a scan runs; nothing queues', (
      tester,
    ) async {
      final detector = realDetector()..gate = Completer<void>();
      final camera = FakeCameraService();
      await pumpScreen(
        tester,
        camera: camera,
        speech: FakeSpeechService(),
        detector: detector,
      );

      await tester.tap(find.byKey(CameraScreen.detectButtonKey));
      await tester.pump();
      expect(buttonEnabled(tester, CameraScreen.detectButtonKey), isFalse);
      expect(find.text(AppStrings.scanButtonBusy), findsOneWidget);
      await tester.tap(
        find.byKey(CameraScreen.detectButtonKey),
        warnIfMissed: false,
      );
      await tester.pump();

      detector.gate!.complete();
      await tester.pumpAndSettle();

      expect(detector.detectCalls, 1);
      expect(camera.captureCalls, 1);
      expect(buttonEnabled(tester, CameraScreen.detectButtonKey), isTrue);
    });

    testWidgets('a result that arrives after the app was paused is dropped', (
      tester,
    ) async {
      final detector = realDetector()..gate = Completer<void>();
      final speech = FakeSpeechService();
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: speech,
        detector: detector,
      );

      await tester.tap(find.byKey(CameraScreen.detectButtonKey));
      await tester.pump();
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      await tester.pump();
      detector.gate!.complete();
      await tester.pump();
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();

      expect(find.byKey(CameraScreen.resultCardKey), findsNothing);
      expect(
        speech.spoken.where(
          (s) => s.startsWith(AppStrings.navigationPossiblySeen),
        ),
        isEmpty,
      );
    });
  });

  group('automatic navigation scans', () {
    testWidgets('scans repeat but never queue behind a slow detector', (
      tester,
    ) async {
      final detector = realDetector()..gate = Completer<void>();
      final camera = FakeCameraService();
      usePhoneScreen(tester);
      await tester.pumpWidget(
        screen(
          camera,
          FakeSpeechService(),
          detector,
          autoScanInterval: const Duration(seconds: 1),
        ),
      );
      await tester.pumpAndSettle();

      await tapByKey(tester, CameraScreen.autoScanKey);
      expect(detector.detectCalls, 1);

      // Five timer ticks while the first scan is still running.
      for (var i = 0; i < 5; i++) {
        await tester.pump(const Duration(seconds: 1));
      }
      expect(detector.detectCalls, 1);

      // Releasing the first scan runs exactly one waiting request, not five.
      detector.gate!.complete();
      await tester.pump();
      await tester.pump();
      expect(detector.detectCalls, 2);
      expect(camera.captureCalls, 2);

      await tester.pumpWidget(const MaterialApp(home: SizedBox.shrink()));
      await tester.pump();
    });

    testWidgets('identical automatic results are spoken once', (tester) async {
      final detector = realDetector(objects: [obj('chair', 0.8, 0.1)]);
      final speech = FakeSpeechService();
      usePhoneScreen(tester);
      await tester.pumpWidget(
        screen(
          FakeCameraService(),
          speech,
          detector,
          autoScanInterval: const Duration(seconds: 1),
        ),
      );
      await tester.pumpAndSettle();

      await tapByKey(tester, CameraScreen.autoScanKey);
      for (var i = 0; i < 3; i++) {
        await tester.pump(const Duration(seconds: 1));
        await tester.pump();
      }
      expect(detector.detectCalls, greaterThanOrEqualTo(3));
      final summaries = speech.spoken.where(
        (s) => s.startsWith(AppStrings.navigationPossiblySeen),
      );
      expect(summaries, hasLength(1));

      await tester.pumpWidget(const MaterialApp(home: SizedBox.shrink()));
    });

    testWidgets('automatic scans: empty scans are silent; an object that '
        'reappears is announced again', (tester) async {
      final detector = realDetector(objects: [obj('chair', 0.8, 0.1)]);
      final speech = FakeSpeechService();
      usePhoneScreen(tester);
      await tester.pumpWidget(
        screen(
          FakeCameraService(),
          speech,
          detector,
          autoScanInterval: const Duration(seconds: 1),
        ),
      );
      await tester.pumpAndSettle();

      await tapByKey(tester, CameraScreen.autoScanKey);
      await tester.pump(const Duration(seconds: 1));
      await tester.pump();
      detector.objects = <DetectedObject>[];
      for (var i = 0; i < 2; i++) {
        await tester.pump(const Duration(seconds: 1));
        await tester.pump();
      }
      detector.objects = [obj('chair', 0.8, 0.1)];
      for (var i = 0; i < 2; i++) {
        await tester.pump(const Duration(seconds: 1));
        await tester.pump();
      }
      final summaries = speech.spoken
          .where((s) => s.startsWith(AppStrings.navigationPossiblySeen))
          .toList();
      expect(summaries, hasLength(2));
      expect(
        speech.spoken.where((s) => s.contains('Tidak ada objek')),
        isEmpty,
      );

      await tester.pumpWidget(const MaterialApp(home: SizedBox.shrink()));
    });

    testWidgets('pausing the app stops automatic scans', (tester) async {
      final detector = realDetector();
      final camera = FakeCameraService();
      usePhoneScreen(tester);
      await tester.pumpWidget(
        screen(
          camera,
          FakeSpeechService(),
          detector,
          autoScanInterval: const Duration(seconds: 1),
        ),
      );
      await tester.pumpAndSettle();
      await tapByKey(tester, CameraScreen.autoScanKey);
      final before = detector.detectCalls;

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      await tester.pump();
      await tester.pump(const Duration(seconds: 5));
      expect(detector.detectCalls, before);

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();
      await tester.pump(const Duration(seconds: 5));
      expect(detector.detectCalls, before);
      expect(
        tester
            .widget<SwitchListTile>(find.byKey(CameraScreen.autoScanKey))
            .value,
        isFalse,
      );
    });

    testWidgets('automatic scanning is not offered for the simulation', (
      tester,
    ) async {
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: FakeSpeechService(),
      );

      expect(find.byKey(CameraScreen.autoScanKey), findsNothing);
    });
  });

  group('input disclosure', () {
    testWidgets('a non-camera input is shown and spoken with every result', (
      tester,
    ) async {
      final speech = FakeSpeechService();
      await pumpScreen(
        tester,
        camera: FakeCameraService(null, 'GAMBAR UJI — BUKAN KAMERA LANGSUNG'),
        speech: speech,
        detector: realDetector(objects: [obj('chair', 0.9, 0.1)]),
      );
      expect(find.byKey(CameraScreen.inputDisclosureKey), findsOneWidget);
      await tapByKey(tester, CameraScreen.detectButtonKey);
      expect(
        speech.spoken.last,
        startsWith('GAMBAR UJI — BUKAN KAMERA LANGSUNG. '),
      );
    });

    testWidgets('the real camera shows no disclosure', (tester) async {
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: FakeSpeechService(),
        detector: realDetector(),
      );
      expect(find.byKey(CameraScreen.inputDisclosureKey), findsNothing);
    });
  });

  group('Find My Item', () {
    testWidgets('searching without a selected item asks for one', (
      tester,
    ) async {
      final camera = FakeCameraService();
      final speech = FakeSpeechService();
      await pumpScreen(
        tester,
        camera: camera,
        speech: speech,
        detector: realDetector(),
      );

      await tapByKey(tester, CameraScreen.modeFindItemKey);
      expect(find.text(AppStrings.findButton), findsOneWidget);
      await tapByKey(tester, CameraScreen.detectButtonKey);

      expect(camera.captureCalls, 0);
      expect(find.text(AppStrings.findNoTarget), findsOneWidget);
      expect(speech.spoken.last, AppStrings.findNoTarget);
    });

    testWidgets('a found item is described with its coarse direction', (
      tester,
    ) async {
      final speech = FakeSpeechService();
      final camera = FakeCameraService();
      final detector = realDetector(
        objects: [obj('bottle', 0.66, 0.85), obj('chair', 0.9, 0.5)],
      );
      await pumpScreen(
        tester,
        camera: camera,
        speech: speech,
        detector: detector,
      );

      await tapByKey(tester, CameraScreen.modeFindItemKey);
      await tapByKey(tester, CameraScreen.findTargetKey('bottle'));
      expect(speech.spoken.last, 'Botol ${AppStrings.selectedSuffix}.');
      await tapByKey(tester, CameraScreen.detectButtonKey);

      expect(camera.captureCalls, 1);
      expect(detector.inputs.single.encodedImage, camera.photo);
      const sentence =
          'Botol ${AppStrings.findPossiblyVisible} di kanan gambar.';
      expect(find.text(AppStrings.findResultHeading), findsOneWidget);
      expect(find.text(sentence), findsOneWidget);
      expect(speech.spoken.last, sentence);
    });

    testWidgets('a scan still running for the previous item is not reported '
        'after another item is chosen', (tester) async {
      final speech = FakeSpeechService();
      final detector = realDetector(objects: [obj('cup', 0.9, 0.5)])
        ..gate = Completer<void>();
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: speech,
        detector: detector,
      );

      await tapByKey(tester, CameraScreen.modeFindItemKey);
      await tapByKey(tester, CameraScreen.findTargetKey('bottle'));
      await tester.tap(find.byKey(CameraScreen.detectButtonKey));
      await tester.pump();
      expect(detector.detectCalls, 1);

      await tester.ensureVisible(
        find.byKey(CameraScreen.findTargetKey('book')),
      );
      await tester.tap(find.byKey(CameraScreen.findTargetKey('book')));
      await tester.pump();
      detector.gate!.complete();
      await tester.pumpAndSettle();

      expect(find.textContaining('Botol tidak terlihat'), findsNothing);
      expect(
        speech.spoken.where((s) => s.startsWith('Botol tidak terlihat')),
        isEmpty,
      );
      expect(speech.spoken.last, 'Buku ${AppStrings.selectedSuffix}.');
    });

    testWidgets('an item that is not in the image is shown, not spoken', (
      tester,
    ) async {
      final speech = FakeSpeechService();
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: speech,
        detector: realDetector(objects: [obj('cup', 0.9, 0.5)]),
      );

      await tapByKey(tester, CameraScreen.modeFindItemKey);
      await tapByKey(tester, CameraScreen.findTargetKey('bottle'));
      final before = speech.spoken.length;
      await tapByKey(tester, CameraScreen.detectButtonKey);

      // Shown on screen only; no spoken "not found" claim.
      expect(speech.spoken.length, before);
      expect(speech.spoken.where((s) => s.contains('tidak terlihat')), isEmpty);
      expect(
        find.textContaining('tidak terlihat pada gambar ini'),
        findsOneWidget,
      );
    });

    testWidgets('switching mode clears the previous result', (tester) async {
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: FakeSpeechService(),
        detector: realDetector(),
      );
      await tapByKey(tester, CameraScreen.detectButtonKey);
      expect(find.byKey(CameraScreen.resultCardKey), findsOneWidget);

      await tapByKey(tester, CameraScreen.modeFindItemKey);

      expect(find.byKey(CameraScreen.resultCardKey), findsNothing);
    });

    testWidgets('keys and wallets are listed as unsupported', (tester) async {
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: FakeSpeechService(),
        detector: realDetector(),
      );

      await tapByKey(tester, CameraScreen.modeFindItemKey);

      expect(find.text(AppStrings.findUnsupportedNote), findsOneWidget);
      for (final target in findItemTargets) {
        expect(
          find.byKey(CameraScreen.findTargetKey(target.classKey)),
          findsOneWidget,
        );
      }
    });
  });

  group('specialist hazards', () {
    testWidgets('the panel explains what is not detected and runs nothing', (
      tester,
    ) async {
      final detector = realDetector();
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: FakeSpeechService(),
        detector: detector,
      );

      await tapByKey(tester, CameraScreen.modeHazardsKey);

      expect(find.byKey(CameraScreen.hazardsPanelKey), findsOneWidget);
      expect(find.text(AppStrings.potholeStatus), findsOneWidget);
      for (final item in unsupportedObjectsId) {
        expect(find.text('- $item'), findsOneWidget);
      }
      expect(find.byKey(CameraScreen.detectButtonKey), findsNothing);
      expect(detector.detectCalls, 0);
    });
  });

  group('camera permission and failure', () {
    testWidgets('a working camera shows the preview and a ready status', (
      tester,
    ) async {
      final camera = FakeCameraService();

      await pumpScreen(tester, camera: camera, speech: FakeSpeechService());

      expect(find.byKey(_fakePreviewKey), findsOneWidget);
      expect(find.text(AppStrings.cameraReadyTitle), findsOneWidget);
      expect(find.byKey(CameraScreen.retryButtonKey), findsNothing);
      expect(find.byType(CircularProgressIndicator), findsNothing);
      expect(camera.initializeCalls, 1);
    });

    testWidgets('denial shows a message, settings help and a retry button', (
      tester,
    ) async {
      final speech = FakeSpeechService();

      await pumpScreen(
        tester,
        camera: FakeCameraService(<Object?>[_denied]),
        speech: speech,
      );

      expect(tester.takeException(), isNull);
      expect(find.byType(CircularProgressIndicator), findsNothing);
      expect(find.byKey(_fakePreviewKey), findsNothing);
      expect(find.text(AppStrings.permissionDeniedTitle), findsOneWidget);
      expect(find.text(AppStrings.permissionDeniedMessage), findsOneWidget);
      expect(find.text(AppStrings.permissionSettingsHelp), findsOneWidget);
      expect(find.byKey(CameraScreen.retryButtonKey), findsOneWidget);
      expect(find.textContaining('CameraAccessDenied'), findsOneWidget);

      // Without a screen reader, the problem and the notice are spoken.
      expect(speech.spoken, hasLength(1));
      expect(speech.spoken.single, contains(AppStrings.permissionDeniedTitle));
      expect(speech.spoken.single, contains(AppStrings.safetyNotice));
    });

    testWidgets('retry after a denial recovers to the preview', (tester) async {
      final camera = FakeCameraService(<Object?>[_denied, null]);
      final speech = FakeSpeechService();
      await pumpScreen(tester, camera: camera, speech: speech);

      await tapByKey(tester, CameraScreen.retryButtonKey);

      expect(camera.initializeCalls, 2);
      expect(find.byKey(_fakePreviewKey), findsOneWidget);
      expect(find.text(AppStrings.cameraReadyTitle), findsOneWidget);
      expect(find.byKey(CameraScreen.retryButtonKey), findsNothing);
      expect(speech.spoken.last, '${AppStrings.cameraReadyTitle}.');
    });

    testWidgets('a second denial puts the Android settings steps first', (
      tester,
    ) async {
      final camera = FakeCameraService(<Object?>[_denied, _denied]);
      final speech = FakeSpeechService();
      await pumpScreen(tester, camera: camera, speech: speech);

      await tapByKey(tester, CameraScreen.retryButtonKey);

      expect(tester.takeException(), isNull);
      expect(find.text(AppStrings.permissionBlockedTitle), findsOneWidget);
      expect(find.text(AppStrings.permissionBlockedMessage), findsOneWidget);
      expect(find.text(AppStrings.permissionSettingsHelp), findsOneWidget);
      expect(find.byKey(CameraScreen.retryButtonKey), findsOneWidget);

      final helpTop = tester
          .getTopLeft(find.text(AppStrings.permissionSettingsHelp))
          .dy;
      final messageTop = tester
          .getTopLeft(find.text(AppStrings.permissionBlockedMessage))
          .dy;
      expect(helpTop, lessThan(messageTop));

      expect(speech.spoken.last, contains('Pengaturan Android'));
    });

    testWidgets('an unexpected error is shown with detail and a retry', (
      tester,
    ) async {
      await pumpScreen(
        tester,
        camera: FakeCameraService(<Object?>[StateError('boom')]),
        speech: FakeSpeechService(),
      );

      expect(tester.takeException(), isNull);
      expect(find.text(AppStrings.cameraErrorTitle), findsOneWidget);
      expect(find.textContaining('UnknownCameraError'), findsOneWidget);
      expect(find.textContaining('boom'), findsOneWidget);
      expect(find.byKey(CameraScreen.retryButtonKey), findsOneWidget);
    });

    testWidgets('a device with no camera gets its own message', (tester) async {
      await pumpScreen(
        tester,
        camera: FakeCameraService(<Object?>[
          const CameraFailure(CameraFailure.noCamera),
        ]),
        speech: FakeSpeechService(),
      );

      expect(find.text(AppStrings.noCameraTitle), findsOneWidget);
      expect(find.byKey(CameraScreen.retryButtonKey), findsOneWidget);
    });

    testWidgets('a failure after the camera opened is shown and recoverable', (
      tester,
    ) async {
      final camera = FakeCameraService(<Object?>[null, null]);
      await pumpScreen(tester, camera: camera, speech: FakeSpeechService());
      expect(find.byKey(_fakePreviewKey), findsOneWidget);

      camera.listener!(
        const CameraFailure(CameraFailure.runtimeError, 'Camera disconnected'),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(_fakePreviewKey), findsNothing);
      expect(find.text(AppStrings.cameraErrorTitle), findsOneWidget);
      expect(find.textContaining('Camera disconnected'), findsOneWidget);
      expect(camera.releaseCalls, greaterThanOrEqualTo(1));

      await tapByKey(tester, CameraScreen.retryButtonKey);

      expect(find.byKey(_fakePreviewKey), findsOneWidget);
    });
  });

  group('background and resume', () {
    testWidgets('going to the background releases the camera', (tester) async {
      final camera = FakeCameraService();
      await pumpScreen(tester, camera: camera, speech: FakeSpeechService());

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      await tester.pump();

      expect(camera.releaseCalls, 1);
      expect(camera.open, isFalse);

      // No frames are drawn while paused, so the screen is checked on the
      // way back, with the camera held in its opening state.
      camera.gate = Completer<void>();
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pump();

      expect(find.byKey(_fakePreviewKey), findsNothing);
      expect(find.text(AppStrings.cameraPreparingTitle), findsOneWidget);

      camera.gate!.complete();
      await tester.pumpAndSettle();
      expect(find.byKey(_fakePreviewKey), findsOneWidget);
    });

    testWidgets('coming back reopens the camera', (tester) async {
      final camera = FakeCameraService();
      await pumpScreen(tester, camera: camera, speech: FakeSpeechService());

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      await tester.pump();
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();

      expect(camera.initializeCalls, 2);
      expect(camera.open, isTrue);
      expect(find.byKey(_fakePreviewKey), findsOneWidget);
      expect(find.text(AppStrings.cameraReadyTitle), findsOneWidget);
    });

    testWidgets('coming back after a denial tries the camera again', (
      tester,
    ) async {
      final camera = FakeCameraService(<Object?>[_denied, null]);
      await pumpScreen(tester, camera: camera, speech: FakeSpeechService());
      expect(find.text(AppStrings.permissionDeniedTitle), findsOneWidget);

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      await tester.pump();
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();

      expect(camera.initializeCalls, 2);
      expect(find.byKey(_fakePreviewKey), findsOneWidget);
    });

    testWidgets('losing focus alone does not restart the camera', (
      tester,
    ) async {
      final camera = FakeCameraService();
      await pumpScreen(tester, camera: camera, speech: FakeSpeechService());

      // This is what a system dialog such as the permission prompt causes.
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.inactive);
      await tester.pump();
      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();

      expect(camera.initializeCalls, 1);
      expect(camera.releaseCalls, 0);
      expect(find.byKey(_fakePreviewKey), findsOneWidget);
    });

    testWidgets('a camera that opens after the app left is released again', (
      tester,
    ) async {
      final camera = FakeCameraService()..gate = Completer<void>();
      usePhoneScreen(tester);
      await tester.pumpWidget(
        screen(camera, FakeSpeechService(), FakeDetector()),
      );
      await tester.pump();
      expect(find.text(AppStrings.cameraPreparingTitle), findsOneWidget);

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.paused);
      await tester.pump();
      camera.gate!.complete();
      await tester.pump();
      await tester.pump();

      expect(tester.takeException(), isNull);
      expect(camera.open, isFalse);
      expect(find.byKey(_fakePreviewKey), findsNothing);

      tester.binding.handleAppLifecycleStateChanged(AppLifecycleState.resumed);
      await tester.pumpAndSettle();
      expect(find.byKey(_fakePreviewKey), findsOneWidget);
    });

    testWidgets('removing the screen while the camera is starting is safe', (
      tester,
    ) async {
      final camera = FakeCameraService()..gate = Completer<void>();
      final speech = FakeSpeechService();
      usePhoneScreen(tester);
      await tester.pumpWidget(screen(camera, speech, FakeDetector()));
      await tester.pump();

      await tester.pumpWidget(const MaterialApp(home: SizedBox.shrink()));
      camera.gate!.complete();
      await tester.pump();
      await tester.pump();

      expect(tester.takeException(), isNull);
      expect(camera.open, isFalse);
      expect(camera.listener, isNull);
      expect(speech.stopCalls, 1);
    });
  });

  group('speech failures', () {
    testWidgets('unavailable speech is reported and nothing is spoken', (
      tester,
    ) async {
      final speech = FakeSpeechService()..initializeResult = false;

      await pumpScreen(tester, camera: FakeCameraService(), speech: speech);

      expect(tester.takeException(), isNull);
      expect(find.byKey(CameraScreen.speechNoticeKey), findsOneWidget);
      expect(find.text(AppStrings.speechUnavailable), findsOneWidget);
      expect(speech.spoken, isEmpty);
    });

    testWidgets('a speech engine that throws on start-up does not crash', (
      tester,
    ) async {
      final speech = FakeSpeechService()..throwOnInitialize = true;

      await pumpScreen(tester, camera: FakeCameraService(), speech: speech);

      expect(tester.takeException(), isNull);
      expect(find.text(AppStrings.speechUnavailable), findsOneWidget);
    });

    testWidgets('a speech engine that throws while speaking does not crash', (
      tester,
    ) async {
      final speech = FakeSpeechService()..throwOnSpeak = true;
      await pumpScreen(tester, camera: FakeCameraService(), speech: speech);

      await tapByKey(tester, CameraScreen.detectButtonKey);

      expect(tester.takeException(), isNull);
      expect(find.text(AppStrings.speechUnavailable), findsOneWidget);
      // The result is still shown on screen.
      expect(find.text(AppStrings.simulatedResultHeading), findsOneWidget);
    });

    testWidgets('the notice clears once speech works again', (tester) async {
      final speech = FakeSpeechService()..speakResult = false;
      await pumpScreen(tester, camera: FakeCameraService(), speech: speech);
      expect(find.text(AppStrings.speechUnavailable), findsOneWidget);

      speech.speakResult = true;
      await tapByKey(tester, CameraScreen.detectButtonKey);

      expect(find.text(AppStrings.speechUnavailable), findsNothing);
    });
  });

  group('accessibility', () {
    testWidgets('controls have screen-reader labels', (tester) async {
      final handle = tester.ensureSemantics();
      await pumpScreen(
        tester,
        camera: FakeCameraService(<Object?>[_denied]),
        speech: FakeSpeechService(),
      );

      for (final label in <String>[
        AppStrings.simulateButtonSemantics,
        AppStrings.retryButtonSemantics,
        AppStrings.modeNavigationSemantics,
        AppStrings.modeFindItemSemantics,
        AppStrings.modeHazardsSemantics,
      ]) {
        expect(find.bySemanticsLabel(label), findsOneWidget, reason: label);
      }

      handle.dispose();
    });

    testWidgets('the selected mode and item are exposed as selected', (
      tester,
    ) async {
      final handle = tester.ensureSemantics();
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: FakeSpeechService(),
        detector: realDetector(),
      );

      expect(
        tester
            .getSemantics(
              find.bySemanticsLabel(AppStrings.modeNavigationSemantics),
            )
            .flagsCollection
            .isSelected,
        Tristate.isTrue,
      );
      await tapByKey(tester, CameraScreen.modeFindItemKey);
      await tapByKey(tester, CameraScreen.findTargetKey('cup'));

      expect(
        tester
            .getSemantics(
              find.bySemanticsLabel(AppStrings.modeFindItemSemantics),
            )
            .flagsCollection
            .isSelected,
        Tristate.isTrue,
      );
      expect(
        tester
            .getSemantics(
              find.bySemanticsLabel(AppStrings.modeNavigationSemantics),
            )
            .flagsCollection
            .isSelected,
        Tristate.isFalse,
      );
      expect(
        tester
            .getSemantics(find.bySemanticsLabel('Cangkir atau gelas'))
            .flagsCollection
            .isSelected,
        Tristate.isTrue,
      );
      expect(
        tester
            .getSemantics(find.bySemanticsLabel('Botol'))
            .flagsCollection
            .isSelected,
        Tristate.isFalse,
      );

      handle.dispose();
    });

    testWidgets('the preview has a screen-reader label', (tester) async {
      final handle = tester.ensureSemantics();
      await pumpScreen(
        tester,
        camera: FakeCameraService(),
        speech: FakeSpeechService(),
      );

      expect(
        find.bySemanticsLabel(AppStrings.previewSemantics),
        findsOneWidget,
      );

      handle.dispose();
    });

    testWidgets('the camera status and results are live regions', (
      tester,
    ) async {
      final handle = tester.ensureSemantics();
      await pumpScreen(
        tester,
        camera: FakeCameraService(<Object?>[_denied]),
        speech: FakeSpeechService(),
      );

      expect(
        tester
            .getSemantics(find.byKey(CameraScreen.cameraStatusKey))
            .flagsCollection
            .isLiveRegion,
        isTrue,
      );

      await tapByKey(tester, CameraScreen.detectButtonKey);
      expect(
        tester
            .getSemantics(find.byKey(CameraScreen.resultCardKey))
            .flagsCollection
            .isLiveRegion,
        isTrue,
      );

      handle.dispose();
    });

    testWidgets('buttons are at least 48 by 48 logical pixels', (tester) async {
      await pumpScreen(
        tester,
        camera: FakeCameraService(<Object?>[_denied]),
        speech: FakeSpeechService(),
        detector: realDetector(),
      );

      final keys = <Key>[
        CameraScreen.retryButtonKey,
        CameraScreen.detectButtonKey,
        CameraScreen.modeNavigationKey,
        CameraScreen.modeFindItemKey,
        CameraScreen.modeHazardsKey,
      ];
      for (final key in keys) {
        final size = tester.getSize(find.byKey(key));
        expect(size.height, greaterThanOrEqualTo(48), reason: '$key');
        expect(size.width, greaterThanOrEqualTo(48), reason: '$key');
      }
      await tapByKey(tester, CameraScreen.modeFindItemKey);
      for (final target in findItemTargets) {
        final size = tester.getSize(
          find.byKey(CameraScreen.findTargetKey(target.classKey)),
        );
        expect(size.height, greaterThanOrEqualTo(48), reason: target.classKey);
        expect(size.width, greaterThanOrEqualTo(48), reason: target.classKey);
      }
    });

    testWidgets('with a screen reader, failures are not spoken twice', (
      tester,
    ) async {
      tester.platformDispatcher.accessibilityFeaturesTestValue =
          const FakeAccessibilityFeatures(accessibleNavigation: true);
      addTearDown(
        tester.platformDispatcher.clearAccessibilityFeaturesTestValue,
      );
      final speech = FakeSpeechService();

      await pumpScreen(
        tester,
        camera: FakeCameraService(<Object?>[_denied]),
        speech: speech,
        detector: unavailableDetector(),
      );

      // The live regions announce the failures; the app only adds the notice.
      expect(speech.spoken, <String>[AppStrings.safetyNotice]);
    });

    testWidgets('the layout holds at 200 percent text size in every mode', (
      tester,
    ) async {
      tester.platformDispatcher.textScaleFactorTestValue = 2.0;
      addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);

      await pumpScreen(
        tester,
        camera: FakeCameraService(<Object?>[_denied, _denied]),
        speech: FakeSpeechService(),
      );
      await tapByKey(tester, CameraScreen.retryButtonKey);
      await tapByKey(tester, CameraScreen.detectButtonKey);
      expect(find.text(AppStrings.simulatedResultHeading), findsOneWidget);
      await tapByKey(tester, CameraScreen.modeFindItemKey);
      await tapByKey(tester, CameraScreen.modeHazardsKey);

      expect(tester.takeException(), isNull);
      expect(find.text(AppStrings.safetyNotice), findsOneWidget);
    });
  });

  group('layout: the camera preview stays the main area', () {
    Future<void> pumpSized(
      WidgetTester tester,
      Size physical,
      double ratio,
      FakeDetector detector, {
      CameraService? camera,
    }) async {
      tester.view.physicalSize = physical;
      tester.view.devicePixelRatio = ratio;
      addTearDown(tester.view.reset);
      await tester.pumpWidget(
        screen(camera ?? FakeCameraService(), FakeSpeechService(), detector),
      );
      await tester.pumpAndSettle();
    }

    Rect previewRect(WidgetTester tester) =>
        tester.getRect(find.byKey(CameraScreen.cameraPreviewKey));

    void expectNoOverlap(WidgetTester tester, Key key) {
      final finder = find.byKey(key);
      if (finder.evaluate().isEmpty) {
        return;
      }
      var r = tester.getRect(finder);
      // A widget inside a scrolling panel is clipped by that panel: only
      // its visible part counts.
      final scrollable = find.ancestor(
        of: finder,
        matching: find.byType(Scrollable),
      );
      if (scrollable.evaluate().isNotEmpty) {
        r = r.intersect(tester.getRect(scrollable.first));
        if (r.width <= 0 || r.height <= 0) {
          return;
        }
      }
      final p = previewRect(tester);
      expect(r.overlaps(p), isFalse, reason: '$key overlaps the preview');
    }

    // Minimum preview shares under the test font (Ahem), whose glyphs are
    // much wider than real fonts, so text takes more room here than on a
    // phone. On the emulator with real fonts the preview took about half of
    // a 1080x2400 screen (obsidian note 28).
    for (final c in <(String, Size, double, double)>[
      ('phone 411x914 dp', const Size(1080, 2400), 2.625, 0.40),
      ('short phone 360x640 dp', const Size(720, 1280), 2.0, 0.28),
    ]) {
      testWidgets('portrait ${c.$1}: preview keeps a large share and no '
          'control covers it', (tester) async {
        final detector = realDetector(
          objects: [obj('chair', 0.9, 0.1), obj('person', 0.8, 0.5)],
        );
        await pumpSized(tester, c.$2, c.$3, detector);
        final screenH =
            tester.view.physicalSize.height / tester.view.devicePixelRatio;

        // Navigation with a result shown.
        await tapByKey(tester, CameraScreen.detectButtonKey);
        expect(find.byKey(CameraScreen.resultCardKey), findsOneWidget);
        // ignore: avoid_print
        print(
          'layout ${c.$1}: preview ${previewRect(tester).height.toStringAsFixed(0)} dp '
          'of ${screenH.toStringAsFixed(0)} dp '
          '(${(100 * previewRect(tester).height / screenH).toStringAsFixed(0)}%) '
          'in Navigation with a result',
        );
        expect(previewRect(tester).height / screenH, greaterThan(c.$4));
        // The mode buttons are pinned above the scrolling part of the panel,
        // so a result never scrolls them out of reach.
        expect(
          find.ancestor(
            of: find.byKey(CameraScreen.modeNavigationKey),
            matching: find.byType(Scrollable),
          ),
          findsNothing,
        );
        for (final k in <Key>[
          CameraScreen.detectButtonKey,
          CameraScreen.modeNavigationKey,
          CameraScreen.resultCardKey,
          CameraScreen.safetyNoticeKey,
          CameraScreen.autoScanKey,
        ]) {
          expectNoOverlap(tester, k);
        }

        // Find My Item with the item row.
        await tapByKey(tester, CameraScreen.modeFindItemKey);
        await tapByKey(tester, CameraScreen.findTargetKey('book'));
        // ignore: avoid_print
        print(
          'layout ${c.$1}: preview '
          '${(100 * previewRect(tester).height / screenH).toStringAsFixed(0)}% '
          'in Find My Item',
        );
        expect(previewRect(tester).height / screenH, greaterThan(c.$4));
        expectNoOverlap(tester, CameraScreen.findTargetKey('book'));
        expectNoOverlap(tester, CameraScreen.detectButtonKey);
        // Items appear only in Find My Item.
        await tapByKey(tester, CameraScreen.modeNavigationKey);
        expect(find.byKey(CameraScreen.findTargetKey('book')), findsNothing);
        expect(tester.takeException(), isNull);
      });
    }

    testWidgets('landscape: preview on one side, controls on the other', (
      tester,
    ) async {
      await pumpSized(
        tester,
        const Size(2400, 1080),
        2.625,
        realDetector(objects: [obj('chair', 0.9, 0.1)]),
      );
      await tapByKey(tester, CameraScreen.detectButtonKey);
      final screenW =
          tester.view.physicalSize.width / tester.view.devicePixelRatio;
      // ignore: avoid_print
      print(
        'layout landscape: preview width '
        '${(100 * previewRect(tester).width / screenW).toStringAsFixed(0)}%',
      );
      expect(previewRect(tester).width / screenW, greaterThan(0.5));
      expectNoOverlap(tester, CameraScreen.detectButtonKey);
      expectNoOverlap(tester, CameraScreen.resultCardKey);
      expectNoOverlap(tester, CameraScreen.modeNavigationKey);
      expect(tester.takeException(), isNull);
    });

    testWidgets('the test-image marker stays visible outside the preview', (
      tester,
    ) async {
      await pumpSized(
        tester,
        const Size(720, 1280),
        2.0,
        realDetector(),
        camera: FakeCameraService(null, 'GAMBAR UJI — BUKAN KAMERA LANGSUNG'),
      );
      expect(find.byKey(CameraScreen.inputDisclosureKey), findsOneWidget);
      expectNoOverlap(tester, CameraScreen.inputDisclosureKey);
    });

    testWidgets('short phone at 200 percent text: no overflow, preview kept', (
      tester,
    ) async {
      tester.platformDispatcher.textScaleFactorTestValue = 2.0;
      addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
      await pumpSized(
        tester,
        const Size(720, 1280),
        2.0,
        realDetector(objects: [obj('chair', 0.9, 0.1)]),
      );
      await tapByKey(tester, CameraScreen.detectButtonKey);
      await tapByKey(tester, CameraScreen.modeFindItemKey);
      expect(tester.takeException(), isNull);
      // ignore: avoid_print
      print(
        'layout short phone, 200% text: preview '
        '${previewRect(tester).height.toStringAsFixed(0)} dp of 640 dp',
      );
      expect(previewRect(tester).height, greaterThan(640 * 0.2));
    });
  });
}
