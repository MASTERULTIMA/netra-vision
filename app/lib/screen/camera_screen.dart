import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import '../core/app_strings.dart';
import '../core/recognition_text.dart';
import '../detection/class_catalog.dart';
import '../detection/detection_types.dart';
import '../detection/latest_frame_gate.dart';
import '../detection/object_detector.dart';
import '../explain/fact_gate.dart';
import '../models/camera_status.dart';
import '../services/camera_service.dart';
import '../services/speech_service.dart';

/// The three user-selectable modes. They share one detector but filter and
/// phrase its output differently.
enum AppMode { navigation, findItem, hazards }

class CameraScreen extends StatefulWidget {
  const CameraScreen({
    super.key,
    required this.cameraService,
    required this.detector,
    required this.speechService,
    this.autoScanInterval = const Duration(seconds: 3),
    this.onOpenNavigationDemo,
  });

  static const Key demoBannerKey = Key('demo_banner');
  static const Key inputDisclosureKey = Key('input_disclosure');
  static const Key baselineBannerKey = Key('baseline_banner');
  static const Key detectorStatusKey = Key('detector_status');
  static const Key safetyNoticeKey = Key('safety_notice');
  static const Key cameraStatusKey = Key('camera_status');
  static const Key cameraPreviewKey = Key('camera_preview');
  static const Key retryButtonKey = Key('retry_button');
  static const Key detectButtonKey = Key('detect_button');
  static const Key resultCardKey = Key('result_card');
  static const Key speechNoticeKey = Key('speech_notice');
  static const Key scanNoticeKey = Key('scan_notice');
  static const Key modeNavigationKey = Key('mode_navigation');
  static const Key modeFindItemKey = Key('mode_find_item');
  static const Key modeHazardsKey = Key('mode_hazards');
  static const Key autoScanKey = Key('auto_scan');
  static const Key hazardsPanelKey = Key('hazards_panel');
  static const Key navigationDemoButtonKey = Key('navigation_demo_button');

  static Key findTargetKey(String classKey) => Key('find_target_$classKey');

  final CameraService cameraService;
  final ObjectDetector detector;
  final SpeechService speechService;

  /// Interval between automatic navigation scans when enabled.
  final Duration autoScanInterval;

  /// ENGINEERING PROTOTYPE, debug/profile builds only: opens the visual
  /// navigation demo for the team. Null hides the entry (release builds).
  /// Opens the debug navigation demo. The camera is released before it is
  /// called and reopened when the returned future completes.
  final Future<void> Function()? onOpenNavigationDemo;

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _ScanRequest {
  const _ScanRequest(
    this.mode,
    this.target,
    this.generation, {
    this.auto = false,
  });

  final AppMode mode;
  final FindItemTarget? target;
  final int generation;
  final bool auto;
}

class _CameraScreenState extends State<CameraScreen>
    with WidgetsBindingObserver {
  late final CameraService _camera;
  late final ObjectDetector _detector;
  late final SpeechService _speech;
  late final LatestFrameGate<_ScanRequest> _gate;

  CameraStatus _status = const CameraStatus.initializing();

  AppMode _mode = AppMode.navigation;
  FindItemTarget? _target;

  bool _scanning = false;
  bool _speechAvailable = true;

  DetectionResult? _result;
  AppMode? _resultMode;
  FindItemOutcome? _findOutcome;
  String? _notice;
  String? _lastSpokenScan;

  /// Whether the shown result contains a match (only then is it spoken and
  /// announced to screen readers).
  bool _resultHasMatch = false;
  final GlobalKey _resultCardAnchor = GlobalKey();

  bool _autoScan = false;
  Timer? _autoTimer;

  /// Incremented whenever in-flight scan results must be ignored.
  int _scanGeneration = 0;

  /// Permission denials seen so far in this session.
  int _permissionDenials = 0;

  /// Incremented whenever an in-flight camera attempt must be ignored.
  int _cameraGeneration = 0;

  /// True between the app leaving the screen and coming back.
  bool _backgrounded = false;
  bool _inNavigationDemo = false;

  Future<void>? _pendingCameraStart;

  @override
  void initState() {
    super.initState();

    _camera = widget.cameraService;
    _detector = widget.detector;
    _speech = widget.speechService;
    _gate = LatestFrameGate<_ScanRequest>(_processScan);

    WidgetsBinding.instance.addObserver(this);
    _camera.setErrorListener(_handleCameraRuntimeFailure);

    unawaited(_startUp());
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _stopAutoScan();
    _gate.close();
    _scanGeneration += 1;
    _camera.setErrorListener(null);
    _cameraGeneration += 1;
    unawaited(_releaseCamera());
    unawaited(_stopSpeech());
    unawaited(_disposeDetector());
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.paused) {
      // The app is no longer visible: stop scanning and give the camera back.
      _backgrounded = true;
      _stopAutoScan();
      _gate.clearPending();
      _scanGeneration += 1;
      _cameraGeneration += 1;
      unawaited(_releaseCamera());
      if (mounted) {
        setState(() {
          _autoScan = false;
          _scanning = false;
          if (_status.isReady) {
            _status = const CameraStatus.initializing();
          }
        });
      }
    } else if (state == AppLifecycleState.resumed && _backgrounded) {
      if (_inNavigationDemo) {
        // The demo screen owns the camera while it is open.
        _backgrounded = false;
        return;
      }
      // Back in front: reopen the camera. This also retries after the user
      // has granted the permission in Android settings.
      _backgrounded = false;
      unawaited(_startCameraAndAnnounce(announceReady: false));
    }
  }

  bool get _screenReaderActive =>
      MediaQuery.maybeOf(context)?.accessibleNavigation ?? false;

  bool get _detectorReady => _detector.state == DetectorState.ready;

  bool get _detectorSettled =>
      _detector.state != DetectorState.uninitialized &&
      _detector.state != DetectorState.loading;

  Future<void> _startUp() async {
    final speechReady = _initializeSpeech();
    final detectorReady = _loadDetector();
    await _startCamera();
    await detectorReady;
    await speechReady;
    if (!mounted || !_speechAvailable) {
      return;
    }

    // One utterance at start-up: problems first, then the notice.
    final parts = <String>[
      if (_status.isFailure && !_screenReaderActive) _status.spokenSummary,
      if (_detectorSettled && !_detectorReady && !_screenReaderActive)
        '${AppStrings.detectorUnavailableTitle}. '
            '${detectorUnavailableMessage(_detector.failure)}',
      AppStrings.safetyNotice,
    ];
    await _speak(parts.join(' '));
  }

  Future<void> _loadDetector() async {
    try {
      await _detector.load();
    } catch (_) {
      // load() reports through state; a throwing implementation is treated
      // as unavailable below.
    }
    if (!kReleaseMode) {
      debugPrint(
        'NETRA_DETECTOR id=${_detector.id} kind=${_detector.kind.name} '
        'state=${_detector.state.name} failure=${_detector.failure}',
      );
    }
    if (mounted) {
      setState(() {});
    }
  }

  Future<void> _disposeDetector() async {
    try {
      await _detector.dispose();
    } catch (_) {
      // Best effort.
    }
  }

  Future<void> _initializeSpeech() async {
    var available = false;
    try {
      available = await _speech.initialize();
    } catch (_) {
      available = false;
    }
    if (!mounted) {
      return;
    }
    if (available != _speechAvailable) {
      setState(() {
        _speechAvailable = available;
      });
    }
  }

  Future<void> _startCameraAndAnnounce({required bool announceReady}) async {
    await _startCamera();
    if (!mounted || _backgrounded || _screenReaderActive) {
      // With a screen reader running, the status panel is a live region and
      // is announced by the screen reader itself.
      return;
    }
    if (_status.isFailure) {
      await _speak(_status.spokenSummary);
    } else if (_status.isReady && announceReady) {
      await _speak('${AppStrings.cameraReadyTitle}.');
    }
  }

  /// Starts a camera attempt. Attempts never overlap: a new one waits for the
  /// previous one to finish.
  Future<void> _startCamera() {
    final previous = _pendingCameraStart;
    final generation = ++_cameraGeneration;
    final attempt = _runCameraStart(generation, previous);
    _pendingCameraStart = attempt;
    return attempt;
  }

  Future<void> _runCameraStart(int generation, Future<void>? previous) async {
    if (previous != null) {
      await previous;
    }
    if (!mounted || generation != _cameraGeneration) {
      return;
    }
    if (!_status.isInitializing) {
      setState(() {
        _status = const CameraStatus.initializing();
      });
    }

    CameraFailure? failure;
    try {
      await _camera.initialize();
    } on CameraFailure catch (error) {
      failure = error;
    } catch (error) {
      failure = CameraFailure(CameraFailure.unknown, error.toString());
    }

    if (!mounted) {
      // dispose() has already asked for the camera to be released.
      await _releaseCamera();
      return;
    }
    if (generation != _cameraGeneration || _backgrounded) {
      // The app left the screen, or a newer attempt was requested, while this
      // one was running. Do not show its result.
      if (_backgrounded) {
        await _releaseCamera();
      }
      return;
    }

    if (failure == null) {
      _permissionDenials = 0;
      setState(() {
        _status = const CameraStatus.ready();
      });
      return;
    }

    final status = CameraStatus.fromFailure(
      failure,
      priorPermissionDenials: _permissionDenials,
    );
    if (failure.isPermissionDenial) {
      _permissionDenials += 1;
    }
    setState(() {
      _status = status;
    });
  }

  void _handleCameraRuntimeFailure(CameraFailure failure) {
    if (!mounted || _backgrounded) {
      return;
    }
    _stopAutoScan();
    _cameraGeneration += 1;
    unawaited(_releaseCamera());
    final status = CameraStatus.fromFailure(failure);
    setState(() {
      _autoScan = false;
      _status = status;
    });
    if (!_screenReaderActive) {
      unawaited(_speak(status.spokenSummary));
    }
  }

  /// Gives the camera to the navigation demo and takes it back afterwards.
  Future<void> _openNavigationDemo() async {
    final open = widget.onOpenNavigationDemo;
    if (open == null || _inNavigationDemo) return;
    _inNavigationDemo = true;
    _stopAutoScan();
    _gate.clearPending();
    _scanGeneration += 1;
    _cameraGeneration += 1;
    await _releaseCamera();
    if (mounted) {
      setState(() {
        _autoScan = false;
        _scanning = false;
        _status = const CameraStatus.initializing();
      });
    }
    try {
      await open();
    } finally {
      _inNavigationDemo = false;
      if (mounted && !_backgrounded) {
        unawaited(_startCameraAndAnnounce(announceReady: false));
      }
    }
  }

  Future<void> _releaseCamera() async {
    try {
      await _camera.release();
    } catch (_) {
      // Releasing is best effort.
    }
  }

  Future<void> _stopSpeech() async {
    try {
      await _speech.stop();
    } catch (_) {
      // Stopping is best effort.
    }
  }

  Future<void> _speak(String text) async {
    var spoken = false;
    try {
      spoken = await _speech.speak(text);
    } catch (_) {
      spoken = false;
    }
    if (!mounted) {
      return;
    }
    if (spoken != _speechAvailable) {
      setState(() {
        _speechAvailable = spoken;
      });
    }
  }

  // ---------------------------------------------------------------- modes

  void _selectMode(AppMode mode) {
    if (mode == _mode) {
      return;
    }
    _stopAutoScan();
    _gate.clearPending();
    _scanGeneration += 1;
    setState(() {
      _mode = mode;
      _autoScan = false;
      _scanning = false;
      _notice = null;
      _result = null;
      _findOutcome = null;
      _lastSpokenScan = null;
    });
    if (!_screenReaderActive) {
      unawaited(_speak('${AppStrings.modeChangedPrefix} ${_modeName(mode)}.'));
    }
  }

  void _selectTarget(FindItemTarget target) {
    // A scan still running for the previous target must not be reported as
    // the answer for the new one.
    _gate.clearPending();
    _scanGeneration += 1;
    setState(() {
      _scanning = false;
      _target = target;
      _notice = null;
      _findOutcome = null;
      _result = null;
    });
    if (!_screenReaderActive) {
      unawaited(_speak('${target.nameId} ${AppStrings.selectedSuffix}.'));
    }
  }

  static String _modeName(AppMode mode) {
    switch (mode) {
      case AppMode.navigation:
        return 'Navigasi';
      case AppMode.findItem:
        return 'Cari Barang';
      case AppMode.hazards:
        return 'Bahaya Khusus';
    }
  }

  // ---------------------------------------------------------------- scans

  void _requestScan({bool auto = false}) {
    if (_mode == AppMode.hazards) {
      return;
    }
    if (_mode == AppMode.findItem && _target == null) {
      setState(() {
        _notice = AppStrings.findNoTarget;
      });
      unawaited(_speak(AppStrings.findNoTarget));
      return;
    }
    _gate.submit(_ScanRequest(_mode, _target, _scanGeneration, auto: auto));
  }

  bool _stale(_ScanRequest request) =>
      !mounted || _backgrounded || request.generation != _scanGeneration;

  Future<void> _processScan(_ScanRequest request) async {
    if (_stale(request)) {
      return;
    }
    if (request.auto && !_canAutoScan) {
      // Conditions changed (for example the camera is reopening): stop
      // automatic scanning quietly instead of reporting each missed scan.
      _stopAutoScan();
      setState(() {
        _autoScan = false;
      });
      return;
    }
    setState(() {
      _scanning = true;
      if (!request.auto) {
        _notice = null;
      }
    });
    try {
      await _scan(request);
    } finally {
      if (mounted) {
        setState(() {
          _scanning = false;
        });
      }
    }
  }

  Future<void> _scan(_ScanRequest request) async {
    final simulated = _detector.kind == DetectorKind.simulation;
    if (request.mode == AppMode.findItem && simulated) {
      await _showScanNotice(AppStrings.findNeedsRealDetector);
      return;
    }
    if (!_detectorReady) {
      await _showScanNotice(detectorUnavailableMessage(_detector.failure));
      return;
    }

    final scanClock = Stopwatch()..start();
    var captureTime = Duration.zero;
    DetectorInput input;
    if (simulated) {
      // The simulation ignores the image; no photo is taken.
      input = DetectorInput.encoded(Uint8List(0));
    } else {
      if (!_status.isReady) {
        await _showScanNotice(AppStrings.cameraNotReadyForScan);
        return;
      }
      try {
        input = DetectorInput.encoded(await _camera.capture());
        captureTime = scanClock.elapsed;
      } catch (_) {
        if (!_stale(request)) {
          await _showScanNotice(AppStrings.captureFailed);
        }
        return;
      }
    }
    if (_stale(request)) {
      return;
    }

    DetectionResult result;
    try {
      result = await _detector.detect(input);
    } catch (e) {
      if (!kReleaseMode) {
        debugPrint('NETRA_SCAN error ${_detector.id}: $e');
      }
      if (!_stale(request)) {
        await _showScanNotice(AppStrings.detectionFailed);
      }
      return;
    }
    if (_stale(request)) {
      return;
    }

    String summary;
    FindItemOutcome? outcome;
    if (request.mode == AppMode.findItem) {
      outcome = matchFindItem(result, request.target!);
      summary = findItemSpokenSummary(outcome);
    } else {
      summary = navigationSpokenSummary(result);
    }
    // Every scan sentence is checked against the verified facts of this scan
    // (no safety claim, no direction, no object the detector did not report).
    final facts = VerifiedFacts.fromResult(
      result,
      allowedKeys: request.mode == AppMode.findItem
          ? request.target!.classKeys
          : navigationClassKeys,
      target: request.target,
    );
    final gate = checkSpokenScanText(summary, facts);
    if (!gate.passed) {
      if (!kReleaseMode) {
        debugPrint('NETRA_GATE rejected "$summary": ${gate.problems}');
      }
      summary = AppStrings.scanTextWithheld;
    }
    // Speech policy: only a real match is spoken. When nothing from the
    // mode's list was detected (or the chosen item is not in the picture),
    // the result card shows that, but nothing is said: an empty scan is not
    // evidence that something is absent. Problems that stop a scan (camera,
    // permission, detector, failed checks) are still spoken elsewhere.
    final hasMatch =
        result.isSimulated ||
        (request.mode == AppMode.findItem
            ? outcome!.found
            : navigationItems(result).isNotEmpty);
    setState(() {
      _result = result;
      _resultMode = request.mode;
      _findOutcome = outcome;
      _resultHasMatch = hasMatch;
      _notice = null;
    });
    _logScan(result, captureTime, scanClock.elapsed, request);
    _revealResultCard();
    if (!hasMatch) {
      // Remember the silent outcome, so the same object is announced again
      // when it reappears in a later automatic scan.
      _lastSpokenScan = summary;
      return;
    }
    final disclosure = _camera.inputDisclosure;
    if (disclosure != null) {
      summary = '$disclosure. $summary';
    }
    // Automatic scans only speak when the summary changes.
    if (!request.auto || summary != _lastSpokenScan) {
      _lastSpokenScan = summary;
      await _speak(summary);
    }
  }

  /// Scrolls the result card into view when it is below the visible part of
  /// the screen (on a phone it otherwise stays hidden under the scan button).
  void _revealResultCard() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      final ctx = _resultCardAnchor.currentContext;
      if (!mounted || ctx == null) {
        return;
      }
      unawaited(
        Scrollable.ensureVisible(
          ctx,
          duration: const Duration(milliseconds: 200),
          alignmentPolicy: ScrollPositionAlignmentPolicy.keepVisibleAtEnd,
        ),
      );
    });
  }

  /// Local diagnostic line (debug and profile builds only; never sent off the
  /// device): detector, image size, every object with its box, and timings.
  ///
  /// Times: `capture_ms` camera photo; `inference_ms` model only;
  /// `detect_ms` decode + preprocess + inference + decoding;
  /// `scan_ms` from the start of the scan to the result on screen (before
  /// speech). These are measurements of the device the app runs on.
  void _logScan(
    DetectionResult r,
    Duration capture,
    Duration scan,
    _ScanRequest request,
  ) {
    if (kReleaseMode) {
      return;
    }
    final objects = r.objects
        .map(
          (o) =>
              '${o.classKey}:${o.confidence.toStringAsFixed(3)}'
              '@${o.box.left.toStringAsFixed(3)},${o.box.top.toStringAsFixed(3)},'
              '${o.box.right.toStringAsFixed(3)},${o.box.bottom.toStringAsFixed(3)}',
        )
        .join(' ');
    debugPrint(
      'NETRA_SCAN source=${_camera.runtimeType} '
      'mode=${request.mode.name} auto=${request.auto} '
      'detector=${r.detectorId} kind=${r.kind.name} '
      'image=${r.imageWidth}x${r.imageHeight} exif=${r.exifOrientation} '
      'capture_ms=${capture.inMilliseconds} '
      'inference_ms=${r.inferenceTime.inMilliseconds} '
      'detect_ms=${r.totalTime.inMilliseconds} '
      'scan_ms=${scan.inMilliseconds} n=${r.objects.length} $objects',
    );
  }

  Future<void> _showScanNotice(String text) async {
    if (!mounted) {
      return;
    }
    setState(() {
      _notice = text;
    });
    if (!_screenReaderActive) {
      await _speak(text);
    }
  }

  void _setAutoScan(bool enabled) {
    if (enabled == _autoScan) {
      return;
    }
    setState(() {
      _autoScan = enabled;
    });
    if (enabled) {
      _lastSpokenScan = null;
      _autoTimer = Timer.periodic(
        widget.autoScanInterval,
        (_) => _requestScan(auto: true),
      );
      _requestScan(auto: true);
    } else {
      _stopAutoScan();
      _gate.clearPending();
    }
  }

  void _stopAutoScan() {
    _autoTimer?.cancel();
    _autoTimer = null;
  }

  bool get _canAutoScan =>
      _mode == AppMode.navigation &&
      _detectorReady &&
      _detector.kind != DetectorKind.simulation &&
      _status.isReady;

  // ---------------------------------------------------------------- build

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      body: SafeArea(
        child: LayoutBuilder(
          builder: (context, constraints) {
            final landscape = constraints.maxWidth > constraints.maxHeight;
            return landscape
                ? _landscapeLayout(constraints)
                : _portraitLayout(constraints);
          },
        ),
      ),
    );
  }

  /// Portrait: slim top strip, the camera preview as the main area, then a
  /// separate control panel (scrolls when it needs more than its share) and
  /// the scan button. Nothing is drawn on top of the camera image.
  Widget _portraitLayout(BoxConstraints c) {
    final h = c.maxHeight;
    // The control panel never takes more than this share of the screen, so
    // the preview keeps most of the height even on short phones.
    final panelShare = _mode == AppMode.hazards ? 0.45 : 0.30;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        ConstrainedBox(
          // Room for the full safety notice even on short phones.
          constraints: BoxConstraints(maxHeight: h * 0.20),
          child: SingleChildScrollView(
            child: _HeaderPanel(
              detector: _detector,
              onOpenNavigationDemo: widget.onOpenNavigationDemo == null
                  ? null
                  : _openNavigationDemo,
            ),
          ),
        ),
        ..._disclosureStrip(),
        Expanded(child: _previewArea()),
        ConstrainedBox(
          constraints: BoxConstraints(maxHeight: h * panelShare),
          child: _controlPanel(),
        ),
        if (_mode != AppMode.hazards) _scanButton(),
      ],
    );
  }

  /// Landscape: preview on the left, controls and the scan button on the
  /// right.
  Widget _landscapeLayout(BoxConstraints c) {
    final panelWidth = (c.maxWidth * 0.42).clamp(280.0, 460.0);
    return Row(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              ..._disclosureStrip(),
              Expanded(child: _previewArea()),
            ],
          ),
        ),
        SizedBox(
          width: panelWidth,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              ColoredBox(
                color: _panelColor,
                child: Padding(
                  padding: const EdgeInsets.fromLTRB(12, 8, 12, 0),
                  child: _ModeSelector(mode: _mode, onSelected: _selectMode),
                ),
              ),
              Expanded(
                child: DecoratedBox(
                  decoration: const BoxDecoration(color: _panelColor),
                  child: SingleChildScrollView(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: [
                        _HeaderPanel(
                          detector: _detector,
                          onOpenNavigationDemo:
                              widget.onOpenNavigationDemo == null
                              ? null
                              : _openNavigationDemo,
                        ),
                        _controlColumn(),
                      ],
                    ),
                  ),
                ),
              ),
              if (_mode != AppMode.hazards) _scanButton(),
            ],
          ),
        ),
      ],
    );
  }

  List<Widget> _disclosureStrip() {
    final disclosure = _camera.inputDisclosure;
    if (disclosure == null) {
      return const <Widget>[];
    }
    return [
      Container(
        key: CameraScreen.inputDisclosureKey,
        color: Colors.orange.shade800,
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
        child: Semantics(
          liveRegion: true,
          child: Text(
            disclosure,
            textAlign: TextAlign.center,
            style: const TextStyle(
              color: Colors.white,
              fontSize: 16,
              fontWeight: FontWeight.bold,
            ),
          ),
        ),
      ),
    ];
  }

  /// The camera image, shown whole (letterboxed) so that what is on screen is
  /// what a scan analyses. Without a ready camera there is no image, so the
  /// full camera status (permission help, retry) is shown in this area.
  Widget _previewArea() {
    if (_status.isReady) {
      return ClipRect(
        child: ColoredBox(
          color: Colors.black,
          child: Semantics(
            key: CameraScreen.cameraPreviewKey,
            label: AppStrings.previewSemantics,
            image: true,
            child: ExcludeSemantics(
              child: Center(child: _camera.buildPreview()),
            ),
          ),
        ),
      );
    }
    return ColoredBox(
      color: Colors.black,
      child: Center(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(12),
          child: _CameraStatusPanel(
            status: _status,
            onRetry: () =>
                unawaited(_startCameraAndAnnounce(announceReady: true)),
          ),
        ),
      ),
    );
  }

  /// Bottom control panel: the mode buttons stay in place; everything below
  /// them scrolls when it is taller than the panel's share of the screen.
  Widget _controlPanel() {
    return DecoratedBox(
      decoration: const BoxDecoration(
        color: _panelColor,
        border: Border(top: BorderSide(color: Colors.white24)),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(12, 8, 12, 0),
            child: _ModeSelector(mode: _mode, onSelected: _selectMode),
          ),
          Flexible(child: SingleChildScrollView(child: _controlColumn())),
        ],
      ),
    );
  }

  /// Order: mode, camera state, notices, latest result, mode controls, and
  /// the longer explanations last.
  Widget _controlColumn() {
    final result = _result;
    final notice = _notice;
    return Padding(
      padding: const EdgeInsets.fromLTRB(12, 0, 12, 8),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (_status.isReady) ...[
            const SizedBox(height: 8),
            _CameraStatusPanel(
              status: _status,
              onRetry: () =>
                  unawaited(_startCameraAndAnnounce(announceReady: true)),
              compact: true,
            ),
          ],
          if (!_speechAvailable)
            _NoticeCard(
              key: CameraScreen.speechNoticeKey,
              text: _speech.unavailableReason ?? AppStrings.speechUnavailable,
            ),
          if (notice != null)
            _NoticeCard(key: CameraScreen.scanNoticeKey, text: notice),
          if (result != null && _resultMode == _mode)
            _ResultCard(
              key: _resultCardAnchor,
              result: result,
              mode: _mode,
              findOutcome: _findOutcome,
              announce: _resultHasMatch,
            ),
          ..._modeContent(),
        ],
      ),
    );
  }

  Widget _scanButton() {
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 6, 16, 8),
      child: ConstrainedBox(
        constraints: const BoxConstraints(minHeight: 56),
        child: ElevatedButton(
          key: CameraScreen.detectButtonKey,
          onPressed: _scanning ? null : () => _requestScan(),
          child: Text(
            _buttonLabel(),
            semanticsLabel: _buttonSemantics(),
            textAlign: TextAlign.center,
            style: const TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
          ),
        ),
      ),
    );
  }

  List<Widget> _modeContent() {
    switch (_mode) {
      case AppMode.navigation:
        return [
          if (_canAutoScan || _autoScan)
            Padding(
              padding: const EdgeInsets.only(top: 8),
              child: Material(
                color: _panelColor,
                borderRadius: BorderRadius.circular(16),
                clipBehavior: Clip.antiAlias,
                child: SwitchListTile(
                  key: CameraScreen.autoScanKey,
                  value: _autoScan,
                  onChanged: _canAutoScan ? _setAutoScan : null,
                  title: const Text(
                    AppStrings.autoScanLabel,
                    style: TextStyle(color: Colors.white, fontSize: 16),
                  ),
                ),
              ),
            ),
          const _InfoText(AppStrings.navigationLimits),
          if (_detector.kind == DetectorKind.baselineUnvalidated)
            const _InfoText(AppStrings.baselineBannerDetail),
        ];
      case AppMode.findItem:
        return [
          if (_detector.kind == DetectorKind.simulation)
            const _NoticeCard(text: AppStrings.findNeedsRealDetector),
          _FindTargetPicker(selected: _target, onSelected: _selectTarget),
          const _InfoText(AppStrings.findUnsupportedNote),
        ];
      case AppMode.hazards:
        return const [_HazardsPanel(key: CameraScreen.hazardsPanelKey)];
    }
  }

  String _buttonLabel() {
    final simulated = _detector.kind == DetectorKind.simulation;
    if (_mode == AppMode.findItem) {
      return _scanning ? AppStrings.findButtonBusy : AppStrings.findButton;
    }
    if (simulated) {
      return _scanning
          ? AppStrings.simulateButtonBusy
          : AppStrings.simulateButton;
    }
    return _scanning ? AppStrings.scanButtonBusy : AppStrings.scanButton;
  }

  String _buttonSemantics() {
    if (_mode == AppMode.findItem) {
      return AppStrings.findButtonSemantics;
    }
    return _detector.kind == DetectorKind.simulation
        ? AppStrings.simulateButtonSemantics
        : AppStrings.scanButtonSemantics;
  }
}

const Color _panelColor = Color(0xE6000000);
const Color _bannerColor = Color(0xFFFFC107);
const Color _bannerTextColor = Color(0xFF000000);
const Color _baselineColor = Color(0xFF90CAF9);
const Color _errorColor = Color(0xFFFFCDD2);

class _HeaderPanel extends StatelessWidget {
  const _HeaderPanel({required this.detector, this.onOpenNavigationDemo});

  final ObjectDetector detector;
  final VoidCallback? onOpenNavigationDemo;

  @override
  Widget build(BuildContext context) {
    final state = detector.state;
    final failure = detector.failure;
    // With large accessibility text the title and label are stacked.
    final largeText = MediaQuery.textScalerOf(context).scale(10) > 13;
    final title = Semantics(
      header: true,
      child: const Text(
        AppStrings.appTitle,
        textAlign: TextAlign.center,
        style: TextStyle(
          color: Colors.white,
          fontSize: 16,
          fontWeight: FontWeight.bold,
        ),
      ),
    );
    return Container(
      color: _panelColor,
      padding: const EdgeInsets.fromLTRB(12, 6, 12, 6),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (detector.kind != DetectorKind.simulation &&
              state == DetectorState.ready &&
              !largeText)
            // Normal scanning state: title and model label share one line.
            Row(
              children: [
                title,
                const SizedBox(width: 8),
                Expanded(
                  child: _Banner(
                    key: CameraScreen.baselineBannerKey,
                    color: _baselineColor,
                    title: detectorKindLabel(detector.kind),
                    compact: true,
                  ),
                ),
              ],
            )
          else ...[
            title,
            const SizedBox(height: 3),
          ],
          if (detector.kind == DetectorKind.simulation)
            _Banner(
              key: CameraScreen.demoBannerKey,
              color: _bannerColor,
              title: AppStrings.demoBanner,
              detail: AppStrings.demoBannerDetail,
            )
          else if (state == DetectorState.ready)
            largeText
                ? _Banner(
                    key: CameraScreen.baselineBannerKey,
                    color: _baselineColor,
                    title: detectorKindLabel(detector.kind),
                    compact: true,
                  )
                : const SizedBox.shrink()
          else if (state == DetectorState.uninitialized ||
              state == DetectorState.loading)
            const _Banner(
              key: CameraScreen.detectorStatusKey,
              color: _baselineColor,
              title: AppStrings.detectorLoadingTitle,
            )
          else
            _Banner(
              key: CameraScreen.detectorStatusKey,
              color: _errorColor,
              title: AppStrings.detectorUnavailableTitle,
              detail:
                  '${detectorUnavailableMessage(failure)}\n'
                  '${AppStrings.technicalDetailLabel}: ${detector.id}: '
                  '${failure?.code ?? state.name}',
              liveRegion: true,
            ),
          const SizedBox(height: 3),
          const Text(
            AppStrings.safetyNotice,
            key: CameraScreen.safetyNoticeKey,
            textAlign: TextAlign.center,
            style: TextStyle(color: Colors.white, fontSize: 12),
          ),
          if (onOpenNavigationDemo != null)
            Align(
              alignment: Alignment.center,
              child: TextButton.icon(
                key: CameraScreen.navigationDemoButtonKey,
                onPressed: onOpenNavigationDemo,
                icon: const Icon(Icons.science_outlined, size: 18),
                label: const Text(AppStrings.navigationDemoEntry),
                style: TextButton.styleFrom(
                  foregroundColor: const Color(0xFFFFE082),
                  visualDensity: VisualDensity.compact,
                ),
              ),
            ),
        ],
      ),
    );
  }
}

class _Banner extends StatelessWidget {
  const _Banner({
    super.key,
    required this.color,
    required this.title,
    this.detail,
    this.liveRegion = false,
    this.compact = false,
  });

  final Color color;
  final String title;
  final String? detail;
  final bool liveRegion;

  /// Smaller text for the one-line label in the header.
  final bool compact;

  @override
  Widget build(BuildContext context) {
    final detail = this.detail;
    return Semantics(
      container: true,
      liveRegion: liveRegion,
      child: Container(
        color: color,
        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Text(
              title,
              textAlign: TextAlign.center,
              style: TextStyle(
                color: _bannerTextColor,
                fontSize: compact ? 12 : 15,
                fontWeight: FontWeight.bold,
              ),
            ),
            if (detail != null) ...[
              const SizedBox(height: 4),
              Text(
                detail,
                textAlign: TextAlign.center,
                style: const TextStyle(color: _bannerTextColor, fontSize: 13),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

class _ModeSelector extends StatelessWidget {
  const _ModeSelector({required this.mode, required this.onSelected});

  final AppMode mode;
  final ValueChanged<AppMode> onSelected;

  @override
  Widget build(BuildContext context) {
    Widget button(AppMode value, Key key, String label, String semantics) {
      final selected = value == mode;
      return Expanded(
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 3),
          child: Semantics(
            selected: selected,
            button: true,
            label: semantics,
            excludeSemantics: true,
            child: ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 52),
              child: ElevatedButton(
                key: key,
                onPressed: () => onSelected(value),
                style: ElevatedButton.styleFrom(
                  padding: const EdgeInsets.symmetric(horizontal: 4),
                  backgroundColor: selected ? Colors.white : _panelColor,
                  foregroundColor: selected ? Colors.black : Colors.white,
                  side: const BorderSide(color: Colors.white, width: 2),
                ),
                child: Text(
                  label,
                  textAlign: TextAlign.center,
                  style: const TextStyle(
                    fontSize: 14,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
            ),
          ),
        ),
      );
    }

    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        button(
          AppMode.navigation,
          CameraScreen.modeNavigationKey,
          AppStrings.modeNavigation,
          AppStrings.modeNavigationSemantics,
        ),
        button(
          AppMode.findItem,
          CameraScreen.modeFindItemKey,
          AppStrings.modeFindItem,
          AppStrings.modeFindItemSemantics,
        ),
        button(
          AppMode.hazards,
          CameraScreen.modeHazardsKey,
          AppStrings.modeHazards,
          AppStrings.modeHazardsSemantics,
        ),
      ],
    );
  }
}

class _FindTargetPicker extends StatelessWidget {
  const _FindTargetPicker({required this.selected, required this.onSelected});

  final FindItemTarget? selected;
  final ValueChanged<FindItemTarget> onSelected;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(top: 8),
      child: Container(
        decoration: BoxDecoration(
          color: _panelColor,
          borderRadius: BorderRadius.circular(16),
        ),
        padding: const EdgeInsets.all(8),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Semantics(
              header: true,
              child: const Text(
                AppStrings.findSelectTitle,
                style: TextStyle(
                  color: Colors.white,
                  fontSize: 16,
                  fontWeight: FontWeight.bold,
                ),
              ),
            ),
            const SizedBox(height: 6),
            SingleChildScrollView(
              scrollDirection: Axis.horizontal,
              child: Row(
                children: [
                  for (final target in findItemTargets)
                    Padding(
                      padding: const EdgeInsets.only(right: 8),
                      child: Semantics(
                        selected: selected?.classKey == target.classKey,
                        button: true,
                        label: target.nameId,
                        excludeSemantics: true,
                        child: ConstrainedBox(
                          constraints: const BoxConstraints(
                            minHeight: 52,
                            minWidth: 96,
                          ),
                          child: ElevatedButton(
                            key: CameraScreen.findTargetKey(target.classKey),
                            onPressed: () => onSelected(target),
                            style: ElevatedButton.styleFrom(
                              backgroundColor:
                                  selected?.classKey == target.classKey
                                  ? Colors.white
                                  : Colors.black,
                              foregroundColor:
                                  selected?.classKey == target.classKey
                                  ? Colors.black
                                  : Colors.white,
                              side: const BorderSide(color: Colors.white),
                            ),
                            child: Text(
                              target.nameId,
                              style: const TextStyle(fontSize: 16),
                            ),
                          ),
                        ),
                      ),
                    ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _HazardsPanel extends StatelessWidget {
  const _HazardsPanel({super.key});

  @override
  Widget build(BuildContext context) {
    const body = TextStyle(color: Colors.white, fontSize: 16);
    return Padding(
      padding: const EdgeInsets.only(top: 12),
      child: Container(
        decoration: BoxDecoration(
          color: _panelColor,
          borderRadius: BorderRadius.circular(16),
        ),
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Semantics(
              header: true,
              child: const Text(
                AppStrings.hazardsTitle,
                style: TextStyle(
                  color: Colors.white,
                  fontSize: 20,
                  fontWeight: FontWeight.bold,
                ),
              ),
            ),
            const SizedBox(height: 8),
            const Text(AppStrings.hazardsIntro, style: body),
            const SizedBox(height: 8),
            const Text(AppStrings.potholeStatus, style: body),
            const SizedBox(height: 8),
            const Text(
              AppStrings.unsupportedHeading,
              style: TextStyle(
                color: Colors.white,
                fontSize: 16,
                fontWeight: FontWeight.bold,
              ),
            ),
            for (final item in unsupportedObjectsId)
              Text('- $item', style: body),
          ],
        ),
      ),
    );
  }
}

class _InfoText extends StatelessWidget {
  const _InfoText(this.text);

  final String text;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(top: 8),
      child: Container(
        decoration: BoxDecoration(
          color: _panelColor,
          borderRadius: BorderRadius.circular(12),
        ),
        padding: const EdgeInsets.all(8),
        child: Text(
          text,
          style: const TextStyle(color: Colors.white70, fontSize: 13),
        ),
      ),
    );
  }
}

class _CameraStatusPanel extends StatelessWidget {
  const _CameraStatusPanel({
    required this.status,
    required this.onRetry,
    this.compact = false,
  });

  final CameraStatus status;
  final VoidCallback onRetry;

  /// One short line for the ready state, shown in the control panel.
  final bool compact;

  @override
  Widget build(BuildContext context) {
    if (compact) {
      return Semantics(
        key: CameraScreen.cameraStatusKey,
        container: true,
        liveRegion: true,
        child: Wrap(
          spacing: 8,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: [
            const Icon(Icons.videocam, color: Colors.white70, size: 18),
            Text(
              status.title,
              style: const TextStyle(
                color: Colors.white,
                fontSize: 15,
                fontWeight: FontWeight.bold,
              ),
            ),
            Text(
              status.message,
              style: const TextStyle(color: Colors.white70, fontSize: 13),
            ),
          ],
        ),
      );
    }
    final settingsHelp = status.settingsHelp;
    final technicalDetail = status.technicalDetail;
    // When the permission is blocked, the settings steps matter most.
    final helpFirst = status.phase == CameraPhase.permissionBlocked;

    return Semantics(
      key: CameraScreen.cameraStatusKey,
      container: true,
      liveRegion: true,
      child: Container(
        decoration: BoxDecoration(
          color: _panelColor,
          borderRadius: BorderRadius.circular(16),
        ),
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                if (status.isInitializing) ...[
                  const SizedBox(
                    width: 24,
                    height: 24,
                    child: ExcludeSemantics(
                      child: CircularProgressIndicator(strokeWidth: 3),
                    ),
                  ),
                  const SizedBox(width: 12),
                ],
                Expanded(
                  child: Text(
                    status.title,
                    style: const TextStyle(
                      color: Colors.white,
                      fontSize: 20,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            if (settingsHelp != null && helpFirst) ...[
              _bodyText(settingsHelp),
              const SizedBox(height: 8),
            ],
            _bodyText(status.message),
            if (settingsHelp != null && !helpFirst) ...[
              const SizedBox(height: 8),
              _bodyText(settingsHelp),
            ],
            if (status.isFailure && technicalDetail != null) ...[
              const SizedBox(height: 8),
              Text(
                '${AppStrings.technicalDetailLabel}: $technicalDetail',
                style: const TextStyle(color: Colors.white70, fontSize: 13),
              ),
            ],
            if (status.canRetry) ...[
              const SizedBox(height: 16),
              ConstrainedBox(
                constraints: const BoxConstraints(minHeight: 56),
                child: ElevatedButton(
                  key: CameraScreen.retryButtonKey,
                  onPressed: onRetry,
                  child: const Text(
                    AppStrings.retryButton,
                    semanticsLabel: AppStrings.retryButtonSemantics,
                    style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _bodyText(String text) {
    return Text(
      text,
      style: const TextStyle(color: Colors.white, fontSize: 16),
    );
  }
}

class _NoticeCard extends StatelessWidget {
  const _NoticeCard({super.key, required this.text});

  final String text;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(top: 8),
      child: Semantics(
        container: true,
        liveRegion: true,
        child: Container(
          decoration: BoxDecoration(
            color: const Color(0xFF3A2A00),
            borderRadius: BorderRadius.circular(12),
          ),
          padding: const EdgeInsets.all(10),
          child: Text(
            text,
            style: const TextStyle(color: Colors.white, fontSize: 15),
          ),
        ),
      ),
    );
  }
}

class _ResultCard extends StatelessWidget {
  const _ResultCard({
    super.key,
    required this.result,
    required this.mode,
    required this.findOutcome,
    required this.announce,
  });

  final DetectionResult result;
  final AppMode mode;
  final FindItemOutcome? findOutcome;

  /// Live region (announced by a screen reader) only for a real match; an
  /// empty result is shown but not announced.
  final bool announce;

  @override
  Widget build(BuildContext context) {
    final simulated = result.isSimulated;
    return Padding(
      padding: const EdgeInsets.only(top: 8),
      child: Semantics(
        key: CameraScreen.resultCardKey,
        container: true,
        liveRegion: announce,
        child: Container(
          decoration: BoxDecoration(
            color: _panelColor,
            borderRadius: BorderRadius.circular(16),
            border: Border.all(
              color: simulated ? _bannerColor : _baselineColor,
              width: 3,
            ),
          ),
          padding: const EdgeInsets.all(10),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: simulated ? _simulatedContent() : _detectedContent(),
          ),
        ),
      ),
    );
  }

  List<Widget> _simulatedContent() {
    final items = navigationItems(result);
    final example = items.isEmpty
        ? AppStrings.unknownObject
        : items.first.description;
    return [
      const Text(
        AppStrings.simulatedResultHeading,
        textAlign: TextAlign.center,
        style: TextStyle(
          color: _bannerColor,
          fontSize: 22,
          fontWeight: FontWeight.bold,
        ),
      ),
      const Text(
        AppStrings.simulatedResultSubheading,
        textAlign: TextAlign.center,
        style: TextStyle(
          color: Colors.white,
          fontSize: 16,
          fontWeight: FontWeight.bold,
        ),
      ),
      const SizedBox(height: 8),
      Text(
        '${AppStrings.exampleOutputLabel}: $example',
        textAlign: TextAlign.center,
        style: const TextStyle(color: Colors.white, fontSize: 18),
      ),
    ];
  }

  List<Widget> _detectedContent() {
    const line = TextStyle(color: Colors.white, fontSize: 16);
    final outcome = findOutcome;
    final lines = <Widget>[
      Text(
        mode == AppMode.findItem
            ? AppStrings.findResultHeading
            : AppStrings.navigationResultHeading,
        textAlign: TextAlign.center,
        style: const TextStyle(
          color: _baselineColor,
          fontSize: 16,
          fontWeight: FontWeight.bold,
        ),
      ),
      Text(
        detectorKindLabel(result.kind),
        textAlign: TextAlign.center,
        style: const TextStyle(color: Colors.white70, fontSize: 12),
      ),
      const SizedBox(height: 4),
    ];
    if (mode == AppMode.findItem && outcome != null) {
      lines.add(Text(findItemSpokenSummary(outcome), style: line));
    } else {
      final items = navigationItems(result);
      if (items.isEmpty) {
        lines.add(
          const Text(AppStrings.navigationNothingRecognised, style: line),
        );
      }
      for (final item in items) {
        lines.add(
          Text(
            '${item.description} '
            '(${AppStrings.scoreLabel} ${item.confidence.toStringAsFixed(2)})',
            style: line,
          ),
        );
      }
    }
    lines.add(const SizedBox(height: 4));
    lines.add(
      Text(
        '${AppStrings.analysisTimeLabel}: '
        '${result.totalTime.inMilliseconds} ms '
        '(${result.imageWidth}x${result.imageHeight})',
        style: const TextStyle(color: Colors.white70, fontSize: 13),
      ),
    );
    return lines;
  }
}
