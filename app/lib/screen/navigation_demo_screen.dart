import 'dart:async';
import 'dart:isolate';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';

import '../core/app_strings.dart';
import '../detection/detection_types.dart';
import '../detection/image_decoding.dart';
import '../models/camera_status.dart';
import '../segmentation/replay_pack.dart';
import '../segmentation/seg_preprocess.dart';
import '../services/camera_service.dart';
import '../segmentation/segmentation_backend.dart';
import '../segmentation/segmentation_types.dart';

/// A documented example frame of the development clip.
class NavDemoExample {
  const NavDemoExample(this.key, this.label, this.seconds, this.note);
  final String key;
  final String label;
  final double seconds;
  final String note;
}

/// Examples from the replay of the owner's development clip (Obsidian note
/// 34). The notes are team observations, not labels.
const List<NavDemoExample> navDemoExamples = [
  NavDemoExample(
    'ok_flat',
    'Berhasil: permukaan rata 00:00',
    0.0,
    'Paving luar ruang. Zona dekat diprediksi sebagai permukaan jalan; '
        'pada replay sebelumnya segmentasi paving tampak masuk akal.',
  ),
  NavDemoExample(
    'fail_step',
    'Gagal: undakan 00:50',
    50.0,
    'Undakan pintu terlihat, tetapi model tidak menandai satu piksel pun '
        'sebagai tepi/undakan. Zona dekat diprediksi permukaan jalan, dan '
        'dinding putih di kiri juga diprediksi sebagai permukaan jalan.',
  ),
  NavDemoExample(
    'fail_wall',
    'Gagal: dinding 00:52',
    52.0,
    'Sebagian dinding putih diprediksi sebagai permukaan jalan.',
  ),
];

/// ENGINEERING PROTOTYPE, debug/profile builds only. Visual view of the
/// walkable-surface segmentation for the team. Nothing is spoken; no
/// prediction is presented as guidance or as a clear path.
class NavigationDemoScreen extends StatefulWidget {
  const NavigationDemoScreen({
    super.key,
    this.packLoader,
    this.backendFactory,
    this.decoder = const FlutterImageDecoder(),
    this.cameraService,
  });

  static const Key warningKey = Key('nav_demo_warning');
  static const Key sourceKey = Key('nav_demo_source');
  static const Key modelKey = Key('nav_demo_model');
  static const Key timeKey = Key('nav_demo_time');
  static const Key zonesKey = Key('nav_demo_zones');
  static const Key liveToggleKey = Key('nav_demo_live_toggle');
  static Key exampleKey(String k) => Key('nav_demo_example_$k');
  static const Key cameraButtonKey = Key('nav_demo_camera_button');

  final Future<ReplayPack> Function()? packLoader;
  final SegmentationBackend Function()? backendFactory;
  final ImageDecoder decoder;

  /// The app's camera. The caller must have released it before opening this
  /// screen. Null hides the live-camera mode.
  final CameraService? cameraService;

  @override
  State<NavigationDemoScreen> createState() => _NavigationDemoScreenState();
}

enum _LiveState { off, loading, ready, unavailable }

class _NavigationDemoScreenState extends State<NavigationDemoScreen> {
  ReplayPack? _pack;
  String? _packError;
  int _index = 0;
  ui.Image? _photo;
  ui.Image? _overlay;
  SegmentationResult? _result;
  NavDemoExample? _example;
  Timer? _play;
  int _loadSerial = 0;

  bool _wantLive = false;
  _LiveState _live = _LiveState.off;
  String? _liveError;
  SegmentationBackend? _backend;
  double? _agreement;

  @override
  void initState() {
    super.initState();
    _init();
  }

  Future<void> _init() async {
    try {
      final pack = await (widget.packLoader ?? ReplayPack.load)();
      if (!mounted) return;
      setState(() => _pack = pack);
      await _show(0);
    } catch (e) {
      if (mounted) setState(() => _packError = '$e');
    }
  }

  @override
  void dispose() {
    _play?.cancel();
    _backend?.close();
    _photo?.dispose();
    _overlay?.dispose();
    super.dispose();
  }

  Future<void> _show(int i) async {
    final pack = _pack;
    if (pack == null) return;
    final serial = ++_loadSerial;
    final f = pack.frames[i];
    final bytes = await pack.photoBytes(f);
    final replay = await pack.result(f);
    SegmentationResult result = replay;
    double? agreement;
    if (_wantLive && _live == _LiveState.ready) {
      try {
        final decoded = await widget.decoder.decode(bytes);
        result = await _backend!.segment(decoded.image);
        agreement = result.map.agreementWith(replay.map);
      } catch (e) {
        _live = _LiveState.unavailable;
        _liveError = '$e';
      }
    }
    final photo = await _decodeUi(bytes);
    final overlay = await _overlayImage(result.map);
    if (!mounted || serial != _loadSerial) {
      photo.dispose();
      overlay.dispose();
      return;
    }
    setState(() {
      _photo?.dispose();
      _overlay?.dispose();
      _index = i;
      _photo = photo;
      _overlay = overlay;
      _result = result;
      _agreement = agreement;
    });
  }

  Future<void> _setLive(bool on) async {
    setState(() {
      _wantLive = on;
      _liveError = null;
    });
    if (on && _live != _LiveState.ready) {
      setState(() => _live = _LiveState.loading);
      final b = (widget.backendFactory ?? LiteRtSegmentationBackend.new)();
      try {
        await b.load();
        _backend = b;
        _live = _LiveState.ready;
      } catch (e) {
        _live = _LiveState.unavailable;
        _liveError = '$e';
      }
      if (mounted) setState(() {});
    }
    await _show(_index);
  }

  void _togglePlay() {
    if (_play != null) {
      _play!.cancel();
      setState(() => _play = null);
      return;
    }
    setState(() {
      _play = Timer.periodic(const Duration(milliseconds: 500), (_) {
        final n = _pack?.frames.length ?? 0;
        if (n == 0) return;
        _example = null;
        _show((_index + 1) % n);
      });
    });
  }

  Future<void> _openCamera() async {
    _play?.cancel();
    setState(() => _play = null);
    await Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (_) => _NavigationCameraView(
          camera: widget.cameraService!,
          backendFactory:
              widget.backendFactory ?? LiteRtSegmentationBackend.new,
          decoder: widget.decoder,
        ),
      ),
    );
  }

  void _goExample(NavDemoExample e) {
    _play?.cancel();
    _play = null;
    setState(() => _example = e);
    _show(_pack!.nearest(e.seconds));
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(
        title: const Text(
          AppStrings.navDemoTitle,
          style: TextStyle(fontSize: 16),
        ),
        backgroundColor: const Color(0xFF263238),
      ),
      body: SafeArea(child: _body()),
    );
  }

  Widget _body() {
    if (_packError != null) {
      return Center(
        child: Text(
          'Paket replay tidak bisa dimuat: $_packError',
          style: const TextStyle(color: Colors.white),
        ),
      );
    }
    final pack = _pack;
    final result = _result;
    if (pack == null || result == null || _photo == null) {
      return const Center(child: CircularProgressIndicator());
    }
    final f = pack.frames[_index];
    final live = result.source == SegSource.live;
    return SingleChildScrollView(
      padding: const EdgeInsets.all(8),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Container(
            key: NavigationDemoScreen.warningKey,
            color: const Color(0xFFB71C1C),
            padding: const EdgeInsets.all(6),
            child: const Text(
              AppStrings.navDemoWarning,
              style: TextStyle(
                color: Colors.white,
                fontSize: 12,
                fontWeight: FontWeight.bold,
              ),
            ),
          ),
          const SizedBox(height: 4),
          Container(
            key: NavigationDemoScreen.sourceKey,
            color: live ? const Color(0xFF1565C0) : const Color(0xFF6A1B9A),
            padding: const EdgeInsets.all(6),
            child: Text(
              live
                  ? '${AppStrings.navDemoSourceLive}'
                        '  ·  ${result.inferenceMs!.toStringAsFixed(0)} ms'
                        '${_agreement == null ? '' : '  ·  sama dengan replay ${(100 * _agreement!).toStringAsFixed(1)}%'}'
                  : AppStrings.navDemoSourceReplay,
              style: const TextStyle(
                color: Colors.white,
                fontSize: 12,
                fontWeight: FontWeight.bold,
              ),
            ),
          ),
          if (_wantLive && _live == _LiveState.unavailable)
            Text(
              '${AppStrings.navDemoLiveUnavailable} ($_liveError)',
              style: const TextStyle(color: Color(0xFFFFCDD2), fontSize: 11),
            ),
          const SizedBox(height: 4),
          Text(
            'Model: ${result.modelId}  (sha256 ${result.modelSha256.substring(0, 8)}…)',
            key: NavigationDemoScreen.modelKey,
            style: const TextStyle(color: Colors.white70, fontSize: 11),
          ),
          Text(
            't = ${_fmt(f.tVideoS)}  ·  frame ${f.frameIndex}  ·  ${pack.videoName}'
            '  ·  ${_index + 1}/${pack.frames.length}',
            key: NavigationDemoScreen.timeKey,
            style: const TextStyle(
              color: Colors.white,
              fontSize: 13,
              fontWeight: FontWeight.bold,
            ),
          ),
          const SizedBox(height: 4),
          LayoutBuilder(
            builder: (context, c) {
              // Keep the near-zone cards on screen below the picture.
              final screenH = MediaQuery.sizeOf(context).height;
              final h = (c.maxWidth * 1.5).clamp(200.0, screenH * 0.40);
              return Center(
                child: SizedBox(
                  width: h / 1.5,
                  height: h,
                  child: CustomPaint(
                    painter: _FramePainter(_photo!, _overlay!),
                  ),
                ),
              );
            },
          ),
          const SizedBox(height: 6),
          const _Legend(),
          const SizedBox(height: 6),
          _ZonesRow(key: NavigationDemoScreen.zonesKey, zones: result.zones),
          const SizedBox(height: 6),
          Row(
            children: [
              IconButton(
                onPressed: () =>
                    _show((_index - 1).clamp(0, pack.frames.length - 1)),
                icon: const Icon(Icons.skip_previous, color: Colors.white),
                tooltip: 'Frame sebelumnya',
              ),
              IconButton(
                onPressed: _togglePlay,
                icon: Icon(
                  _play == null ? Icons.play_arrow : Icons.pause,
                  color: Colors.white,
                ),
                tooltip: _play == null ? 'Putar' : 'Jeda',
              ),
              IconButton(
                onPressed: () =>
                    _show((_index + 1).clamp(0, pack.frames.length - 1)),
                icon: const Icon(Icons.skip_next, color: Colors.white),
                tooltip: 'Frame berikutnya',
              ),
              Expanded(
                child: Slider(
                  value: _index.toDouble(),
                  max: (pack.frames.length - 1).toDouble(),
                  divisions: pack.frames.length - 1,
                  onChanged: (v) {
                    _example = null;
                    _show(v.round());
                  },
                ),
              ),
            ],
          ),
          Wrap(
            spacing: 6,
            runSpacing: 4,
            children: [
              for (final e in navDemoExamples)
                ActionChip(
                  key: NavigationDemoScreen.exampleKey(e.key),
                  label: Text(
                    e.label,
                    style: const TextStyle(
                      fontSize: 12,
                      color: Colors.black,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                  backgroundColor: e.key.startsWith('ok')
                      ? const Color(0xFFC8E6C9)
                      : const Color(0xFFFFE0B2),
                  onPressed: () => _goExample(e),
                ),
            ],
          ),
          if (_example != null)
            Padding(
              padding: const EdgeInsets.only(top: 4),
              child: Text(
                '${_example!.label}: ${_example!.note} '
                '(Pengamatan tim pada klip pengembangan, bukan label.)',
                style: const TextStyle(color: Colors.white, fontSize: 12),
              ),
            ),
          const SizedBox(height: 6),
          if (widget.cameraService != null)
            FilledButton.icon(
              key: NavigationDemoScreen.cameraButtonKey,
              onPressed: _openCamera,
              icon: const Icon(Icons.videocam),
              label: const Text('MODE KAMERA LANGSUNG (LiteRT di perangkat)'),
            ),
          const SizedBox(height: 6),
          SwitchListTile(
            key: NavigationDemoScreen.liveToggleKey,
            value: _wantLive,
            onChanged: _setLive,
            title: const Text(
              'Jalankan model LiteRT langsung di perangkat',
              style: TextStyle(color: Colors.white, fontSize: 13),
            ),
            subtitle: Text(switch (_live) {
              _LiveState.off => 'Mati: layar memutar hasil replay.',
              _LiveState.loading => 'Memuat model…',
              _LiveState.ready =>
                _wantLive
                    ? 'Aktif: foto yang sama dianalisis ulang di perangkat.'
                    : 'Model siap; layar memutar hasil replay.',
              _LiveState.unavailable =>
                'Tidak tersedia: layar memutar hasil replay.',
            }, style: const TextStyle(color: Colors.white70, fontSize: 11)),
          ),
          Text(
            'Data: ${pack.attribution}. Foto: klip pengembangan, potongan 2:3 dari bawah.',
            style: const TextStyle(color: Colors.white54, fontSize: 10),
          ),
        ],
      ),
    );
  }
}

String _fmt(double s) {
  final m = s ~/ 60;
  final r = s - m * 60;
  return '${m.toString().padLeft(2, '0')}:${r.toStringAsFixed(1).padLeft(4, '0')}';
}

Future<ui.Image> _decodeUi(Uint8List bytes) async {
  final codec = await ui.instantiateImageCodec(bytes);
  final img = (await codec.getNextFrame()).image;
  codec.dispose();
  return img;
}

const _cWalk = Color(0xFF43A047);
const _cBlock = Color(0xFFE53935);
const _cEdge = Color(0xFFFF9800);
const _cUnknown = Color(0xFF9E9E9E);

/// Overlay at map resolution. Not judged / not covered are hatched grey.
Future<ui.Image> _overlayImage(SegClassMap m) {
  final rgba = Uint8List(m.width * m.height * 4);
  for (var y = 0; y < m.height; y++) {
    for (var x = 0; x < m.width; x++) {
      final p = y * m.width + x;
      final o = p * 4;
      Color c;
      int a;
      switch (m.values[p]) {
        case SegValue.walkable:
          c = _cWalk;
          a = 105;
        case SegValue.notWalkable:
          c = _cBlock;
          a = 115;
        case SegValue.edgeDropoff:
          c = _cEdge;
          a = 170;
        default:
          c = _cUnknown;
          a = (x + y) % 6 < 2 ? 210 : 60;
      }
      rgba[o] = (c.r * 255).round();
      rgba[o + 1] = (c.g * 255).round();
      rgba[o + 2] = (c.b * 255).round();
      rgba[o + 3] = a;
    }
  }
  final done = Completer<ui.Image>();
  ui.decodeImageFromPixels(
    rgba,
    m.width,
    m.height,
    ui.PixelFormat.rgba8888,
    done.complete,
  );
  return done.future;
}

class _FramePainter extends CustomPainter {
  _FramePainter(this.photo, this.overlay);
  final ui.Image photo;
  final ui.Image overlay;

  @override
  void paint(Canvas canvas, Size size) {
    final dst = Offset.zero & size;
    canvas.drawImageRect(
      photo,
      Rect.fromLTWH(0, 0, photo.width.toDouble(), photo.height.toDouble()),
      dst,
      Paint()..filterQuality = FilterQuality.medium,
    );
    canvas.drawImageRect(
      overlay,
      Rect.fromLTWH(0, 0, overlay.width.toDouble(), overlay.height.toDouble()),
      dst,
      Paint()..filterQuality = FilterQuality.none,
    );
    // Near-field boundary (lower third) and thirds.
    final line = Paint()
      ..color = Colors.white
      ..strokeWidth = 1.5;
    final y = size.height * 2 / 3;
    canvas.drawLine(Offset(0, y), Offset(size.width, y), line);
    canvas.drawLine(
      Offset(size.width / 3, y),
      Offset(size.width / 3, size.height),
      line,
    );
    canvas.drawLine(
      Offset(2 * size.width / 3, y),
      Offset(2 * size.width / 3, size.height),
      line,
    );
  }

  @override
  bool shouldRepaint(_FramePainter old) =>
      old.photo != photo || old.overlay != overlay;
}

class _Legend extends StatelessWidget {
  const _Legend();

  @override
  Widget build(BuildContext context) {
    Widget item(Color c, String t) => Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(width: 12, height: 12, color: c),
        const SizedBox(width: 4),
        Text(t, style: const TextStyle(color: Colors.white, fontSize: 11)),
      ],
    );
    return Wrap(
      spacing: 10,
      runSpacing: 2,
      children: [
        item(_cWalk, AppStrings.navDemoWalkable),
        item(_cBlock, AppStrings.navDemoBlocked),
        item(_cEdge, AppStrings.navDemoEdge),
        item(_cUnknown, AppStrings.navDemoNotJudged),
      ],
    );
  }
}

class _ZonesRow extends StatelessWidget {
  const _ZonesRow({super.key, required this.zones});
  final NearZones zones;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        const Text(
          AppStrings.navDemoNearZones,
          style: TextStyle(color: Colors.white70, fontSize: 11),
        ),
        const SizedBox(height: 2),
        Row(
          children: [
            Expanded(child: _ZoneCard(AppStrings.navDemoLeft, zones.left)),
            const SizedBox(width: 4),
            Expanded(child: _ZoneCard(AppStrings.navDemoCentre, zones.centre)),
            const SizedBox(width: 4),
            Expanded(child: _ZoneCard(AppStrings.navDemoRight, zones.right)),
          ],
        ),
      ],
    );
  }
}

class _ZoneCard extends StatelessWidget {
  const _ZoneCard(this.name, this.z);
  final String name;
  final ZoneShares z;

  @override
  Widget build(BuildContext context) {
    final unk = z.notJudged + z.notCovered;
    String pct(double v) => '${(100 * v).round()}%';
    final parts = [
      (z.walkable, _cWalk),
      (z.notWalkable, _cBlock),
      (z.edgeDropoff, _cEdge),
      (unk, _cUnknown),
    ];
    return Container(
      padding: const EdgeInsets.all(4),
      color: const Color(0xFF212121),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Text(
            name,
            textAlign: TextAlign.center,
            style: const TextStyle(
              color: Colors.white,
              fontWeight: FontWeight.bold,
              fontSize: 12,
            ),
          ),
          const SizedBox(height: 3),
          SizedBox(
            height: 10,
            child: Row(
              children: [
                for (final (v, c) in parts)
                  if (v > 0)
                    Expanded(
                      flex: (v * 1000).round().clamp(1, 1000),
                      child: Container(color: c),
                    ),
              ],
            ),
          ),
          const SizedBox(height: 3),
          Text(
            'jalan ${pct(z.walkable)} · halang ${pct(z.notWalkable)}\n'
            'tepi ${pct(z.edgeDropoff)} · ? ${pct(unk)}',
            textAlign: TextAlign.center,
            style: const TextStyle(color: Colors.white, fontSize: 10.5),
          ),
        ],
      ),
    );
  }
}

/// ENGINEERING PROTOTYPE: the phone camera feeds the segmentation model
/// continuously (one photo at a time, as fast as the device allows). Visual
/// only: nothing is spoken and nothing is presented as guidance.
class _NavigationCameraView extends StatefulWidget {
  const _NavigationCameraView({
    required this.camera,
    required this.backendFactory,
    required this.decoder,
  });

  final CameraService camera;
  final SegmentationBackend Function() backendFactory;
  final ImageDecoder decoder;

  @override
  State<_NavigationCameraView> createState() => _NavigationCameraViewState();
}

class _NavigationCameraViewState extends State<_NavigationCameraView>
    with WidgetsBindingObserver {
  SegmentationBackend? _backend;
  String _status = 'Membuka kamera dan memuat model…';
  String? _error;
  bool _running = false;
  bool _paused = false;
  int _generation = 0;
  ui.Image? _photo;
  ui.Image? _overlay;
  SegmentationResult? _result;
  DateTime? _at;
  int _frames = 0;
  double? _captureMs, _decodeMs, _totalMs;
  String _size = '';
  String _mode = '';
  bool _busy = false;
  final Stopwatch _clock = Stopwatch()..start();
  int? _lastDoneMs;
  double? _intervalMs;

  /// Stops the frame stream (if any) and closes the camera.
  Future<void> _closeCamera() async {
    final c = widget.camera;
    if (c is FrameStreamCamera) {
      await (c as FrameStreamCamera).stopFrames();
    }
    try {
      await c.release();
    } catch (_) {}
  }

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _start();
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _generation++;
    _running = false;
    unawaited(_shutdown());
    _photo?.dispose();
    _overlay?.dispose();
    super.dispose();
  }

  Future<void> _shutdown() async {
    try {
      await _closeCamera();
    } catch (_) {}
    await _backend?.close();
    _backend = null;
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.paused) {
      _generation++;
      _running = false;
      unawaited(_closeCamera());
      if (mounted) {
        setState(() => _status = 'Dijeda (aplikasi di latar belakang).');
      }
    } else if (state == AppLifecycleState.resumed && !_running && !_paused) {
      _start();
    }
  }

  Future<void> _start() async {
    final gen = ++_generation;
    setState(() {
      _error = null;
      _status = 'Membuka kamera dan memuat model…';
    });
    try {
      if (_backend == null) {
        final b = widget.backendFactory();
        await b.load();
        _backend = b;
      }
      await widget.camera.initialize();
    } on CameraFailure catch (e) {
      if (mounted) {
        setState(
          () => _error =
              'Kamera tidak bisa dibuka: ${e.code} ${e.description ?? ''}',
        );
      }
      return;
    } catch (e) {
      if (mounted) setState(() => _error = 'Tidak bisa mulai: $e');
      return;
    }
    if (!mounted || gen != _generation) return;
    _running = true;
    setState(() => _status = 'Berjalan');
    final c = widget.camera;
    if (c is FrameStreamCamera) {
      try {
        _mode = 'stream';
        await (c as FrameStreamCamera).startFrames((f) => _onFrame(f, gen));
        return;
      } catch (e) {
        // ignore: avoid_print
        print('NAV_CAM stream unavailable, using photos: $e');
      }
    }
    _mode = 'foto';
    await _loop(gen);
  }

  /// Image-stream path: frames that arrive while one is being processed are
  /// dropped, so the screen always shows a recent frame.
  Future<void> _onFrame(YuvFrame frame, int gen) async {
    if (_busy || !mounted || !_running || gen != _generation) return;
    _busy = true;
    final sw = Stopwatch()..start();
    try {
      final full = await _convertOffThread(frame);
      final photo = cropToPortrait2x3(full);
      final tConv = sw.elapsedMicroseconds / 1000;
      final result = await _backend!.segment(photo);
      final uiPhoto = await _rgbToUi(photo);
      final overlay = await _overlayImage(result.map);
      final total = sw.elapsedMicroseconds / 1000;
      if (!mounted || gen != _generation) {
        uiPhoto.dispose();
        overlay.dispose();
        return;
      }
      final now = _clock.elapsedMilliseconds;
      final interval = _lastDoneMs == null
          ? null
          : (now - _lastDoneMs!).toDouble();
      _lastDoneMs = now;
      // ignore: avoid_print
      print(
        'NAV_CAM mode=stream frame=${_frames + 1} yuv=${frame.width}x${frame.height} '
        'rot=${frame.rotationDegrees} crop=${photo.width}x${photo.height} '
        'convert_ms=${tConv.toStringAsFixed(0)} seg_ms=${result.inferenceMs!.toStringAsFixed(0)} '
        'total_ms=${total.toStringAsFixed(0)} interval_ms=${interval?.toStringAsFixed(0)} '
        'near_walk=${result.zones.left.walkable.toStringAsFixed(2)},'
        '${result.zones.centre.walkable.toStringAsFixed(2)},'
        '${result.zones.right.walkable.toStringAsFixed(2)}',
      );
      setState(() {
        _photo?.dispose();
        _overlay?.dispose();
        _photo = uiPhoto;
        _overlay = overlay;
        _result = result;
        _at = DateTime.now();
        _frames++;
        _captureMs = 0;
        _decodeMs = tConv;
        _totalMs = interval ?? total;
        _intervalMs = interval;
        _size = '${full.width}x${full.height} → ${photo.width}x${photo.height}';
      });
    } catch (e) {
      // ignore: avoid_print
      print('NAV_CAM stream frame failed: $e');
      if (mounted && gen == _generation) {
        setState(() => _error = 'Frame gagal: $e');
      }
    } finally {
      _busy = false;
    }
  }

  Future<void> _loop(int gen) async {
    while (mounted && _running && gen == _generation) {
      final sw = Stopwatch()..start();
      try {
        final bytes = await widget.camera.capture();
        final tCap = sw.elapsedMicroseconds / 1000;
        final decoded = await widget.decoder.decode(bytes);
        final full = decoded.image;
        final photo = cropToPortrait2x3(full);
        final tDec = sw.elapsedMicroseconds / 1000 - tCap;
        final result = await _backend!.segment(photo);
        final uiPhoto = await _rgbToUi(photo);
        final overlay = await _overlayImage(result.map);
        final total = sw.elapsedMicroseconds / 1000;
        if (!mounted || gen != _generation) {
          uiPhoto.dispose();
          overlay.dispose();
          return;
        }
        // ignore: avoid_print
        print(
          'NAV_CAM frame=${_frames + 1} in=${full.width}x${full.height} '
          'crop=${photo.width}x${photo.height} exif=${decoded.exifOrientation} '
          'capture_ms=${tCap.toStringAsFixed(0)} decode_ms=${tDec.toStringAsFixed(0)} '
          'seg_ms=${result.inferenceMs!.toStringAsFixed(0)} total_ms=${total.toStringAsFixed(0)} '
          'near_walk=${result.zones.left.walkable.toStringAsFixed(2)},'
          '${result.zones.centre.walkable.toStringAsFixed(2)},'
          '${result.zones.right.walkable.toStringAsFixed(2)}',
        );
        setState(() {
          _photo?.dispose();
          _overlay?.dispose();
          _photo = uiPhoto;
          _overlay = overlay;
          _result = result;
          _at = DateTime.now();
          _frames++;
          _captureMs = tCap;
          _decodeMs = tDec;
          _totalMs = total;
          _size =
              '${full.width}x${full.height} → ${photo.width}x${photo.height}';
        });
      } catch (e) {
        if (!mounted || gen != _generation) return;
        setState(() => _error = 'Frame gagal: $e');
        await Future<void>.delayed(const Duration(milliseconds: 500));
      }
    }
  }

  void _togglePause() {
    if (_paused) {
      setState(() => _paused = false);
      _start();
    } else {
      _generation++;
      _running = false;
      unawaited(_closeCamera());
      setState(() {
        _paused = true;
        _status = 'Dijeda';
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final r = _result;
    String two(int v) => v.toString().padLeft(2, '0');
    final at = _at;
    return Scaffold(
      backgroundColor: Colors.black,
      appBar: AppBar(
        title: const Text(
          'Demo navigasi: kamera langsung',
          style: TextStyle(fontSize: 16),
        ),
        backgroundColor: const Color(0xFF263238),
      ),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(8),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Container(
                key: NavigationDemoScreen.warningKey,
                color: const Color(0xFFB71C1C),
                padding: const EdgeInsets.all(6),
                child: const Text(
                  AppStrings.navDemoWarning,
                  style: TextStyle(
                    color: Colors.white,
                    fontSize: 12,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
              const SizedBox(height: 4),
              Container(
                key: NavigationDemoScreen.sourceKey,
                color: const Color(0xFF00695C),
                padding: const EdgeInsets.all(6),
                child: Text(
                  'SUMBER: KAMERA LANGSUNG ($_mode) + LiteRT di perangkat  ·  $_status'
                  '${_totalMs == null ? '' : '  ·  ${_totalMs!.toStringAsFixed(0)} ms/frame'
                            ' (${(1000 / _totalMs!).toStringAsFixed(1)} fps)'}',
                  style: const TextStyle(
                    color: Colors.white,
                    fontSize: 12,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
              if (_error != null)
                Text(
                  _error!,
                  style: const TextStyle(
                    color: Color(0xFFFFCDD2),
                    fontSize: 11,
                  ),
                ),
              const SizedBox(height: 4),
              Text(
                'Model: ${_backend?.modelId ?? '…'}'
                '${_backend == null ? '' : '  (sha256 ${_backend!.modelSha256.substring(0, 8)}…)'}',
                key: NavigationDemoScreen.modelKey,
                style: const TextStyle(color: Colors.white70, fontSize: 11),
              ),
              Text(
                at == null
                    ? 'Menunggu frame pertama…'
                    : 'Waktu ${two(at.hour)}:${two(at.minute)}:${two(at.second)}  ·  frame $_frames  ·  $_size',
                key: NavigationDemoScreen.timeKey,
                style: const TextStyle(
                  color: Colors.white,
                  fontSize: 13,
                  fontWeight: FontWeight.bold,
                ),
              ),
              if (_totalMs != null)
                Text(
                  _mode == 'stream'
                      ? 'konversi ${_decodeMs!.toStringAsFixed(0)} ms · '
                            'model ${r!.inferenceMs!.toStringAsFixed(0)} ms · '
                            'jeda antar-frame ${_intervalMs?.toStringAsFixed(0) ?? '–'} ms'
                      : 'kamera ${_captureMs!.toStringAsFixed(0)} ms · decode ${_decodeMs!.toStringAsFixed(0)} ms · '
                            'model ${r!.inferenceMs!.toStringAsFixed(0)} ms',
                  style: const TextStyle(color: Colors.white70, fontSize: 11),
                ),
              const SizedBox(height: 4),
              if (_photo != null && _overlay != null)
                LayoutBuilder(
                  builder: (context, c) {
                    final screenH = MediaQuery.sizeOf(context).height;
                    final h = (c.maxWidth * 1.5).clamp(200.0, screenH * 0.45);
                    return Center(
                      child: SizedBox(
                        width: h / 1.5,
                        height: h,
                        child: CustomPaint(
                          painter: _FramePainter(_photo!, _overlay!),
                        ),
                      ),
                    );
                  },
                )
              else
                const SizedBox(
                  height: 200,
                  child: Center(child: CircularProgressIndicator()),
                ),
              const SizedBox(height: 6),
              const _Legend(),
              const SizedBox(height: 6),
              if (r != null)
                _ZonesRow(key: NavigationDemoScreen.zonesKey, zones: r.zones),
              const SizedBox(height: 6),
              FilledButton.icon(
                onPressed: _error != null && !_running ? _start : _togglePause,
                icon: Icon(
                  _paused || (_error != null && !_running)
                      ? Icons.play_arrow
                      : Icons.pause,
                ),
                label: Text(
                  _paused || (_error != null && !_running)
                      ? 'Lanjutkan'
                      : 'Jeda',
                ),
              ),
              const SizedBox(height: 6),
              const Text(
                'Gambar yang ditampilkan adalah foto yang dianalisis (potongan 2:3 dari bawah), '
                'bukan pratinjau kamera. Foto hanya di memori dan tidak disimpan. '
                'Model dilatih pada data SANPO luar ruang (AS); belum divalidasi untuk Indonesia, '
                'dalam ruang, atau keselamatan.',
                style: TextStyle(color: Colors.white54, fontSize: 10),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

Future<ui.Image> _rgbToUi(RgbImage img) {
  final n = img.width * img.height;
  final rgba = Uint8List(n * 4);
  for (var i = 0, j = 0; i < n; i++, j += 4) {
    rgba[j] = img.pixels[i * 3];
    rgba[j + 1] = img.pixels[i * 3 + 1];
    rgba[j + 2] = img.pixels[i * 3 + 2];
    rgba[j + 3] = 255;
  }
  final done = Completer<ui.Image>();
  ui.decodeImageFromPixels(
    rgba,
    img.width,
    img.height,
    ui.PixelFormat.rgba8888,
    done.complete,
  );
  return done.future;
}

/// Top level on purpose: the closure sent to the isolate must capture only
/// the frame, not the widget state.
Future<RgbImage> _convertOffThread(YuvFrame frame) =>
    Isolate.run(() => yuvToUprightRgb(frame));
