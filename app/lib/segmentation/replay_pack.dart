import 'dart:convert';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/services.dart' show rootBundle;

import 'segmentation_backend.dart' show AssetBytesLoader;
import 'segmentation_types.dart';

/// One replayed photo of the development clip.
class ReplayFrame {
  const ReplayFrame({
    required this.photo,
    required this.map,
    required this.frameIndex,
    required this.tVideoS,
    required this.zones,
  });

  final String photo;
  final String map;
  final int frameIndex;
  final double tVideoS;

  /// Near-zone shares stored by the offline replay (for checks).
  final NearZones zones;
}

/// ENGINEERING PROTOTYPE. Results computed offline by
/// `SANPO_Seg_Replay_v1/scripts/13_build_app_nav_demo_pack.py` and played
/// back in the same [SegmentationResult] structure as the live backend.
class ReplayPack {
  ReplayPack._(this._loader, this.meta, this.frames);

  static const String root = 'assets/nav_demo';

  static Future<ReplayPack> load({AssetBytesLoader? loader}) async {
    final l = loader ?? _bundle;
    final j =
        jsonDecode(utf8.decode(await l('$root/index.json')))
            as Map<String, dynamic>;
    if (j['format'] != 'netra-nav-demo-pack/1') {
      throw FormatException('unknown pack format ${j['format']}');
    }
    final frames = [
      for (final f in (j['frames'] as List).cast<Map<String, dynamic>>())
        ReplayFrame(
          photo: f['photo'] as String,
          map: f['map'] as String,
          frameIndex: f['frame_index'] as int,
          tVideoS: (f['t_video_s'] as num).toDouble(),
          zones: _zones(f['zones'] as Map<String, dynamic>),
        ),
    ];
    return ReplayPack._(l, j, frames);
  }

  static Future<Uint8List> _bundle(String p) async =>
      (await rootBundle.load(p)).buffer.asUint8List();

  static NearZones _zones(Map<String, dynamic> z) => NearZones(
    ZoneShares.fromJson(z['near_left'] as Map<String, dynamic>),
    ZoneShares.fromJson(z['near_centre'] as Map<String, dynamic>),
    ZoneShares.fromJson(z['near_right'] as Map<String, dynamic>),
  );

  final AssetBytesLoader _loader;
  final Map<String, dynamic> meta;
  final List<ReplayFrame> frames;

  String get modelId => meta['model_id'] as String;
  String get modelSha256 => meta['model_sha256'] as String;
  String get videoName => meta['video'] as String;
  String get attribution => meta['attribution'] as String;

  Future<Uint8List> photoBytes(ReplayFrame f) =>
      _loader('$root/photos/${f.photo}');

  /// Index of the frame closest to [seconds].
  int nearest(double seconds) {
    var best = 0;
    for (var i = 1; i < frames.length; i++) {
      if ((frames[i].tVideoS - seconds).abs() <
          (frames[best].tVideoS - seconds).abs()) {
        best = i;
      }
    }
    return best;
  }

  /// Decodes the stored class map (8-bit grey PNG) into a [SegmentationResult].
  Future<SegmentationResult> result(ReplayFrame f) async {
    final bytes = await _loader('$root/maps/${f.map}');
    final codec = await ui.instantiateImageCodec(bytes);
    final image = (await codec.getNextFrame()).image;
    final data = await image.toByteData(format: ui.ImageByteFormat.rawRgba);
    final w = image.width, h = image.height;
    image.dispose();
    codec.dispose();
    if (data == null) throw const FormatException('map has no pixels');
    final rgba = data.buffer.asUint8List(
      data.offsetInBytes,
      data.lengthInBytes,
    );
    final v = Uint8List(w * h);
    for (var i = 0; i < v.length; i++) {
      v[i] = rgba[i * 4];
    }
    final map = SegClassMap(w, h, v);
    return SegmentationResult(
      map: map,
      zones: NearZones.of(map),
      modelId: modelId,
      modelSha256: modelSha256,
      source: SegSource.replay,
    );
  }
}
