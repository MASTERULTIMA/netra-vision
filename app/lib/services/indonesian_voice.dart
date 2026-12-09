/// Choice of an Indonesian voice from the list a TTS engine reports.
///
/// Pure functions, so the rules can be tested without a device.
library;

/// Package name of Google's speech engine on Android.
const String googleTtsEngine = 'com.google.android.tts';

/// True for Indonesian locale tags. Android may report Indonesian with the
/// legacy ISO code `in` (`in-ID`) as well as `id` (`id-ID`); both count.
bool isIndonesianLocale(String? tag) {
  if (tag == null) {
    return false;
  }
  final t = tag.toLowerCase().replaceAll('_', '-');
  return t == 'id' || t == 'in' || t.startsWith('id-') || t.startsWith('in-');
}

const Map<String, int> _qualityRank = <String, int>{
  'very high': 5,
  'very_high': 5,
  'high': 4,
  'normal': 3,
  'low': 2,
  'very low': 1,
  'very_low': 1,
};

/// The best installed, offline Indonesian voice in [voices] (as returned by
/// `FlutterTts.getVoices` on Android: maps with `name`, `locale`, `quality`,
/// `network_required` and `features`), or null when there is none.
///
/// Voices that need the network or are marked `notInstalled` are never
/// chosen: the app must work offline and must not speak with a voice whose
/// data is missing. Among the rest the highest quality wins, then the name
/// (for a stable choice).
Map<String, String>? selectIndonesianVoice(Iterable<Object?> voices) {
  final candidates = <Map<String, String>>[];
  for (final v in voices) {
    if (v is! Map) {
      continue;
    }
    final name = v['name']?.toString();
    final locale = v['locale']?.toString();
    if (name == null || locale == null || !isIndonesianLocale(locale)) {
      continue;
    }
    if (v['network_required']?.toString() == '1') {
      continue;
    }
    final features = v['features']?.toString() ?? '';
    if (features.split('\t').contains('notInstalled')) {
      continue;
    }
    candidates.add(<String, String>{
      'name': name,
      'locale': locale,
      'quality': (v['quality']?.toString() ?? '').toLowerCase(),
    });
  }
  if (candidates.isEmpty) {
    return null;
  }
  candidates.sort((a, b) {
    final q = (_qualityRank[b['quality']] ?? 0).compareTo(
      _qualityRank[a['quality']] ?? 0,
    );
    return q != 0 ? q : a['name']!.compareTo(b['name']!);
  });
  final best = candidates.first;
  return <String, String>{'name': best['name']!, 'locale': best['locale']!};
}

/// Engines to try, in order: the default engine, then Google's engine when
/// it is installed and is not already the default. No other engine is
/// switched to silently.
List<String> engineCandidates(String? defaultEngine, Iterable<String> engines) {
  final list = <String>[];
  if (defaultEngine != null && defaultEngine.isNotEmpty) {
    list.add(defaultEngine);
  }
  if (engines.contains(googleTtsEngine) && !list.contains(googleTtsEngine)) {
    list.add(googleTtsEngine);
  }
  return list;
}
