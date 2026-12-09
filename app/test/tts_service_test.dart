// Indonesian voice selection and speech-result handling, without a device.
import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:flutter_tts/flutter_tts.dart';
import 'package:netra_vision/core/app_strings.dart';
import 'package:netra_vision/services/indonesian_voice.dart';
import 'package:netra_vision/services/tts_service.dart';

/// Engine stand-in: voices per engine, and a speak() that can be held open
/// and is completed with 0 when stop() is called (as flutter_tts does on
/// Android).
class FakeTts extends FlutterTts {
  FakeTts({required this.voicesByEngine, required this.defaultEngine});

  final Map<String, List<Map<String, String>>> voicesByEngine;
  final String defaultEngine;
  late String engine = defaultEngine;
  Map<String, String>? voiceSet;
  String? languageSet;
  final List<String> enginesSet = <String>[];
  final List<String> spoken = <String>[];
  Completer<int>? pending;
  bool holdSpeech = false;

  @override
  Future<dynamic> get getEngines async => voicesByEngine.keys.toList();
  @override
  Future<dynamic> get getDefaultEngine async => defaultEngine;
  @override
  Future<dynamic> setEngine(String engine) async {
    enginesSet.add(engine);
    this.engine = engine;
  }

  @override
  Future<dynamic> get getVoices async => voicesByEngine[engine] ?? const [];
  @override
  Future<dynamic> setLanguage(String language) async {
    languageSet = language;
    return 1;
  }

  @override
  Future<dynamic> setVoice(Map<String, String> voice) async {
    voiceSet = voice;
    return 1;
  }

  @override
  Future<dynamic> setSpeechRate(double rate) async => 1;
  @override
  Future<dynamic> setVolume(double volume) async => 1;
  @override
  Future<dynamic> setPitch(double pitch) async => 1;
  @override
  Future<dynamic> awaitSpeakCompletion(bool awaitCompletion) async => 1;

  @override
  Future<dynamic> speak(String text, {bool focus = false}) {
    spoken.add(text);
    if (!holdSpeech) {
      return Future<dynamic>.value(1);
    }
    pending = Completer<int>();
    return pending!.future;
  }

  @override
  Future<dynamic> stop() async {
    final p = pending;
    pending = null;
    if (p != null && !p.isCompleted) {
      p.complete(0); // what flutter_tts reports for an interrupted utterance
    }
    return 1;
  }
}

Map<String, String> voice(
  String name,
  String locale, {
  String quality = 'normal',
  bool network = false,
  String features = '',
}) => <String, String>{
  'name': name,
  'locale': locale,
  'quality': quality,
  'latency': 'normal',
  'network_required': network ? '1' : '0',
  'features': features,
};

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('Indonesian voice selection', () {
    test('accepts id-ID and the legacy Android code in-ID', () {
      expect(isIndonesianLocale('id-ID'), isTrue);
      expect(isIndonesianLocale('in-ID'), isTrue);
      expect(isIndonesianLocale('in_ID'), isTrue);
      expect(isIndonesianLocale('id'), isTrue);
      expect(isIndonesianLocale('en-US'), isFalse);
      expect(isIndonesianLocale('ind-x'), isFalse);
      expect(isIndonesianLocale(null), isFalse);
    });

    test('never picks an English voice, even as the only voice', () {
      expect(
        selectIndonesianVoice([voice('en-us-x-sfg-local', 'en-US')]),
        isNull,
      );
    });

    test('skips network-only and not-installed voices', () {
      expect(
        selectIndonesianVoice([
          voice('id-id-x-dfz-network', 'id-ID', network: true),
          voice('id-id-x-ide-local', 'id-ID', features: 'notInstalled'),
        ]),
        isNull,
      );
    });

    test('prefers the highest-quality installed offline voice', () {
      final v = selectIndonesianVoice([
        voice('en-us-x-sfg-local', 'en-US', quality: 'very high'),
        voice('id-id-x-low-local', 'id-ID', quality: 'low'),
        voice('id-id-x-dfz-local', 'id-ID', quality: 'high'),
        voice('id-id-x-net', 'id-ID', quality: 'very high', network: true),
      ]);
      expect(v, <String, String>{
        'name': 'id-id-x-dfz-local',
        'locale': 'id-ID',
      });
    });

    test('engine order: default first, then Google if installed', () {
      expect(
        engineCandidates('com.samsung.SMT', [
          'com.samsung.SMT',
          googleTtsEngine,
        ]),
        ['com.samsung.SMT', googleTtsEngine],
      );
      expect(engineCandidates(googleTtsEngine, [googleTtsEngine]), [
        googleTtsEngine,
      ]);
      expect(engineCandidates('com.samsung.SMT', ['com.samsung.SMT']), [
        'com.samsung.SMT',
      ]);
    });
  });

  group('TtsService on Android', () {
    test(
      'selects an installed Indonesian voice on the default engine',
      () async {
        final tts = FakeTts(
          defaultEngine: googleTtsEngine,
          voicesByEngine: {
            googleTtsEngine: [
              voice('en-us-x-sfg-local', 'en-US', quality: 'very high'),
              voice('id-id-x-dfz-local', 'id-ID', quality: 'high'),
            ],
          },
        );
        final s = TtsService(tts: tts, android: true);
        expect(await s.initialize(), isTrue);
        expect(tts.voiceSet!['name'], 'id-id-x-dfz-local');
        expect(tts.languageSet, 'id-ID');
        expect(tts.enginesSet, isEmpty);
        expect(s.unavailableReason, isNull);
        expect(s.setup!.engine, googleTtsEngine);
      },
    );

    test('switches to Google only when the default engine has no '
        'Indonesian voice', () async {
      final tts = FakeTts(
        defaultEngine: 'com.samsung.SMT',
        voicesByEngine: {
          'com.samsung.SMT': [voice('en_US', 'en-US', quality: 'very high')],
          googleTtsEngine: [voice('id-id-x-dfz-local', 'in-ID')],
        },
      );
      final s = TtsService(tts: tts, android: true);
      expect(await s.initialize(), isTrue);
      expect(tts.enginesSet, [googleTtsEngine]);
      expect(tts.voiceSet!['locale'], 'in-ID');
    });

    test(
      'no Indonesian voice anywhere: no speech, a reason, no English',
      () async {
        final tts = FakeTts(
          defaultEngine: 'com.samsung.SMT',
          voicesByEngine: {
            'com.samsung.SMT': [voice('en_US', 'en-US')],
          },
        );
        final s = TtsService(tts: tts, android: true);
        expect(await s.initialize(), isFalse);
        expect(s.unavailableReason, AppStrings.speechNoIndonesian);
        expect(tts.voiceSet, isNull);
        expect(await s.speak('Kemungkinan terlihat: kursi di kiri.'), isFalse);
        expect(tts.spoken, isEmpty);
      },
    );

    test('an utterance interrupted by newer speech is not a failure', () async {
      final tts = FakeTts(
        defaultEngine: googleTtsEngine,
        voicesByEngine: {
          googleTtsEngine: [voice('id-id-x-dfz-local', 'id-ID')],
        },
      )..holdSpeech = true;
      final s = TtsService(tts: tts, android: true);
      await s.initialize();
      final first = s.speak('Mode Navigasi.');
      await Future<void>.delayed(Duration.zero);
      final second = s.speak('Kemungkinan terlihat: kursi di kiri.');
      expect(await first, isTrue); // interrupted, reported as 0 by the plugin
      await Future<void>.delayed(Duration.zero);
      tts.pending!.complete(1);
      expect(await second, isTrue);
    });

    test('a real engine rejection is still a failure', () async {
      final tts = FakeTts(
        defaultEngine: googleTtsEngine,
        voicesByEngine: {
          googleTtsEngine: [voice('id-id-x-dfz-local', 'id-ID')],
        },
      )..holdSpeech = true;
      final s = TtsService(tts: tts, android: true);
      await s.initialize();
      final r = s.speak('Kemungkinan terlihat: kursi di kiri.');
      await Future<void>.delayed(Duration.zero);
      tts.pending!.complete(0);
      expect(await r, isFalse);
    });
  });
}
