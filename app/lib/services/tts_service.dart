import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter_tts/flutter_tts.dart';

import '../core/app_strings.dart';
import 'indonesian_voice.dart';
import 'speech_service.dart';

/// What the speech engine was set up with, for the device log and the
/// owner's audit. Nothing here is sent anywhere.
class TtsSetup {
  const TtsSetup({
    this.engine,
    this.voiceName,
    this.voiceLocale,
    this.enginesInstalled = const <String>[],
    this.indonesianVoicesSeen = 0,
    this.indonesianVoices = const <String>[],
    this.problem,
  });

  /// "name|locale|network=0/1|installed=yes/no" for every Indonesian voice
  /// the last engine reported (diagnostics only).
  final List<String> indonesianVoices;

  final String? engine;
  final String? voiceName;
  final String? voiceLocale;
  final List<String> enginesInstalled;

  /// Indonesian voices reported by the engine that was used last, including
  /// ones that need the network or are not installed.
  final int indonesianVoicesSeen;

  /// Null when an installed offline Indonesian voice was selected.
  final String? problem;

  @override
  String toString() =>
      'engine=$engine voice=$voiceName locale=$voiceLocale '
      'engines=$enginesInstalled id_voices_seen=$indonesianVoicesSeen '
      'problem=$problem id_voices=$indonesianVoices';
}

/// [SpeechService] backed by flutter_tts, speaking Indonesian only.
///
/// The app speaks Indonesian text, so it explicitly selects an installed,
/// offline Indonesian (`id-ID` / `in-ID`) voice instead of following the
/// phone's display language. If no such voice exists on the default engine
/// or on Google's engine, speech is reported as unavailable with a reason;
/// the app never falls back to an English voice reading Indonesian text.
class TtsService implements SpeechService {
  TtsService({FlutterTts? tts, bool? android})
    : _tts = tts ?? FlutterTts(),
      _android = android ?? (!kIsWeb && Platform.isAndroid);

  final FlutterTts _tts;

  /// Android selects an explicit Indonesian voice; other platforms only set
  /// the language. Overridable for tests.
  final bool _android;

  bool _ready = false;
  String? _unavailableReason;
  TtsSetup? setup;

  /// Incremented by every speak() and stop(). An utterance that was
  /// interrupted by a newer one is not a failure of the speech engine.
  int _generation = 0;

  /// When speech is unavailable, speak() retries the setup at most once a
  /// minute (for example after the user installed the Indonesian voice).
  DateTime? _lastSetupAttempt;

  @override
  String? get unavailableReason => _unavailableReason;

  @override
  Future<bool> initialize() async {
    _lastSetupAttempt = DateTime.now();
    try {
      if (_android) {
        _ready = await _selectAndroidIndonesianVoice();
      } else {
        final languageResult = await _tts.setLanguage('id-ID');
        _ready = !_reportsFailure(languageResult);
        _unavailableReason = _ready ? null : AppStrings.speechNoIndonesian;
      }
      if (_ready) {
        await _tts.setSpeechRate(0.5); // Android: 0.5 is the normal rate.
        await _tts.setVolume(1.0);
        await _tts.setPitch(1.0);
        // speak() completes when the utterance has been spoken, so a scan
        // result is not cut off by the next automatic scan.
        await _tts.awaitSpeakCompletion(true);
      }
    } catch (e) {
      _ready = false;
      _unavailableReason = AppStrings.speechUnavailable;
      setup = TtsSetup(problem: 'exception: $e');
    }
    if (!kReleaseMode) {
      debugPrint('NETRA_TTS ready=$_ready $setup');
    }
    return _ready;
  }

  Future<bool> _selectAndroidIndonesianVoice() async {
    final engines = <String>[
      for (final e in (await _tts.getEngines as List?) ?? const <Object?>[])
        if (e != null) e.toString(),
    ];
    final defaultEngine = (await _tts.getDefaultEngine)?.toString();
    var seen = 0;
    var described = <String>[];
    String? current = defaultEngine;
    for (final engine in engineCandidates(defaultEngine, engines)) {
      if (engine != current) {
        await _tts.setEngine(engine);
        current = engine;
      }
      final voices = (await _tts.getVoices as List?) ?? const <Object?>[];
      final idVoices = voices
          .whereType<Map>()
          .where((v) => isIndonesianLocale(v['locale']?.toString()))
          .toList();
      seen = idVoices.length;
      described = [
        for (final v in idVoices)
          '${v['name']}|${v['locale']}|network=${v['network_required']}|'
              'installed=${(v['features']?.toString() ?? '').split('	').contains('notInstalled') ? 'no' : 'yes'}',
      ];
      final voice = selectIndonesianVoice(voices);
      if (voice == null) {
        continue;
      }
      final languageOk = !_reportsFailure(await _tts.setLanguage('id-ID'));
      final voiceOk = !_reportsFailure(await _tts.setVoice(voice));
      if (languageOk && voiceOk) {
        setup = TtsSetup(
          engine: engine,
          voiceName: voice['name'],
          voiceLocale: voice['locale'],
          enginesInstalled: engines,
          indonesianVoicesSeen: seen,
          indonesianVoices: described,
        );
        _unavailableReason = null;
        return true;
      }
    }
    setup = TtsSetup(
      engine: current,
      enginesInstalled: engines,
      indonesianVoicesSeen: seen,
      indonesianVoices: described,
      problem: seen == 0
          ? 'no Indonesian voice on ${engineCandidates(defaultEngine, engines)}'
          : 'Indonesian voices need download or the network',
    );
    _unavailableReason = AppStrings.speechNoIndonesian;
    return false;
  }

  @override
  Future<bool> speak(String text) async {
    try {
      if (!_ready) {
        final last = _lastSetupAttempt;
        final now = DateTime.now();
        if (last != null && now.difference(last) < const Duration(minutes: 1)) {
          return false;
        }
        if (!await initialize()) {
          return false;
        }
      }
      final generation = ++_generation;
      await _tts.stop();
      // If the engine never reports completion, give up waiting after a
      // generous estimate so scanning can never stall on speech.
      final result = await _tts
          .speak(text)
          .timeout(
            maxSpeechWait(text),
            onTimeout: () {
              unawaited(_tts.stop());
              return 1;
            },
          );
      if (generation != _generation) {
        // Interrupted by newer speech or stop(): flutter_tts then reports 0,
        // but the engine itself works.
        return true;
      }
      return !_reportsFailure(result);
    } catch (_) {
      return false;
    }
  }

  @override
  Future<void> stop() async {
    _generation += 1;
    try {
      await _tts.stop();
    } catch (_) {
      // Nothing useful can be done if stopping fails.
    }
  }

  /// The plugin reports 0 or false when the engine rejected a call.
  bool _reportsFailure(Object? result) => result == 0 || result == false;
}

/// Longest time to wait for one utterance: 3 s plus 0.12 s per character
/// (Indonesian at rate 0.5 is roughly 10 to 14 characters per second), at
/// most 30 s.
Duration maxSpeechWait(String text) {
  final ms = 3000 + 120 * text.length;
  return Duration(milliseconds: ms > 30000 ? 30000 : ms);
}
