/// Verified detector facts and a deterministic factuality gate.
///
/// Every sentence the app speaks about a scan passes [checkSpokenScanText]
/// against the [VerifiedFacts] of that scan. Today the sentences come from
/// fixed templates; an optional language model (not part of this app) could
/// only ever rephrase the same facts and would be held to the same gate
/// (see obsidian note 24). The gate is outside any model and cannot be turned
/// off by model output.
library;

import '../detection/class_catalog.dart';
import '../detection/detection_types.dart';
import '../detection/spatial.dart';

/// One verified object: the model reported it above the confidence threshold.
class VerifiedObject {
  const VerifiedObject(this.classKey, this.zone, this.confidence);

  final String classKey;
  final HorizontalZone zone;
  final double confidence;

  String get nameId => indonesianClassName(classKey);
}

/// Everything a scan sentence may state. Nothing else is allowed.
class VerifiedFacts {
  const VerifiedFacts({
    required this.objects,
    required this.kind,
    this.targetNameId,
    this.targetAliasNamesId = const <String>[],
  });

  /// Facts of [result] restricted to [allowedKeys] (the mode's classes).
  factory VerifiedFacts.fromResult(
    DetectionResult result, {
    required Iterable<String> allowedKeys,
    FindItemTarget? target,
  }) {
    final allowed = allowedKeys.toSet();
    return VerifiedFacts(
      objects: [
        for (final o in result.objects)
          if (allowed.contains(o.classKey))
            VerifiedObject(o.classKey, horizontalZoneOf(o.box), o.confidence),
      ],
      kind: result.kind,
      targetNameId: target?.nameId,
      targetAliasNamesId: target == null
          ? const <String>[]
          : [for (final k in target.classKeys) indonesianClassName(k)],
    );
  }

  final List<VerifiedObject> objects;
  final DetectorKind kind;

  /// Find My Item: the requested item's name, which may be mentioned even
  /// when it was not found ("Botol tidak terlihat ...").
  final String? targetNameId;
  final List<String> targetAliasNamesId;
}

/// Outcome of [checkSpokenScanText].
class GateResult {
  const GateResult(this.problems);

  final List<String> problems;
  bool get passed => problems.isEmpty;
}

/// Words that would claim safety, a free path, a distance, or tell the user
/// how to move. The app never says them about a scan.
const List<String> bannedScanPhrases = <String>[
  'aman',
  'kosong',
  'bebas',
  'tidak ada halangan',
  'tidak ada rintangan',
  'jalan terus',
  'silakan jalan',
  'silakan maju',
  'maju',
  'berjalan',
  'belok',
  'lurus',
  'mundur',
  'berhenti',
  'meter',
  'langkah',
  'cm',
  'dekat',
  'jauh',
];

/// Hazards no model in the app detects. A scan sentence must not name them.
const List<String> undetectableHazardWords = <String>[
  'pintu',
  'tangga',
  'lubang',
  'tiang',
  'bollard',
  'taktil',
  'dahan',
  'turunan',
  'trotoar',
];

/// Fixed disclaimers that contain a banned word only to deny it. They are
/// removed before the check; nothing else is exempt.
const List<String> allowedScanDisclaimers = <String>[
  'ini bukan tanda jalur aman',
];

final RegExp _word = RegExp(r'[a-z]+');

bool _containsPhrase(String text, String phrase) {
  final words = _word.allMatches(text).map((m) => m.group(0)!).toList();
  final target = _word.allMatches(phrase).map((m) => m.group(0)!).toList();
  if (target.isEmpty) {
    return false;
  }
  for (var i = 0; i + target.length <= words.length; i++) {
    var all = true;
    for (var j = 0; j < target.length; j++) {
      if (words[i + j] != target[j]) {
        all = false;
        break;
      }
    }
    if (all) {
      return true;
    }
  }
  return false;
}

/// Checks a spoken scan sentence against [facts]:
/// 1. no banned phrase (safety, free path, distance, movement instruction);
/// 2. no undetectable hazard;
/// 3. every object name it mentions is a verified object, or the requested
///    Find My Item target;
/// 4. a sentence that names a verified object carries an uncertainty word
///    ("kemungkinan"), except for the labelled simulation.
/// Only the fixed disclaimers in [allowedScanDisclaimers] are exempt.
GateResult checkSpokenScanText(String text, VerifiedFacts facts) {
  var lower = text.toLowerCase();
  for (final d in allowedScanDisclaimers) {
    lower = lower.replaceAll(d, ' ');
  }
  final problems = <String>[];
  final allowedNames = <String>{
    for (final o in facts.objects) o.nameId.toLowerCase(),
    if (facts.targetNameId != null) facts.targetNameId!.toLowerCase(),
    for (final a in facts.targetAliasNamesId) a.toLowerCase(),
  };
  // Names of verified objects may contain a banned word ("rambu berhenti");
  // remove them before looking for banned phrases and hazards.
  var withoutNames =
      ' ${_word.allMatches(lower).map((m) => m.group(0)).join(' ')} ';
  for (final n in allowedNames) {
    final norm = _word.allMatches(n).map((m) => m.group(0)).join(' ');
    if (norm.isNotEmpty) {
      withoutNames = withoutNames.replaceAll(' $norm ', ' ');
    }
  }
  for (final p in bannedScanPhrases) {
    if (_containsPhrase(withoutNames, p)) {
      problems.add('banned phrase: $p');
    }
  }
  for (final h in undetectableHazardWords) {
    if (_containsPhrase(withoutNames, h)) {
      problems.add('undetectable hazard: $h');
    }
  }
  var namesVerifiedObject = false;
  for (final key in coco80ClassNames) {
    final name = indonesianClassName(key).toLowerCase();
    if (name == key) {
      continue; // classes without an Indonesian name are never spoken
    }
    if (_containsPhrase(lower, name)) {
      if (!allowedNames.any((a) => _containsPhrase(a, name))) {
        problems.add('object not in facts: $name');
      } else if (facts.objects.any((o) => o.nameId.toLowerCase() == name)) {
        namesVerifiedObject = true;
      }
    }
  }
  // The labelled simulation speaks an "example output" instead.
  if (namesVerifiedObject &&
      facts.kind != DetectorKind.simulation &&
      !_containsPhrase(lower, 'kemungkinan')) {
    problems.add('no uncertainty word');
  }
  return GateResult(problems);
}
