import '../detection/class_catalog.dart';
import '../detection/detection_types.dart';
import '../detection/spatial.dart';
import 'app_strings.dart';

/// One line of a navigation-awareness summary.
class NavigationItem {
  const NavigationItem(this.classKey, this.zone, this.confidence);

  final String classKey;
  final HorizontalZone zone;
  final double confidence;

  /// "Kursi di kiri".
  String get description =>
      '${indonesianClassName(classKey)} ${indonesianZone(zone)}';
}

/// Navigation-relevant objects of [result]: only [navigationClassKeys],
/// one entry per class and zone (the highest score), highest score first.
List<NavigationItem> navigationItems(DetectionResult result) {
  final allowed = navigationClassKeys.toSet();
  final best = <String, NavigationItem>{};
  for (final o in result.objects) {
    if (!allowed.contains(o.classKey)) {
      continue;
    }
    final zone = horizontalZoneOf(o.box);
    final key = '${o.classKey}|${zone.name}';
    final current = best[key];
    if (current == null || o.confidence > current.confidence) {
      best[key] = NavigationItem(o.classKey, zone, o.confidence);
    }
  }
  return best.values.toList()
    ..sort((a, b) => b.confidence.compareTo(a.confidence));
}

/// Maximum number of objects read out per navigation scan.
const int maxSpokenNavigationItems = 3;

/// Spoken navigation summary. It never says that the way is clear or safe.
String navigationSpokenSummary(DetectionResult result) {
  final items = navigationItems(result);
  if (result.isSimulated) {
    final example = items.isEmpty
        ? AppStrings.unknownObject
        : items.first.description;
    return '${AppStrings.simulatedSpeechPrefix} '
        '${AppStrings.exampleOutputLabel}: $example.';
  }
  if (items.isEmpty) {
    return AppStrings.navigationNothingRecognised;
  }
  final spoken = items
      .take(maxSpokenNavigationItems)
      .map((i) => _lowerFirst(i.description))
      .toList();
  final more = items.length > spoken.length
      ? ', ${AppStrings.andOtherObjects}'
      : '';
  return '${AppStrings.navigationPossiblySeen} ${_joinId(spoken)}$more.';
}

/// Outcome of one Find My Item search in one image.
class FindItemOutcome {
  const FindItemOutcome({required this.target, required this.matches});

  final FindItemTarget target;

  /// Detections of the target class, highest score first.
  final List<DetectedObject> matches;

  bool get found => matches.isNotEmpty;
  DetectedObject? get best => matches.isEmpty ? null : matches.first;
}

/// Finds [target] among the detections of [result].
FindItemOutcome matchFindItem(DetectionResult result, FindItemTarget target) {
  final keys = target.classKeys.toSet();
  final matches =
      result.objects.where((o) => keys.contains(o.classKey)).toList()
        ..sort((a, b) => b.confidence.compareTo(a.confidence));
  return FindItemOutcome(target: target, matches: matches);
}

/// Spoken Find My Item answer. "Not found" refers to this one image only.
String findItemSpokenSummary(FindItemOutcome outcome) {
  final name = outcome.target.nameId;
  final best = outcome.best;
  if (best == null) {
    return '$name ${AppStrings.findNotVisible}';
  }
  final zone = indonesianZone(horizontalZoneOf(best.box));
  if (outcome.matches.length == 1) {
    return '$name ${AppStrings.findPossiblyVisible} $zone ${AppStrings.findOfImage}.';
  }
  return '${AppStrings.findSeveralPrefix} ${outcome.matches.length} '
      '${AppStrings.findSeveralMiddle} ${name.toLowerCase()}. '
      '${AppStrings.findHighestScore} $zone ${AppStrings.findOfImage}.';
}

/// Short label for what produced a result, shown and spoken with it.
String detectorKindLabel(DetectorKind kind) {
  switch (kind) {
    case DetectorKind.simulation:
      return AppStrings.kindSimulation;
    case DetectorKind.baselineUnvalidated:
      return AppStrings.kindBaseline;
    case DetectorKind.specialistGated:
      return AppStrings.kindGated;
  }
}

/// User-facing explanation of why the detector cannot run.
String detectorUnavailableMessage(DetectorFailure? failure) {
  switch (failure?.code) {
    case DetectorFailure.modelMissing:
    case DetectorFailure.runtimeUnavailable:
      return AppStrings.detectorNotPackaged;
    case DetectorFailure.modelCorrupt:
      return AppStrings.detectorCorrupt;
    case DetectorFailure.gated:
      return AppStrings.detectorGated;
    default:
      return AppStrings.detectorLoadFailed;
  }
}

String _lowerFirst(String s) =>
    s.isEmpty ? s : s[0].toLowerCase() + s.substring(1);

String _joinId(List<String> parts) {
  if (parts.length <= 1) {
    return parts.join();
  }
  return '${parts.sublist(0, parts.length - 1).join(', ')} dan ${parts.last}';
}
