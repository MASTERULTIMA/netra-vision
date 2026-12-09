/// Speech output used by the screen.
///
/// Implementations must not throw: failures are reported through the return
/// value so that a speech problem can never crash the app.
abstract class SpeechService {
  /// Prepares the speech engine. Returns false when speech is unavailable.
  Future<bool> initialize();

  /// Speaks [text], replacing anything still being spoken. Returns false when
  /// the text could not be handed to the speech engine.
  Future<bool> speak(String text);

  Future<void> stop();

  /// Why speech is unavailable, as a short Indonesian sentence for the
  /// screen, or null when speech works or no reason is known.
  String? get unavailableReason;
}
