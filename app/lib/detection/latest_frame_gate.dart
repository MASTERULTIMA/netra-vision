import 'dart:async';

/// Runs at most one job at a time and keeps at most one waiting request.
///
/// A request that arrives while a job runs replaces any request already
/// waiting, so the work never builds a queue: when the running job ends,
/// only the newest request is processed. This is the policy CameraX calls
/// `STRATEGY_KEEP_ONLY_LATEST`.
class LatestFrameGate<T> {
  LatestFrameGate(this._process);

  final Future<void> Function(T request) _process;

  T? _pending;
  bool _hasPending = false;
  bool _busy = false;
  bool _closed = false;
  Completer<void>? _idle;

  /// Requests replaced by a newer one before they could run.
  int dropped = 0;

  /// Jobs that ran to completion or failed.
  int processed = 0;

  bool get isBusy => _busy;
  bool get hasPending => _hasPending;
  bool get isClosed => _closed;

  /// Completes when no job is running and none is waiting.
  Future<void> get idle =>
      _busy ? (_idle ??= Completer<void>()).future : Future<void>.value();

  /// Submits a request. Ignored after [close].
  void submit(T request) {
    if (_closed) {
      return;
    }
    if (_busy) {
      if (_hasPending) {
        dropped += 1;
      }
      _pending = request;
      _hasPending = true;
      return;
    }
    unawaited(_drain(request));
  }

  /// Discards the waiting request, if any. A running job is not interrupted.
  void clearPending() {
    if (_hasPending) {
      dropped += 1;
    }
    _pending = null;
    _hasPending = false;
  }

  /// Stops accepting requests and discards the waiting one.
  void close() {
    _closed = true;
    clearPending();
  }

  Future<void> _drain(T first) async {
    _busy = true;
    var next = first;
    while (true) {
      try {
        await _process(next);
      } catch (_) {
        // The job reports its own errors; the gate must keep working.
      }
      processed += 1;
      if (!_hasPending || _closed) {
        break;
      }
      next = _pending as T;
      _pending = null;
      _hasPending = false;
    }
    _busy = false;
    final idle = _idle;
    _idle = null;
    idle?.complete();
  }
}
