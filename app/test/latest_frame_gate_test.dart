import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:netra_vision/detection/latest_frame_gate.dart';

void main() {
  test(
    'runs one job at a time and keeps only the newest waiting request',
    () async {
      final started = <int>[];
      final release = <Completer<void>>[];
      final gate = LatestFrameGate<int>((i) {
        started.add(i);
        final c = Completer<void>();
        release.add(c);
        return c.future;
      });

      gate.submit(1);
      for (var i = 2; i <= 6; i++) {
        gate.submit(i); // 2..5 are replaced, 6 waits
      }
      expect(started, <int>[1]);
      expect(gate.isBusy, isTrue);
      expect(gate.hasPending, isTrue);
      expect(gate.dropped, 4);

      release[0].complete();
      await Future<void>.delayed(Duration.zero);
      expect(started, <int>[1, 6]);

      release[1].complete();
      await gate.idle;
      expect(gate.isBusy, isFalse);
      expect(gate.processed, 2);
    },
  );

  test('a failing job does not stop later requests', () async {
    final seen = <int>[];
    final gate = LatestFrameGate<int>((i) async {
      seen.add(i);
      if (i == 1) {
        throw StateError('boom');
      }
    });
    gate.submit(1);
    await gate.idle;
    gate.submit(2);
    await gate.idle;
    expect(seen, <int>[1, 2]);
    expect(gate.processed, 2);
  });

  test(
    'clearPending drops the waiting request; close stops new ones',
    () async {
      final started = <int>[];
      final hold = Completer<void>();
      final gate = LatestFrameGate<int>((i) {
        started.add(i);
        return i == 1 ? hold.future : Future<void>.value();
      });
      gate.submit(1);
      gate.submit(2);
      gate.clearPending();
      expect(gate.hasPending, isFalse);
      hold.complete();
      await gate.idle;
      expect(started, <int>[1]);

      gate.close();
      gate.submit(3);
      await gate.idle;
      expect(started, <int>[1]);
      expect(gate.isClosed, isTrue);
    },
  );

  test('a slow consumer under a fast producer never builds a queue', () async {
    var maxConcurrent = 0;
    var running = 0;
    final gate = LatestFrameGate<int>((i) async {
      running += 1;
      maxConcurrent = running > maxConcurrent ? running : maxConcurrent;
      await Future<void>.delayed(const Duration(milliseconds: 5));
      running -= 1;
    });
    for (var i = 0; i < 200; i++) {
      gate.submit(i);
      if (i % 20 == 0) {
        await Future<void>.delayed(const Duration(milliseconds: 1));
      }
    }
    await gate.idle;
    expect(maxConcurrent, 1);
    expect(gate.processed + gate.dropped, 200);
    expect(gate.processed, lessThan(30));
  });
}
