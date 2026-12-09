// The test-image input must never pass for the live camera.
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:netra_vision/main.dart';
import 'package:netra_vision/models/camera_status.dart';
import 'package:netra_vision/services/plugin_camera_service.dart';
import 'package:netra_vision/services/test_image_camera_service.dart';

void main() {
  test('without a test image path the real camera is used', () {
    expect(buildCameraService(''), isA<PluginCameraService>());
  });

  test('release builds ignore a test image path', () {
    expect(
      buildCameraService('/tmp/x.jpg', release: true),
      isA<PluginCameraService>(),
    );
  });

  test('debug builds use the test image only when asked', () {
    expect(
      buildCameraService('/tmp/x.jpg', release: false),
      isA<TestImageCameraService>(),
    );
  });

  test(
    'a missing test image is a camera failure, not an empty photo',
    () async {
      final s = TestImageCameraService('does/not/exist.jpg');
      await expectLater(s.initialize(), throwsA(isA<CameraFailure>()));
      await expectLater(s.capture(), throwsA(isA<CameraFailure>()));
    },
  );

  testWidgets('the preview always shows the test-image banner', (tester) async {
    final s = TestImageCameraService(
      'test/fixtures/images/oi_0588003ad9bf9122.jpg',
    );
    await s.initialize();
    final bytes = await s.capture();
    expect(
      bytes,
      File('test/fixtures/images/oi_0588003ad9bf9122.jpg').readAsBytesSync(),
    );
    await tester.pumpWidget(
      MaterialApp(home: Scaffold(body: s.buildPreview())),
    );
    expect(find.text(testImageBanner), findsOneWidget);
  });
}
