#!/usr/bin/env bash
# Copy the COCO parity fixtures (4 photos + reference JSON) into the private
# files directory of the installed DEBUG app, for
# integration_test/on_device_litert_test.dart. Uses `run-as`, which works only
# for debuggable builds. Nothing leaves the local machine and device.
#
# Usage (from the app folder): bash tool/on_device/push_fixtures.sh [adb-serial]
# On Windows Git Bash, prefix MSYS_NO_PATHCONV=1 so device paths are not rewritten.
set -euo pipefail
ADB="${ADB:-adb}"
SERIAL="${1:-}"
[ -n "$SERIAL" ] && ADB="$ADB -s $SERIAL"
PKG=com.example.netra_vision
TMP=/data/local/tmp/netra_fixtures
$ADB shell "rm -rf $TMP && mkdir -p $TMP"
for f in test/fixtures/model_parity/coco-yolo11n-baseline__*.json; do
  img=$(basename "$f" .json); img=${img#coco-yolo11n-baseline__}
  $ADB push "$f" "$TMP/" >/dev/null
  $ADB push "test/fixtures/images/$img.jpg" "$TMP/" >/dev/null
done
$ADB shell "run-as $PKG sh -c 'mkdir -p files/netra_fixtures && cp $TMP/* files/netra_fixtures/ && ls files/netra_fixtures'"
$ADB shell "rm -rf $TMP"
