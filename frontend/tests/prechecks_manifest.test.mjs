import assert from "node:assert/strict";
import test from "node:test";

import { mapCameraError } from "../js/camera.js";
import {
  buildManifestPayload,
  computeSha256Hex,
  detectDeviceClass,
} from "../js/manifest.js";
import {
  computePrechecksFromGrayscale,
  validateFrameClientSide,
} from "../js/prechecks.js";

test("computePrechecksFromGrayscale detects flat blurry frame vs sharp textured frame", () => {
  const w = 32;
  const h = 32;
  const flat = new Uint8ClampedArray(w * h).fill(128);
  const flatRes = computePrechecksFromGrayscale(flat, w, h);
  assert.equal(flatRes.blur, 0);
  assert.ok(flatRes.exposure > 0.49 && flatRes.exposure < 0.51);
  assert.equal(flatRes.prechecks_passed, false);

  // High-contrast checkerboard has strong Laplacian variance
  const sharp = new Uint8ClampedArray(w * h);
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      sharp[y * w + x] = (x + y) % 2 === 0 ? 40 : 210;
    }
  }
  const sharpRes = computePrechecksFromGrayscale(sharp, w, h);
  assert.ok(sharpRes.blur > 0.5);
  assert.equal(sharpRes.motion_flag, false);
  assert.equal(sharpRes.prechecks_passed, true);
});

test("computePrechecksFromGrayscale flags motion when histogram jumps on blurry frame", () => {
  const w = 24;
  const h = 24;
  const brightFlat = new Uint8ClampedArray(w * h).fill(210);
  const prevDark = new Uint8ClampedArray(w * h).fill(30);
  const first = computePrechecksFromGrayscale(prevDark, w, h);
  const second = computePrechecksFromGrayscale(brightFlat, w, h, first.histogram);
  assert.equal(second.motion_flag, true);
  assert.equal(second.prechecks_passed, false);
});

test("validateFrameClientSide validates MIME, size, and portrait/landscape bounds", () => {
  assert.equal(
    validateFrameClientSide({ mimeType: "image/jpeg", sizeBytes: 50000, width: 1080, height: 1920 }).valid,
    true
  );
  assert.equal(
    validateFrameClientSide({ mimeType: "image/png", sizeBytes: 50000, width: 640, height: 480 }).valid,
    true
  );
  const badType = validateFrameClientSide({
    mimeType: "image/gif",
    sizeBytes: 1000,
    width: 800,
    height: 600,
  });
  assert.equal(badType.valid, false);
  const tooSmall = validateFrameClientSide({
    mimeType: "image/jpeg",
    sizeBytes: 1000,
    width: 320,
    height: 240,
  });
  assert.equal(tooSmall.valid, false);
  const tooBig = validateFrameClientSide({
    mimeType: "image/jpeg",
    sizeBytes: 13 * 1024 * 1024,
    width: 800,
    height: 600,
  });
  assert.equal(tooBig.valid, false);
});

test("computeSha256Hex matches known SHA-256 vector", async () => {
  const digest = await computeSha256Hex(new TextEncoder().encode("abc"));
  assert.equal(digest, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
});

test("detectDeviceClass and buildManifestPayload preserve nulls honestly", () => {
  assert.equal(
    detectDeviceClass("Mozilla/5.0 (iPhone; CPU iPhone OS 16_5 like Mac OS X) Safari/604.1"),
    "ios-safari-16"
  );
  assert.equal(
    detectDeviceClass("Mozilla/5.0 (Linux; Android 14; Pixel 8) Chrome/126.0"),
    "android-chrome-14"
  );

  const manifest = buildManifestPayload(
    [
      {
        frameRef: "b1",
        filename: "b1.png",
        capturedAt: "2026-12-24T10:31:07.412Z",
        sha256: "a".repeat(64),
        width: 1080,
        height: 1920,
        source: "canvas_grab",
        torchOn: null,
        orientationLock: "portrait",
        prechecks: { blur: 0.4, exposure: 0.55, motion_flag: false, prechecks_passed: true },
        settingsReported: { iso: null, exposure_time: null, focus_mode: "continuous" },
      },
    ],
    { deviceClass: "android-chrome-14" }
  );

  assert.equal(manifest.schema_version, "1.0");
  assert.equal(manifest.frames.length, 1);
  assert.equal(manifest.frames[0].settings_reported.iso, null);
  assert.equal(manifest.frames[0].settings_reported.exposure_time, null);
  assert.equal(manifest.frames[0].settings_reported.focus_mode, "continuous");
  assert.equal(manifest.frames[0].torch_on, null);
});

test("mapCameraError returns actionable guidance for permission, unsupported & HTTP errors", () => {
  const denied = mapCameraError({ name: "NotAllowedError" });
  assert.equal(denied.code, "PERMISSION_DENIED");
  assert.match(denied.detail, /permission/i);

  const noCam = mapCameraError({ name: "NotFoundError" });
  assert.equal(noCam.code, "NO_CAMERA");

  const unsup = mapCameraError({ name: "UnsupportedDeviceError" });
  assert.equal(unsup.code, "UNSUPPORTED_BROWSER");

  const insecure = mapCameraError(
    { name: "NotAllowedError" },
    { isSecureContext: false, hostname: "192.168.1.42" }
  );
  assert.equal(insecure.code, "INSECURE_CONTEXT");
  assert.match(insecure.detail, /HTTPS/i);
});
