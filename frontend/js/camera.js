/**
 * Maps browser MediaDevices / getUserMedia errors to user-actionable guidance.
 */
export function mapCameraError(error, env = null) {
  const name = error?.name || "";
  const isSecureContext =
    env?.isSecureContext ?? (typeof globalThis.isSecureContext === "boolean" ? globalThis.isSecureContext : true);
  const hostname =
    env?.hostname ?? (typeof globalThis.location?.hostname === "string" ? globalThis.location.hostname : "localhost");

  if (!isSecureContext && hostname !== "localhost" && hostname !== "127.0.0.1") {
    return {
      title: "HTTPS required for live camera",
      detail:
        "Mobile browsers block live camera access over insecure HTTP. Open this app over HTTPS (or localhost) for WebRTC capture, or tap 'Import Photo' below to test with your phone camera.",
      code: "INSECURE_CONTEXT",
    };
  }

  switch (name) {
    case "NotAllowedError":
    case "PermissionDeniedError":
      return {
        title: "Camera permission denied",
        detail:
          "Allow camera access in your browser site settings (lock icon → Permissions → Camera → Allow), then tap Retry Camera.",
        code: "PERMISSION_DENIED",
      };
    case "NotFoundError":
    case "DevicesNotFoundError":
      return {
        title: "No camera found",
        detail:
          "No compatible rear camera was detected on this device. Connect a camera or use 'Import Photo'.",
        code: "NO_CAMERA",
      };
    case "NotReadableError":
    case "TrackStartError":
      return {
        title: "Camera is already in use",
        detail:
          "Another app or browser tab may be using the camera. Close it and tap Retry Camera.",
        code: "CAMERA_BUSY",
      };
    case "OverconstrainedError":
    case "ConstraintNotSatisfiedError":
      return {
        title: "Requested camera mode unsupported",
        detail:
          "This device does not match the preferred resolution or rear-camera constraint. Retrying with relaxed defaults may help.",
        code: "OVERCONSTRAINED",
      };
    case "SecurityError":
      return {
        title: "Camera blocked by browser security policy",
        detail:
          "Ensure the page is served over HTTPS without restrictive iframe or permissions headers.",
        code: "SECURITY_ERROR",
      };
    case "UnsupportedDeviceError":
      return {
        title: "WebRTC camera unsupported",
        detail:
          "This browser does not expose navigator.mediaDevices.getUserMedia. Use latest Chrome/Safari or tap 'Import Photo'.",
        code: "UNSUPPORTED_BROWSER",
      };
    default:
      return {
        title: "Could not start camera",
        detail: error?.message || "Unexpected camera error occurred. Try Retry Camera or Import Photo.",
        code: "UNKNOWN_CAMERA_ERROR",
      };
  }
}

/**
 * CameraSession manages getUserMedia lifecycle, optional ImageCapture API,
 * capability probing (torch/focus), and lossless-preferred frame capture.
 */
export class CameraSession {
  constructor(videoEl) {
    this.videoEl = videoEl;
    this.stream = null;
    this.track = null;
    this.imageCapture = null;
    this.torchSupported = false;
    this.torchOn = false;
    this.focusSupported = false;
    this.capabilitiesSummary = "";
  }

  async start() {
    this.stop();

    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
      const err = new Error("navigator.mediaDevices.getUserMedia is not available.");
      err.name = "UnsupportedDeviceError";
      throw err;
    }

    const preferredConstraints = {
      audio: false,
      video: {
        facingMode: { ideal: "environment" },
        width: { ideal: 1920 },
        height: { ideal: 1080 },
        frameRate: { ideal: 30 },
      },
    };

    try {
      this.stream = await navigator.mediaDevices.getUserMedia(preferredConstraints);
    } catch (err) {
      // Fall back once if exact/ideal constraints caused OverconstrainedError
      if (err?.name === "OverconstrainedError") {
        this.stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: { facingMode: "environment" },
        });
      } else {
        throw err;
      }
    }

    this.track = this.stream.getVideoTracks()[0] || null;
    if (!this.track) {
      const err = new Error("No active video track returned by camera.");
      err.name = "NotFoundError";
      throw err;
    }

    this.videoEl.srcObject = this.stream;
    await this.videoEl.play();

    // Probe optional ImageCapture and track capabilities (never assume support)
    await this._probeCapabilities();
    return this.getCapabilitiesReport();
  }

  async _probeCapabilities() {
    this.imageCapture = null;
    this.torchSupported = false;
    this.focusSupported = false;

    const caps = typeof this.track.getCapabilities === "function" ? this.track.getCapabilities() : {};
    if (caps?.torch) {
      this.torchSupported = true;
    }
    if (Array.isArray(caps?.focusMode) && caps.focusMode.length > 0) {
      this.focusSupported = true;
    }

    if (typeof window.ImageCapture === "function") {
      try {
        const ic = new window.ImageCapture(this.track);
        const photoCaps =
          typeof ic.getPhotoCapabilities === "function" ? await ic.getPhotoCapabilities() : null;
        this.imageCapture = ic;
        if (photoCaps?.fillLightMode && photoCaps.fillLightMode.includes("flash")) {
          // Keep torch controlled by track capability only (flash != torch on some browsers)
        }
      } catch {
        this.imageCapture = null;
      }
    }

    const settings = this.getReportedSettings();
    const parts = [
      this.imageCapture ? "ImageCapture active" : "Canvas fallback",
      `Torch: ${this.torchSupported ? "available" : "unavailable"}`,
      settings.facing_mode ? `Facing: ${settings.facing_mode}` : "Facing: unknown",
    ];
    if (this.videoEl.videoWidth && this.videoEl.videoHeight) {
      parts.push(`Preview: ${this.videoEl.videoWidth}×${this.videoEl.videoHeight}`);
    }
    this.capabilitiesSummary = parts.join(" · ");
  }

  getCapabilitiesReport() {
    return {
      imageCaptureAvailable: Boolean(this.imageCapture),
      torchSupported: this.torchSupported,
      torchOn: this.torchOn,
      focusSupported: this.focusSupported,
      summary: this.capabilitiesSummary,
    };
  }

  /**
   * Best-effort track settings. Nulls preserved verbatim (never fabricated).
   */
  getReportedSettings() {
    const s = typeof this.track?.getSettings === "function" ? this.track.getSettings() : {};
    return {
      iso: typeof s.iso === "number" ? s.iso : null,
      exposure_time: typeof s.exposureTime === "number" ? s.exposureTime : null,
      focus_mode: typeof s.focusMode === "string" ? s.focusMode : null,
      white_balance_mode: typeof s.whiteBalanceMode === "string" ? s.whiteBalanceMode : null,
      frame_rate: typeof s.frameRate === "number" ? Math.round(s.frameRate * 100) / 100 : null,
      facing_mode: typeof s.facingMode === "string" ? s.facingMode : null,
    };
  }

  async toggleTorch() {
    if (!this.torchSupported || !this.track?.applyConstraints) {
      return false;
    }
    const nextState = !this.torchOn;
    try {
      await this.track.applyConstraints({ advanced: [{ torch: nextState }] });
      this.torchOn = nextState;
    } catch {
      this.torchOn = false;
    }
    return this.torchOn;
  }

  /**
   * Capture a single still image.
   * Prefers ImageCapture.takePhoto() for full sensor resolution; falls back to
   * lossless PNG canvas grab at native video resolution.
   */
  async captureFrame() {
    if (!this.stream || !this.track) {
      throw new Error("Camera stream is not active.");
    }

    if (this.imageCapture && typeof this.imageCapture.takePhoto === "function") {
      try {
        const blob = await this.imageCapture.takePhoto();
        if (blob && blob.size > 0 && ["image/jpeg", "image/png", "image/webp"].includes(blob.type)) {
          return {
            blob,
            source: "image_capture",
            capturedAt: new Date().toISOString(),
            torchOn: this.torchSupported ? this.torchOn : null,
            settingsReported: this.getReportedSettings(),
          };
        }
      } catch {
        // Fall through to canvas grab cleanly
      }
    }

    const width = this.videoEl.videoWidth;
    const height = this.videoEl.videoHeight;
    if (!width || !height) {
      throw new Error("Video frame is not ready yet. Please wait a second and try again.");
    }

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(this.videoEl, 0, 0, width, height);

    const blob = await new Promise((resolve, reject) => {
      canvas.toBlob(
        (b) => (b ? resolve(b) : reject(new Error("Failed to encode canvas frame as PNG."))),
        "image/png"
      );
    });

    return {
      blob,
      source: "canvas_grab",
      capturedAt: new Date().toISOString(),
      torchOn: this.torchSupported ? this.torchOn : null,
      settingsReported: this.getReportedSettings(),
    };
  }

  stop() {
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
    }
    this.stream = null;
    this.track = null;
    this.imageCapture = null;
    this.torchSupported = false;
    this.torchOn = false;
    if (this.videoEl) {
      this.videoEl.srcObject = null;
    }
  }
}
