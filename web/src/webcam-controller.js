/**
 * Live Webcam Streaming Controller with LMFlow-style drop-oldest backpressure.
 * Captures frames via getUserMedia and delivers them sequentially to the active
 * pipeline without ever queuing stale frames.
 */

export function hasWebcamSupport() {
  return (
    typeof navigator !== "undefined" &&
    Boolean(navigator.mediaDevices && typeof navigator.mediaDevices.getUserMedia === "function")
  );
}

export class WebcamController {
  constructor() {
    this.stream = null;
    this.video = null;
    this.captureCanvas = null;
    this.captureCtx = null;
    this.active = false;
    this.paused = false;
    this.busy = false;
    this.rafId = 0;
    this.facingMode = "user";
    this.onFrame = null;
    this.onMetrics = null;
    this.droppedFrames = 0;
    this.frameTimes = [];
    this.lastFrameTimestamp = 0;
    this.lastMs = 0;
    this.lastBackend = "";
  }

  async start({ facingMode = "user", maxWidth = 640, onFrame, onMetrics } = {}) {
    this.stop();
    if (!hasWebcamSupport()) {
      throw new Error("getUserMedia unavailable");
    }
    this.facingMode = facingMode;
    this.maxWidth = maxWidth;
    this.onFrame = onFrame;
    this.onMetrics = onMetrics;
    this.droppedFrames = 0;
    this.frameTimes = [];
    this.paused = false;
    this.busy = false;

    const constraints = {
      audio: false,
      video: {
        facingMode: { ideal: facingMode },
        width: { ideal: 640, max: 1280 },
        height: { ideal: 360, max: 720 },
        frameRate: { ideal: 30, max: 30 },
      },
    };

    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    this.stream = stream;

    const video = document.createElement("video");
    video.playsInline = true;
    video.muted = true;
    video.autoplay = true;
    video.srcObject = stream;
    await video.play();
    this.video = video;

    this.captureCanvas = document.createElement("canvas");
    this.captureCtx = this.captureCanvas.getContext("2d", { willReadFrequently: true });
    this.active = true;
    this._scheduleLoop();
    return {
      width: video.videoWidth || 640,
      height: video.videoHeight || 360,
      facingMode: this.facingMode,
    };
  }

  stop() {
    this.active = false;
    this.paused = false;
    this.busy = false;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        try {
          track.stop();
        } catch {
          // ignore
        }
      }
      this.stream = null;
    }
    if (this.video) {
      this.video.srcObject = null;
      this.video = null;
    }
    if (this.captureCanvas) {
      this.captureCanvas.width = 0;
      this.captureCanvas.height = 0;
      this.captureCanvas = null;
      this.captureCtx = null;
    }
  }

  togglePause() {
    if (!this.active) return false;
    this.paused = !this.paused;
    return this.paused;
  }

  async flipCamera() {
    if (!this.active) return;
    const nextFacing = this.facingMode === "user" ? "environment" : "user";
    return this.start({
      facingMode: nextFacing,
      maxWidth: this.maxWidth,
      onFrame: this.onFrame,
      onMetrics: this.onMetrics,
    });
  }

  getMetrics() {
    const now = performance.now();
    this.frameTimes = this.frameTimes.filter((ts) => now - ts < 1200);
    const fps =
      this.frameTimes.length >= 2
        ? ((this.frameTimes.length - 1) * 1000) /
          Math.max(1, this.frameTimes[this.frameTimes.length - 1] - this.frameTimes[0])
        : 0;
    return {
      active: this.active,
      paused: this.paused,
      fps,
      lastMs: this.lastMs,
      dropped: this.droppedFrames,
      backend: this.lastBackend,
      width: this.captureCanvas?.width || 0,
      height: this.captureCanvas?.height || 0,
      facingMode: this.facingMode,
    };
  }

  _scheduleLoop() {
    const tick = () => {
      if (!this.active) return;
      this.rafId = requestAnimationFrame(tick);
      if (this.paused || !this.video || this.video.readyState < 2) return;

      const curTime = this.video.currentTime;
      if (curTime === this.lastFrameTimestamp) return;
      if (this.busy) {
        this.droppedFrames += 1;
        this.lastFrameTimestamp = curTime;
        return;
      }

      const vw = this.video.videoWidth;
      const vh = this.video.videoHeight;
      if (!vw || !vh) return;
      this.lastFrameTimestamp = curTime;

      const scale = Math.min(1, (this.maxWidth || 640) / Math.max(vw, vh));
      const tw = Math.max(64, Math.round((vw * scale) / 2) * 2);
      const th = Math.max(64, Math.round((vh * scale) / 2) * 2);
      if (this.captureCanvas.width !== tw || this.captureCanvas.height !== th) {
        this.captureCanvas.width = tw;
        this.captureCanvas.height = th;
      }
      this.captureCtx.save();
      if (this.facingMode === "user") {
        this.captureCtx.translate(tw, 0);
        this.captureCtx.scale(-1, 1);
      }
      this.captureCtx.drawImage(this.video, 0, 0, tw, th);
      this.captureCtx.restore();

      this.busy = true;
      const t0 = performance.now();
      Promise.resolve(this.onFrame?.(this.captureCanvas))
        .then((meta) => {
          this.lastMs = performance.now() - t0;
          if (meta?.ep) this.lastBackend = meta.ep;
          this.frameTimes.push(performance.now());
          this.onMetrics?.(this.getMetrics());
        })
        .catch(() => {
          // frame error handled by caller
        })
        .finally(() => {
          this.busy = false;
        });
    };
    this.rafId = requestAnimationFrame(tick);
  }
}
