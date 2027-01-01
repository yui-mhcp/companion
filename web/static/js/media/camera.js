/*
 * The camera of the push-to-talk : while it is on, each push carries a snapshot of the current
 * frame (uploaded first, then referenced by the input).
 */
import { toJpeg } from "./images.js";

export class Camera {
  constructor(video) {
    this.video = video;
    this.stream = null;
  }

  isOn() { return this.stream !== null; }

  open() {
    return navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" } }, audio: false
    }).then((stream) => {
      this.stream = stream;
      this.video.srcObject = stream;
    });
  }

  close() {
    if (this.stream) this.stream.getTracks().forEach((t) => { t.stop(); });
    this.stream = null;
    this.video.srcObject = null;
  }

  /* The current frame as a downscaled JPEG blob, or null if the camera is off. */
  snapshot() {
    const video = this.video;
    if (!this.stream || !video.videoWidth) return Promise.resolve(null);
    return toJpeg(video, video.videoWidth, video.videoHeight);
  }
}
