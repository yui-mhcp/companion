/*
 * The camera of the push-to-talk : while it is on, each push carries a snapshot of the current
 * frame (uploaded first, then referenced by the input).
 */
import { MAX_IMAGE_SIZE, toJpeg } from "./images.js";

var MAX_PHOTO_SIZE = MAX_IMAGE_SIZE;    // a raw camera frame weighs several MB, and the LLM does not need it

export function Camera(video) {
  this.video = video;
  this.stream = null;
}

Camera.prototype.isOn = function () { return this.stream !== null; };

Camera.prototype.open = function () {
  var self = this;
  return navigator.mediaDevices.getUserMedia({
    video: { facingMode: { ideal: "environment" } }, audio: false
  }).then(function (stream) {
    self.stream = stream;
    self.video.srcObject = stream;
  });
};

Camera.prototype.close = function () {
  if (this.stream) this.stream.getTracks().forEach(function (t) { t.stop(); });
  this.stream = null;
  this.video.srcObject = null;
};

/* The current frame as a downscaled JPEG blob, or null if the camera is off. */
Camera.prototype.snapshot = function () {
  var video = this.video;
  if (!this.stream || !video.videoWidth) return Promise.resolve(null);
  return toJpeg(video, video.videoWidth, video.videoHeight, MAX_PHOTO_SIZE);
};
