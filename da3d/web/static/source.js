// Camera, file and test-pattern sources that all draw frames onto one canvas.
const MAX_SIDE = 480; // Matches the default --max-res of `da3d webcam3d`.
const MAX_STILL_SIDE = 1920; // The server's limit.

/** How much a picture shrinks to become a frame for the model. */
export const frameScale = (width, height) => Math.min(1, MAX_SIDE / Math.max(width, height));

export class FrameSource {
  constructor() {
    this.canvas = document.createElement('canvas');
    this.context = this.canvas.getContext('2d');
    this.media = null; // The full-size image or video, if any.
    this.draw = null;
    this.release = () => {};
    this.lastTime = -1;
  }

  #fit(width, height) {
    const scale = frameScale(width, height);
    this.canvas.width = Math.round(width * scale);
    this.canvas.height = Math.round(height * scale);
  }

  async openCamera(deviceId, onEnded) {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        // Until a camera is chosen, phones should use the one on the back.
        ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: { ideal: 'environment' } }),
        width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 },
      },
    });
    stream.getVideoTracks()[0].addEventListener('ended', onEnded);
    try {
      await this.#openVideo((video) => { video.srcObject = stream; });
    } catch (error) {
      stream.getTracks().forEach((track) => track.stop());
      throw error;
    }
    const releaseVideo = this.release;
    this.release = () => { stream.getTracks().forEach((track) => track.stop()); releaseVideo(); };
    return stream.getVideoTracks()[0];
  }

  async openFile(file) {
    const url = URL.createObjectURL(file);
    try {
      if (file.type.startsWith('image/')) {
        const image = new Image();
        image.src = url;
        await image.decode();
        this.#fit(image.naturalWidth, image.naturalHeight);
        this.media = image;
        this.draw = () => { this.#paint(image); return true; };
        this.release = () => URL.revokeObjectURL(url);
      } else {
        await this.#openVideo((video) => { video.src = url; video.loop = true; });
        const releaseVideo = this.release;
        this.release = () => { releaseVideo(); URL.revokeObjectURL(url); };
      }
    } catch (error) {
      URL.revokeObjectURL(url);
      throw new Error(`This browser cannot open ${file.name}`, { cause: error });
    }
  }

  openPattern() {
    this.#fit(480, 360);
    const { context, canvas } = this;
    this.draw = () => {
      const { width, height } = canvas;
      const floor = context.createLinearGradient(0, 0, 0, height);
      floor.addColorStop(0, '#9fb7cc');
      floor.addColorStop(0.5, '#d8dfe5');
      floor.addColorStop(0.5, '#59483a');
      floor.addColorStop(1, '#a58a6c');
      context.fillStyle = floor;
      context.fillRect(0, 0, width, height);
      const x = width * (0.5 + 0.28 * Math.sin(performance.now() / 900));
      const y = height * 0.58;
      const ball = context.createRadialGradient(x - 22, y - 26, 6, x, y, 70);
      ball.addColorStop(0, '#ffd9b0');
      ball.addColorStop(0.5, '#e0662f');
      ball.addColorStop(1, '#6a2308');
      context.fillStyle = ball;
      context.beginPath();
      context.arc(x, y, 70, 0, Math.PI * 2);
      context.fill();
      return true;
    };
    this.release = () => {};
  }

  async #openVideo(attach) {
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    attach(video);
    await video.play();
    this.#fit(video.videoWidth, video.videoHeight);
    this.lastTime = -1;
    this.media = video;
    this.draw = () => {
      if (video.currentTime === this.lastTime) return false; // No new frame yet.
      this.lastTime = video.currentTime;
      this.#paint(video);
      return true;
    };
    this.release = () => { video.pause(); video.srcObject = null; video.removeAttribute('src'); };
  }

  #paint(media) {
    this.context.drawImage(media, 0, 0, this.canvas.width, this.canvas.height);
  }

  toJpeg() {
    return new Promise((resolve, reject) => {
      this.canvas.toBlob(
        (blob) => (blob ? resolve(blob) : reject(new Error('Could not encode the frame'))),
        'image/jpeg', 0.9,
      );
    });
  }

  /** Ask the camera for a larger picture, for a photo. Wait until it arrives, but not for long. */
  async sharpen() {
    const { media } = this;
    const track = media?.srcObject?.getVideoTracks()[0];
    if (!track) return;
    const before = media.videoWidth;
    try {
      await track.applyConstraints({ width: { ideal: 1920 }, height: { ideal: 1440 }, frameRate: { ideal: 30 } });
    } catch { return; } // The usual size will do.
    for (let wait = 0; wait < 15 && this.media === media && media.videoWidth === before; wait++) {
      await new Promise((done) => { setTimeout(done, 100); });
    }
  }

  /** Make a still the frame that the model gets. */
  use(still) {
    this.#fit(still.width, still.height);
    this.#paint(still);
  }

  /** The current picture at full size, for measuring. */
  still() {
    const { media, canvas } = this;
    const width = media?.videoWidth || media?.naturalWidth || canvas.width;
    const height = media?.videoHeight || media?.naturalHeight || canvas.height;
    const scale = Math.min(1, MAX_STILL_SIDE / Math.max(width, height));
    const still = document.createElement('canvas');
    still.width = Math.round(width * scale);
    still.height = Math.round(height * scale);
    still.getContext('2d').drawImage(media ?? canvas, 0, 0, still.width, still.height);
    return still;
  }

  close() {
    this.release();
    this.release = () => {};
    this.draw = null;
    this.media = null;
  }
}
