// Place points exactly, with a mouse or a finger, using a magnifier.
const ZOOM = 5;
const MAX_PINCH = 8;
const $ = (id) => document.getElementById(id);

export const isFinger = (event) => event.pointerType === 'touch';

/**
 * A mouse places a point when pressed. A finger hides what it touches, so it can be dragged
 * to the right spot first, and places the point when lifted. A second finger cancels, and the two
 * then move and zoom the picture.
 * place(event) and move(event) get pointer events; leave() ends the aiming.
 */
export function aim(overlay, { place, move, leave, zoom = null }) {
  let finger = null;
  const touches = new Map(); // Where each finger is.
  const letGo = ({ pointerId }) => {
    if (touches.delete(pointerId) && touches.size === 1) zoom?.onChange();
  };
  const stop = () => { finger = null; leave(); };
  overlay.addEventListener('pointerdown', (event) => {
    if (event.button !== 0) return;
    if (!isFinger(event)) return place(event);
    if (event.isPrimary) touches.clear(); // It is the first finger, whatever was missed before.
    touches.set(event.pointerId, [event.clientX, event.clientY]);
    if (!event.isPrimary) {
      overlay.setPointerCapture(event.pointerId);
      return stop();
    }
    finger = event.pointerId;
    overlay.setPointerCapture(finger);
    move(event);
  });
  overlay.addEventListener('pointermove', (event) => {
    if (!isFinger(event) || event.pointerId === finger) move(event);
    if (!touches.has(event.pointerId)) return;
    const before = [...touches.values()];
    touches.set(event.pointerId, [event.clientX, event.clientY]);
    if (before.length === 2) zoom?.pinch(before, [...touches.values()]);
  });
  overlay.addEventListener('pointerup', (event) => {
    letGo(event);
    if (event.pointerId !== finger) return;
    stop();
    place(event);
  });
  overlay.addEventListener('pointercancel', (event) => { letGo(event); stop(); });
  overlay.addEventListener('pointerleave', stop);
}

/** Makes the picture and its overlay larger than their frame, root. See .pair-view in style.css. */
export class Zoom {
  constructor(root, overlay, onChange = () => {}) {
    Object.assign(this, { root, overlay, onChange });
    this.whole = document.createElement('button');
    Object.assign(this.whole, { type: 'button', className: 'cr-btn sm whole', textContent: 'Whole picture', onclick: () => this.reset() });
    root.append(this.whole);
    this.#set(1, 0, 0);
  }

  reset() {
    if (this.scale === 1) return;
    this.#set(1, 0, 0);
    this.onChange();
  }

  /** Keep what is under two fingers under them. */
  pinch(before, after) {
    const { left, top } = this.root.getBoundingClientRect();
    const middle = ([a, b]) => [(a[0] + b[0]) / 2 - left, (a[1] + b[1]) / 2 - top];
    const spread = ([a, b]) => Math.max(1, Math.hypot(a[0] - b[0], a[1] - b[1]));
    const scale = Math.min(Math.max((this.scale * spread(after)) / spread(before), 1), MAX_PINCH);
    const [from, to] = [middle(before), middle(after)];
    const [x, y] = [this.x, this.y].map((value, axis) => to[axis] - ((from[axis] - value) * scale) / this.scale);
    this.#set(scale, x, y);
  }

  #set(scale, x, y) {
    const { overlay } = this;
    // Without leaving a gap at an edge.
    const inside = (value, size) => Math.min(0, Math.max(value, (size / (this.scale ?? 1)) * (1 - scale)));
    [this.x, this.y] = [inside(x, overlay.clientWidth), inside(y, overlay.clientHeight)];
    this.scale = scale;
    // Real sizes, not a transform: some browsers would then give wrong places for touches.
    const { style } = this.root;
    style.setProperty('--zoom', scale);
    style.setProperty('--x', `${this.x}px`);
    style.setProperty('--y', `${this.y}px`);
    this.whole.hidden = scale === 1;
  }
}

/** Show the pixels of a canvas around a place, next to the pointer. */
export function showLoupe(picture, [x, y], event) {
  const loupe = $('loupe');
  loupe.hidden = false;
  const { width, height } = loupe;
  const span = width / ZOOM;
  const context = loupe.getContext('2d');
  context.imageSmoothingEnabled = false;
  context.fillStyle = '#000';
  context.fillRect(0, 0, width, height);
  context.drawImage(picture, x + 0.5 - span / 2, y + 0.5 - span / 2, span, span, 0, 0, width, height);
  context.strokeStyle = getComputedStyle(loupe).borderColor;
  context.beginPath();
  const middle = width / 2;
  for (const [across, down] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
    context.moveTo(middle + across * 5, middle + down * 5);
    context.lineTo(middle + across * middle, middle + down * middle);
  }
  context.stroke();
  const { offsetWidth: wide, offsetHeight: high } = loupe;
  let left = event.clientX + 24 + wide > innerWidth ? event.clientX - 24 - wide : event.clientX + 24;
  let top = event.clientY - 24 - high;
  if (isFinger(event)) {
    // Above the finger, or beside it near the top of the screen.
    top = event.clientY - 56 - high;
    left = event.clientX - wide / 2;
    if (top < 0) left = event.clientX > innerWidth / 2 ? event.clientX - 48 - wide : event.clientX + 48;
    left = Math.min(Math.max(left, 4), innerWidth - wide - 4);
  }
  loupe.style.left = `${left}px`;
  loupe.style.top = `${Math.max(0, top)}px`;
}

export const hideLoupe = () => { $('loupe').hidden = true; $('loupe').classList.remove('snapped'); };
