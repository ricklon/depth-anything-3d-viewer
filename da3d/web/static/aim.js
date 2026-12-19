// Place points exactly, with a mouse or a finger, using a magnifier.
const ZOOM = 5;
const $ = (id) => document.getElementById(id);

export const isFinger = (event) => event.pointerType === 'touch';

/**
 * A mouse places a point when pressed. A finger hides what it touches, so it can be dragged
 * to the right spot first, and places the point when lifted. A second finger cancels.
 * place(event) and move(event) get pointer events; leave() ends the aiming.
 */
export function aim(overlay, { place, move, leave }) {
  let finger = null;
  const stop = () => { finger = null; leave(); };
  overlay.addEventListener('pointerdown', (event) => {
    if (event.button !== 0) return;
    if (!isFinger(event)) return place(event);
    if (!event.isPrimary) return stop();
    finger = event.pointerId;
    overlay.setPointerCapture(finger);
    move(event);
  });
  overlay.addEventListener('pointermove', (event) => { if (!isFinger(event) || event.pointerId === finger) move(event); });
  overlay.addEventListener('pointerup', (event) => {
    if (event.pointerId !== finger) return;
    stop();
    place(event);
  });
  overlay.addEventListener('pointercancel', stop);
  overlay.addEventListener('pointerleave', stop);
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

export const hideLoupe = () => { $('loupe').hidden = true; };
