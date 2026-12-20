// Calibrate from an object of known size, such as a bank card. The page finds its corners itself.
import { Zoom, aim, hideLoupe, showLoupe } from './aim.js';
import { formatLength, parseLength } from './units.js';

const SVG = 'http://www.w3.org/2000/svg';
const $ = (id) => document.getElementById(id);
const SIZES = { card: [0.0856, 0.05398], letter: [0.2159, 0.2794], a4: [0.21, 0.297] }; // In metres.

const base64 = (canvas) => canvas.toDataURL('image/jpeg', 0.95).split(',')[1];

function shape(tag, attributes) {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  return node;
}

export class ObjectCalibration {
  /**
   * shoot() returns a picture as { canvas, ... }, or throws an Error that says why not.
   * lookThrough() returns what the camera sees now, or null.
   * save(picture, reply, base) keeps the result. base is the object as { kind, size }, or null for the grid. useBox() starts the way without recognition.
   */
  constructor({ shoot, lookThrough, save, useBox, getUnit }) {
    Object.assign(this, { shoot, lookThrough, save, getUnit });
    this.dialog = $('object');
    this.view = this.dialog.querySelector('.object-view');
    this.canvas = this.view.querySelector('canvas');
    this.overlay = this.view.querySelector('svg');
    this.zoom = new Zoom(this.view, this.overlay);
    aim(this.overlay, {
      zoom: this.zoom, leave: hideLoupe,
      place: (event) => this.#place(event),
      move: (event) => {
        const at = this.#choosing && this.#position(event);
        if (at) showLoupe(this.canvas, at, event);
        else hideLoupe();
      },
    });
    $('object-kind').value = localStorage.getItem('knownObject') ?? 'card';
    if (!$('object-kind').value) $('object-kind').value = 'card';
    $('object-kind').onchange = () => localStorage.setItem('knownObject', $('object-kind').value);
    $('object-form').addEventListener('change', () => { this.#showFields(); if (this.picture) this.#measure(); });
    $('object-form').addEventListener('submit', (event) => {
      event.preventDefault();
      if (this.result) this.#apply();
      else if (this.picture) this.#retake();
      else this.#take();
    });
    $('object-again').onclick = () => this.#retake();
    $('object-cancel').onclick = () => this.dialog.close();
    $('object-box').onclick = () => { this.dialog.close(); useBox(); };
    this.dialog.addEventListener('close', () => {
      this.run = null;
      this.picture = null;
      hideLoupe();
      document.body.append($('loupe'));
    });
  }

  open() {
    this.dialog.append($('loupe')); // A dialog covers everything outside it.
    this.dialog.showModal();
    this.#showFields();
    this.#retake();
  }

  /** Whether the corners can be marked by hand now. */
  get #choosing() {
    return this.picture && !this.result && !this.run && $('object-kind').value !== 'sheet';
  }

  #showFields() {
    const kind = $('object-kind').value;
    $('object-size').hidden = kind !== 'other';
    $('object-distance-row').hidden = kind === 'sheet';
  }

  #retake() {
    Object.assign(this, { picture: null, result: null, run: null, corners: [] });
    this.zoom.reset();
    this.#say('Lay it flat on a surface of another colour, with all of it in view. Tilt the camera, so that the far side looks smaller.');
    this.#look();
  }

  async #look() {
    if (this.looking) return;
    this.looking = true;
    while (this.dialog.open && !this.picture) {
      const seen = this.lookThrough();
      if (seen) this.#paint(seen);
      await new Promise((resolve) => { setTimeout(resolve, 60); });
    }
    this.looking = false;
  }

  #paint(picture) {
    this.canvas.width = picture.width;
    this.canvas.height = picture.height;
    this.canvas.getContext('2d').drawImage(picture, 0, 0);
    this.overlay.setAttribute('viewBox', `0 0 ${picture.width} ${picture.height}`);
  }

  #take() {
    try {
      this.picture = this.shoot();
    } catch (error) {
      return this.#say(error.message, true);
    }
    this.#paint(this.picture.canvas);
    this.#measure();
  }

  /** The object's sides in metres, null for the printed grid, or undefined if they are missing. */
  #size() {
    const kind = $('object-kind').value;
    if (kind === 'sheet') return null;
    if (SIZES[kind]) return SIZES[kind];
    const sides = ['object-width', 'object-height'].map((id) => parseLength($(id).value, this.getUnit()));
    return sides.every(Boolean) ? sides : undefined;
  }

  async #measure() {
    this.result = null;
    const size = this.#size();
    const tape = $('object-kind').value === 'sheet' ? '' : $('object-distance').value.trim();
    const distance = tape ? parseLength(tape, this.getUnit()) : null;
    this.run = null;
    if (size === undefined) return this.#say('Enter the width and height of the object, such as 100 mm or 4 in.', true);
    if (tape && !distance) return this.#say('Enter the distance as a length, such as 11.5 in or 292 mm, or leave it empty.', true);
    const run = {};
    this.run = run;
    this.#say('Looking for it…');
    let reply;
    try {
      const response = await fetch('/api/object', {
        method: 'POST',
        body: JSON.stringify({
          picture: base64(this.picture.canvas), size, distance, corners: size && this.corners.length === 4 ? this.corners : null,
        }),
      });
      if (!response.ok) throw new Error();
      reply = await response.json();
    } catch {
      reply = { error: 'Could not measure it. Check that “da3d ui” is running; restart it if it was updated.' };
    }
    if (this.run !== run) return;
    this.run = null;
    this.outline = reply.corners ?? null;
    if (reply.error) {
      if (this.corners.length === 4) this.corners = []; // So that they can be marked again.
      return this.#say(reply.error, true);
    }
    this.result = reply;
    this.#say(`Found it, ${formatLength(reply.distance, this.getUnit())} from the lens to ${size ? 'its middle' : 'the middle of the picture'}. `
      + (distance ? 'Does the outline fit?' : 'Does the outline fit, and is that distance about right?'));
  }

  #apply() {
    const { picture, result } = this;
    const size = this.#size();
    this.dialog.close();
    const kind = $('object-kind').value;
    this.save(picture, result, kind === 'sheet' ? null : { kind, size });
  }

  #position(event) {
    const { x, y } = new DOMPoint(event.clientX, event.clientY).matrixTransform(this.overlay.getScreenCTM().inverse());
    return x >= 0 && y >= 0 && x < this.canvas.width && y < this.canvas.height ? [x - 0.5, y - 0.5] : null;
  }

  #place(event) {
    const at = this.#choosing && this.#position(event);
    if (!at) return;
    this.outline = null;
    this.corners.push(at);
    if (this.corners.length === 4) this.#measure();
    else this.#say(`Mark its other corners. ${4 - this.corners.length} to go.`);
  }

  #say(text, isError = false) {
    $('object-message').textContent = text;
    $('object-message').classList.toggle('error', isError);
    $('object-main').textContent = this.run ? 'Looking…' : this.result ? 'Use this' : this.picture ? 'Try again' : 'Take picture';
    $('object-main').disabled = Boolean(this.run);
    $('object-again').hidden = !this.result;
    const nodes = [];
    const ring = (points, kind) => shape('polygon', { points: points.map(([x, y]) => `${x + 0.5},${y + 0.5}`).join(' '), class: kind });
    if (this.picture && this.outline) nodes.push(ring(this.outline, 'casing'), ring(this.outline, 'block'));
    const radius = this.canvas.width / 120;
    if (this.picture && !this.result) for (const [x, y] of this.corners) nodes.push(shape('circle', { cx: x + 0.5, cy: y + 0.5, r: radius, class: 'mark' }));
    this.overlay.replaceChildren(...nodes);
  }
}
