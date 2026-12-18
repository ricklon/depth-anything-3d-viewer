// Calibrate from a picture of a square grid, such as a cutting mat.
import { planeNormal, read } from './measure.js';
import { formatLength, parseLength } from './units.js';

const SVG = 'http://www.w3.org/2000/svg';
const $ = (id) => document.getElementById(id);

const median = (values) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];

/** Compare the model's depth with the true distance of each grid corner. */
export function matchDepth(depth, { corners, plane: [a, b, c] }) {
  const ratios = [];
  for (const [x, y] of corners) {
    const reading = read(depth, { x, y, width: 0, height: 0 });
    if (reading?.depth > 0) ratios.push(1 / (a * x + b * y + c) / reading.depth);
  }
  if (ratios.length < 4) return null;
  const scale = median(ratios);
  return { scale, error: median(ratios.map((ratio) => Math.abs(scale / ratio - 1))) };
}

export class GridCalibration {
  constructor({ getCalibration, setCalibration, getUnit, showStatus, onClose }) {
    Object.assign(this, { getCalibration, setCalibration, getUnit, showStatus, onClose });
    this.frame = null; // The frozen picture and depth while calibrating.
    this.overlay = $('grid-overlay');
    this.overlay.addEventListener('pointerdown', (event) => {
      if (event.button === 0) this.#click(event);
    });
    $('grid-form').addEventListener('submit', (event) => {
      event.preventDefault();
      if (this.result) this.#apply();
      else this.#find();
    });
    $('grid-form').addEventListener('input', () => this.#setResult(null));
    $('grid-restart').onclick = () => this.#restart();
    $('grid-cancel').onclick = () => this.close();
    addEventListener('keydown', (event) => { if (event.key === 'Escape') this.close(); });
  }

  get active() {
    return this.frame !== null;
  }

  /** frame = { depth, source, canvas }, where canvas shows the matching picture. */
  open(frame) {
    const canvas = document.createElement('canvas');
    canvas.width = frame.canvas.width;
    canvas.height = frame.canvas.height;
    canvas.getContext('2d').drawImage(frame.canvas, 0, 0);
    this.frame = { ...frame, canvas };
    this.overlay.setAttribute('viewBox', `0 0 ${canvas.width} ${canvas.height}`);
    this.overlay.removeAttribute('hidden');
    $('grid-panel').hidden = false;
    if (!$('grid-square').value) $('grid-square').value = this.getUnit() === 'in' ? '1 in' : '10 mm';
    this.#restart();
  }

  close() {
    if (!this.active) return;
    this.frame = null;
    this.overlay.toggleAttribute('hidden', true);
    $('grid-panel').hidden = true;
    this.onClose();
  }

  /** Show the result again, for example after a change of units. */
  refresh() {
    if (this.active) this.#setResult(this.result);
  }

  #restart() {
    this.clicks = [];
    this.#setResult(null);
  }

  #click(event) {
    if (this.clicks.length === 4) return;
    const { x, y } = new DOMPoint(event.clientX, event.clientY)
      .matrixTransform(this.overlay.getScreenCTM().inverse());
    const { width, height } = this.frame.canvas;
    if (x < 0 || y < 0 || x >= width || y >= height) return;
    this.clicks.push([x, y]);
    this.#setResult(null);
  }

  #setResult(result) {
    this.result = result;
    this.run = null; // Ignore a reply to anything older than this.
    const left = 4 - this.clicks.length;
    $('grid-submit').textContent = result ? 'Apply' : 'Find grid';
    $('grid-submit').disabled = left > 0;
    $('grid-message').classList.remove('error');
    $('grid-message').textContent = result ? this.#describe(result)
      : left ? `Click the 4 outside corners of a block of squares, in any order. ${left} to go.`
        : 'Count the squares inside your 4 clicks, enter them above, then press Find grid. Around a single square is 1 across and 1 down.';
    this.#draw();
  }

  #describe({ grid, match }) {
    const unit = this.getUnit();
    const distance = formatLength(grid.distance, unit);
    const focal = `Focal length ${grid.focal.toFixed(0)} px`;
    const depth = `Once corrected, depth is typically within ${Math.max(1, Math.round(match.error * 100))}% on the grid.`;
    const check = !grid.focalMeasured
      ? 'The camera is too straight-on to work out distance, so it is a guess; sizes on the grid are right. Enter a tape-measured distance, or tilt the camera.'
      : this.measured ? 'Matched to your tape measure.' : 'Check that distance with a tape measure if you can.';
    return `Found ${grid.corners.length} corners. The middle of the picture is ${distance} from the lens. ${focal}. ${check} ${depth}`;
  }

  #error(message) {
    $('grid-message').textContent = message;
    $('grid-message').classList.add('error');
  }

  async #find() {
    const unit = this.getUnit();
    const square = parseLength($('grid-square').value, unit);
    const tape = $('grid-distance').value.trim();
    const distance = tape ? parseLength(tape, unit) : null;
    if (!square) return this.#error('Enter the size of one square, such as 1 in or 25.4 mm.');
    if (tape && !distance) return this.#error('Enter the distance as a length, such as 11.5 in or 292 mm, or leave it empty.');

    const { canvas, depth, source } = this.frame;
    const query = new URLSearchParams({
      corners: this.clicks.flat().map((value) => value.toFixed(2)).join(','),
      columns: $('grid-columns').value, rows: $('grid-rows').value,
      square, focal: this.getCalibration(source).focal,
    });
    if (distance) query.set('distance', distance);
    const run = {};
    this.run = run;
    $('grid-submit').disabled = true;
    let reply;
    try {
      const image = await new Promise((resolve) => { canvas.toBlob(resolve, 'image/png'); });
      const response = await fetch(`/api/grid?${query}`, { method: 'POST', body: image });
      if (!response.ok) throw new Error();
      reply = await response.json();
    } catch {
      reply = { error: 'Could not measure the grid. Check that “da3d ui” is running; restart it if it was updated.' };
    }
    if (this.run !== run) return;
    $('grid-submit').disabled = false;
    if (reply.error) return this.#error(reply.error);
    const match = matchDepth(depth, reply);
    if (!match) return this.#error('The model has no depth on the grid. Cancel, then try another view.');
    this.measured = Boolean(distance);
    this.#setResult({ grid: reply, match });
  }

  #apply() {
    const { grid, match } = this.result;
    const { source, canvas } = this.frame;
    this.close();
    this.setCalibration(source, {
      ...this.getCalibration(source), scale: match.scale, focal: grid.focal,
      normal: planeNormal(grid.plane, grid.focal, canvas.width, canvas.height),
    });
    this.showStatus(`Calibrated ${source}. Earlier readings from it are corrected too.`);
  }

  #draw() {
    const dots = (points, radius, kind) => points.map(([x, y]) => {
      const dot = document.createElementNS(SVG, 'circle');
      for (const [name, value] of Object.entries({ cx: x, cy: y, r: radius, class: kind })) dot.setAttribute(name, value);
      return dot;
    });
    this.overlay.replaceChildren(
      ...dots(this.result?.grid.corners ?? [], 2, 'found'), ...dots(this.clicks, 4, 'clicked'),
    );
  }
}
