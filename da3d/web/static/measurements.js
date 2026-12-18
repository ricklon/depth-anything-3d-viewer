// The measurement overlay, list, calibration dialog and CSV download.
import { calibrate, formatDepth, formatLength, read, resolve, toCsv } from './measure.js';

const SVG = 'http://www.w3.org/2000/svg';
const DRAG_PIXELS = 6; // Shorter drags count as clicks.
const FOCAL_RANGE = [100, 3000];
const $ = (id) => document.getElementById(id);

function element(tag, properties = {}, children = []) {
  const node = document.createElement(tag);
  Object.assign(node, properties);
  node.append(...children);
  return node;
}

function shapeNode(tag, attributes, text = '') {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.textContent = text;
  return node;
}

export class Measurements {
  /** getCalibration(source) and setCalibration(source, value) are supplied by the page. */
  constructor({ getCalibration, setCalibration, showStatus }) {
    Object.assign(this, { getCalibration, setCalibration, showStatus });
    this.overlay = $('overlay');
    this.frame = null;
    this.draft = null;
    this.items = [];
    try {
      // Kept for this tab only, so that a refresh does not lose them.
      this.items = JSON.parse(sessionStorage.getItem('measurements')) ?? [];
    } catch { /* Start empty if the saved list is unreadable. */ }
    this.nextId = Math.max(0, ...this.items.map((item) => item.id)) + 1;
    this.#listen();
    this.#buildRows();
  }

  /** Called for every new frame: frame = { depth, source }. */
  update(frame) {
    this.frame = frame;
    this.overlay.setAttribute('viewBox', `0 0 ${frame.depth.width} ${frame.depth.height}`);
    this.refresh();
  }

  refresh() {
    this.#drawOverlay();
    for (const item of this.items) this.#fillRow(item);
  }

  #listen() {
    const { overlay } = this;
    overlay.addEventListener('pointerdown', (event) => {
      if (event.button !== 0 || !this.frame) return;
      event.preventDefault();
      const start = this.#position(event);
      const { width, height } = this.frame.depth;
      if (start.x < 0 || start.y < 0 || start.x >= width || start.y >= height) return;
      overlay.setPointerCapture(event.pointerId);
      this.draft = { start, end: start };
    });
    overlay.addEventListener('pointermove', (event) => {
      if (!this.draft) return;
      this.draft.end = this.#position(event);
      this.#drawOverlay();
    });
    overlay.addEventListener('pointerup', () => {
      if (!this.draft) return;
      const shape = this.#draftShape();
      this.draft = null;
      this.#add(shape);
    });
    const cancel = () => { this.draft = null; this.#drawOverlay(); };
    overlay.addEventListener('pointercancel', cancel);
    addEventListener('keydown', (event) => { if (event.key === 'Escape') cancel(); });

    $('clear-measurements').onclick = () => { this.items = []; this.#changed(); };
    $('download-measurements').onclick = () => this.#download();
    $('calibrate-form').addEventListener('submit', (event) => {
      event.preventDefault();
      this.#saveCalibration();
    });
    $('calibrate-cancel').onclick = () => $('calibrate').close();
    $('calibrate-reset').onclick = () => {
      this.setCalibration(this.calibrating.source, null);
      $('calibrate').close();
    };
  }

  /** Pointer position in frame pixels. */
  #position(event) {
    const point = new DOMPoint(event.clientX, event.clientY)
      .matrixTransform(this.overlay.getScreenCTM().inverse());
    return { x: point.x, y: point.y };
  }

  #draftShape() {
    const { start, end } = this.draft;
    const { width, height } = this.frame.depth;
    const x2 = Math.min(Math.max(end.x, 0), width);
    const y2 = Math.min(Math.max(end.y, 0), height);
    const box = {
      x: Math.min(start.x, x2), y: Math.min(start.y, y2),
      width: Math.abs(x2 - start.x), height: Math.abs(y2 - start.y),
    };
    return Math.min(box.width, box.height) < DRAG_PIXELS ? { ...start, width: 0, height: 0 } : box;
  }

  #add(shape) {
    const { depth, source } = this.frame;
    const reading = read(depth, shape);
    if (!reading) {
      this.#drawOverlay();
      this.showStatus('The model has no depth there. Try another spot.', true);
      return;
    }
    this.showStatus();
    const id = this.nextId++;
    this.items.push({
      id, shape, reading, source, metric: depth.metric, time: new Date().toISOString(),
      frame: [depth.width, depth.height], name: `${shape.width ? 'Box' : 'Point'} ${id}`,
    });
    this.#changed();
  }

  #changed() {
    this.#save();
    this.#buildRows();
    this.refresh();
  }

  #save() {
    sessionStorage.setItem('measurements', JSON.stringify(this.items));
  }

  #recorded(item) {
    return resolve(item.reading, item.shape, item.metric, this.getCalibration(item.source));
  }

  /** The same spot in the current frame, if it comes from the same source and model. */
  #live(item) {
    const { frame } = this;
    if (!frame || frame.source !== item.source || frame.depth.metric !== item.metric
      || frame.depth.width !== item.frame[0] || frame.depth.height !== item.frame[1]) return null;
    return resolve(read(frame.depth, item.shape), item.shape, item.metric, this.getCalibration(item.source));
  }

  #drawOverlay() {
    const nodes = [];
    for (const item of this.items) {
      const live = this.#live(item);
      if (this.frame?.source !== item.source || !live) continue;
      nodes.push(...this.#mark(item.shape, `${item.id}: ${formatDepth(live.depth, item.metric)}`));
    }
    if (this.draft) nodes.push(...this.#mark(this.#draftShape(), '', 'draft'));
    this.overlay.replaceChildren(...nodes);
  }

  #mark({ x, y, width, height }, text, kind = '') {
    const { width: frameWidth } = this.frame.depth;
    const mark = width
      ? shapeNode('rect', { x, y, width, height, class: kind })
      : shapeNode('circle', { cx: x, cy: y, r: 3, class: kind });
    const right = x > frameWidth * 0.75;
    const label = shapeNode('text', {
      x: width ? x + 3 : x + (right ? -6 : 6), y: width ? y + 11 : y + 3,
      'text-anchor': right && !width ? 'end' : 'start',
    }, text);
    return [mark, label];
  }

  #buildRows() {
    $('measurements').hidden = !this.items.length;
    this.rows = new Map();
    $('measurement-rows').replaceChildren(...this.items.map((item) => {
      const name = element('input', { value: item.name, ariaLabel: `Name of measurement ${item.id}` });
      name.oninput = () => { item.name = name.value; this.#save(); };
      const cells = { recorded: element('td'), live: element('td'), size: element('td'), range: element('td') };
      const fix = element('button', {
        type: 'button', textContent: 'Calibrate', hidden: !item.metric, onclick: () => this.#openCalibration(item),
      });
      const remove = element('button', {
        type: 'button', textContent: 'Delete', ariaLabel: `Delete ${item.name}`,
        onclick: () => { this.items = this.items.filter((other) => other !== item); this.#changed(); },
      });
      this.rows.set(item.id, cells);
      return element('tr', {}, [
        element('td', { textContent: item.id }), element('td', {}, [name]),
        cells.recorded, cells.live, cells.size, cells.range, element('td', {}, [fix, ' ', remove]),
      ]);
    }));
    for (const item of this.items) this.#fillRow(item);
  }

  #fillRow(item) {
    const cells = this.rows.get(item.id);
    const recorded = this.#recorded(item);
    const live = this.#live(item);
    cells.recorded.textContent = formatDepth(recorded.depth, item.metric);
    cells.live.textContent = live ? formatDepth(live.depth, item.metric) : '–';
    cells.size.textContent = recorded.width ? `${formatLength(recorded.width)} × ${formatLength(recorded.height)}` : '–';
    cells.range.textContent = item.shape.width
      ? `${formatDepth(recorded.low, item.metric)} – ${formatDepth(recorded.high, item.metric)}` : '–';
  }

  #openCalibration(item) {
    this.calibrating = item;
    const recorded = this.#recorded(item);
    $('calibrate-name').textContent = `${item.name} (${item.source})`;
    $('calibrate-distance').value = '';
    $('calibrate-distance').placeholder = (recorded.depth * 100).toFixed(0);
    $('calibrate-width').value = '';
    $('calibrate-width').placeholder = recorded.width ? (recorded.width * 100).toFixed(1) : '';
    $('calibrate-width-row').hidden = !recorded.width;
    $('calibrate-error').textContent = '';
    $('calibrate').showModal();
  }

  #saveCalibration() {
    const item = this.calibrating;
    const distance = Number($('calibrate-distance').value) / 100;
    const width = item.shape.width ? Number($('calibrate-width').value) / 100 : 0;
    if (!distance && !width) {
      $('calibrate-error').textContent = 'Enter a real measurement.';
      return;
    }
    const result = calibrate(item.reading, item.shape, this.getCalibration(item.source), { distance, width });
    if (result.focal < FOCAL_RANGE[0] || result.focal > FOCAL_RANGE[1]) {
      $('calibrate-error').textContent = 'That width does not fit that distance. Check both numbers are in centimetres.';
      return;
    }
    this.setCalibration(item.source, result);
    $('calibrate').close();
  }

  #download() {
    const round = (value) => (value === undefined ? undefined : Number(value.toFixed(4)));
    const csv = toCsv(this.items.map((item) => {
      const value = this.#recorded(item);
      const { shape } = item;
      return [
        item.name, shape.width ? 'box' : 'point', item.source, item.time, item.metric ? 'm' : 'relative',
        round(value.depth), round(value.width), round(value.height), round(value.low), round(value.high),
        Math.round(shape.x), Math.round(shape.y), Math.round(shape.width), Math.round(shape.height),
      ];
    }));
    const link = element('a', {
      href: URL.createObjectURL(new Blob([csv], { type: 'text/csv' })), download: 'da3d-measurements.csv',
    });
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
}
