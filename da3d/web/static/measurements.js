// The measurement overlay, list, calibration dialog and CSV download.
import { calibrate, formatDepth, fromSurface, read, resolve, toCsv } from './measure.js';
import { formatLength, formatSigned, parseLength, toUnit } from './units.js';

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
  /** getCalibration(source), setCalibration(source, value) and getUnit() come from the page. */
  constructor({ getCalibration, setCalibration, getUnit, showStatus }) {
    Object.assign(this, { getCalibration, setCalibration, getUnit, showStatus });
    this.overlay = $('overlay');
    this.frame = null;
    this.draft = null;
    this.choosingSurface = false;
    this.choosingObject = false; // Whether the next box is for calibrating.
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
    const cancel = () => { this.draft = null; this.chooseSurface(false); this.chooseObject(false); this.#drawOverlay(); };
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
    const calibrating = this.choosingObject;
    if (calibrating && !(shape.width && depth.metric)) {
      this.#drawOverlay();
      this.showStatus(depth.metric ? 'Drag a box around the object, from one corner to the opposite one.'
        : 'Metric depth is still starting. Try again in a moment.', true);
      return;
    }
    const reading = read(depth, shape);
    if (!reading) {
      this.#drawOverlay();
      this.showStatus('The model has no depth there. Try another spot.', true);
      return;
    }
    this.showStatus();
    const id = this.nextId++;
    const surface = this.choosingSurface && depth.metric;
    if (surface) this.#dropSurface(source);
    this.chooseSurface(false);
    this.items.push({
      surface,
      id, shape, reading, source, metric: depth.metric, time: new Date().toISOString(),
      frame: [depth.width, depth.height], name: `${surface ? 'Surface' : shape.width ? 'Box' : 'Point'} ${id}`,
    });
    this.#changed();
    if (calibrating) {
      this.chooseObject(false);
      this.#openCalibration(this.items.at(-1), true);
    }
  }

  /** Make the next reading the zero for heights. */
  chooseSurface(choosing) {
    if (choosing) this.choosingObject = false;
    else if (this.choosingObject) return; // The hint is in use.
    this.choosingSurface = choosing;
    $('surface-hint').hidden = !choosing;
    $('surface-hint').textContent = `Click the surface that counts as zero height. Esc cancels.${
      choosing && !this.getCalibration(this.frame?.source).normal
        ? ' Tip: use Calibrate from grid first, so that the camera’s tilt is allowed for.' : ''}`;
  }

  /** Make the next box the object to calibrate from. */
  chooseObject(choosing) {
    if (!choosing && !this.choosingObject) return;
    this.choosingObject = false;
    this.chooseSurface(false);
    this.choosingObject = choosing;
    $('surface-hint').hidden = !choosing;
    if (choosing) {
      $('surface-hint').textContent = 'Drag a box exactly around a flat object of known size that faces the camera, such as a book. Esc cancels.';
    }
  }

  #dropSurface(source) {
    for (const item of this.items) if (item.source === source) item.surface = false;
  }

  /** Position compared with the surface; value(item) gives its recorded or live reading. */
  #offset(item, value, calibration = this.getCalibration(item.source)) {
    const surface = this.items.find((other) => other.surface && other.source === item.source);
    if (!surface || surface === item || !item.metric) return null;
    const [here, zero] = [value(item), value(surface)];
    if (!here || !zero) return null;
    return fromSurface(
      { shape: item.shape, depth: here.depth, frame: item.frame },
      { shape: surface.shape, depth: zero.depth, frame: surface.frame },
      calibration,
    );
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
    const unit = this.getUnit();
    const nodes = [];
    for (const item of this.items) {
      const live = this.#live(item);
      if (this.frame?.source !== item.source || !live) continue;
      const offset = this.#offset(item, (other) => this.#live(other));
      const text = item.surface ? 'surface'
        : offset ? formatSigned(offset.height, unit) : formatDepth(live.depth, item.metric, unit);
      nodes.push(...this.#mark(item.shape, `${item.id}: ${text}`, item.surface ? 'surface' : ''));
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
      const cells = { recorded: element('td'), live: element('td'), size: element('td'), range: element('td'), offset: element('td'), height: element('td') };
      const surface = element('button', {
        type: 'button', className: 'cr-btn sm quiet', textContent: item.surface ? 'Unset surface' : 'Set as surface', hidden: !item.metric,
        onclick: () => {
          const on = !item.surface;
          this.#dropSurface(item.source);
          item.surface = on;
          this.#changed();
        },
      });
      const fix = element('button', {
        type: 'button', className: 'cr-btn sm quiet', textContent: 'Calibrate', hidden: !item.metric, onclick: () => this.#openCalibration(item),
      });
      const remove = element('button', {
        type: 'button', className: 'cr-btn sm quiet', textContent: 'Delete', ariaLabel: `Delete ${item.name}`,
        onclick: () => { this.items = this.items.filter((other) => other !== item); this.#changed(); },
      });
      this.rows.set(item.id, cells);
      return element('tr', {}, [
        element('td', { textContent: item.id }), element('td', {}, [name]),
        cells.recorded, cells.live, cells.size, cells.range, cells.offset, cells.height,
        element('td', {}, [surface, ' ', fix, ' ', remove]),
      ]);
    }));
    for (const item of this.items) this.#fillRow(item);
  }

  #fillRow(item) {
    const unit = this.getUnit();
    const cells = this.rows.get(item.id);
    const recorded = this.#recorded(item);
    const live = this.#live(item);
    cells.recorded.textContent = formatDepth(recorded.depth, item.metric, unit);
    cells.live.textContent = live ? formatDepth(live.depth, item.metric, unit) : '–';
    const offset = this.#offset(item, (other) => this.#recorded(other));
    cells.offset.textContent = offset ? `${formatSigned(offset.x, unit)}, ${formatSigned(offset.y, unit)}` : '–';
    cells.height.textContent = item.surface ? 'surface' : offset ? formatSigned(offset.height, unit) : '–';
    cells.size.textContent = recorded.width ? `${formatLength(recorded.width, unit)} × ${formatLength(recorded.height, unit)}` : '–';
    cells.range.textContent = item.shape.width
      ? `${formatDepth(recorded.low, item.metric, unit)} – ${formatDepth(recorded.high, item.metric, unit)}` : '–';
  }

  /** needsBoth is whether the distance and the width are both wanted, to work out the focal length. */
  #openCalibration(item, needsBoth = false) {
    this.calibrating = item;
    this.needsBoth = needsBoth;
    $('calibrate-both').hidden = !item.shape.width;
    const recorded = this.#recorded(item);
    const unit = this.getUnit();
    $('calibrate-name').textContent = `${item.name} (${item.source})`;
    $('calibrate-distance').value = '';
    $('calibrate-distance').placeholder = formatLength(recorded.depth, unit);
    $('calibrate-width').value = '';
    $('calibrate-width').placeholder = recorded.width ? formatLength(recorded.width, unit) : '';
    $('calibrate-width-row').hidden = !recorded.width;
    const offset = this.#offset(item, (other) => this.#recorded(other));
    $('calibrate-height').value = '';
    $('calibrate-height').placeholder = offset ? formatLength(Math.abs(offset.height), unit) : '';
    $('calibrate-height-row').hidden = !offset;
    $('calibrate-error').textContent = '';
    $('calibrate').showModal();
  }

  #saveCalibration() {
    const item = this.calibrating;
    const lengths = ['distance', 'width', 'height']
      .map((name) => ($(`calibrate-${name}-row`).hidden ? '' : $(`calibrate-${name}`).value))
      .map((text) => (text.trim() ? parseLength(text, this.getUnit()) : 0));
    if (lengths.includes(null) || !lengths.some(Boolean)) {
      $('calibrate-error').textContent = 'Enter a length, such as 11.5 in or 292 mm.';
      return;
    }
    const [distance, width, height] = lengths;
    if (this.needsBoth && !(distance && width)) {
      $('calibrate-error').textContent = `Enter the ${distance ? 'width' : 'distance'} too. A small object nearby looks the same as a large one far away.`;
      return;
    }
    const current = this.getCalibration(item.source);
    const result = { ...current, ...calibrate(item.reading, item.shape, current, { distance, width }) };
    if (result.focal < FOCAL_RANGE[0] || result.focal > FOCAL_RANGE[1]) {
      $('calibrate-error').textContent = 'That width does not fit that distance. Check both numbers and their units.';
      return;
    }
    // A width alone relies on the model's distance, so it only measures the focal length together with a real one.
    if (width) result.focalKnown = Boolean(distance);
    if (height) {
      const recorded = (other) => resolve(other.reading, other.shape, other.metric, result);
      result.lift = height / Math.abs(this.#offset(item, recorded, { ...result, lift: 1 }).height);
      if (!(result.lift > 0.05 && result.lift < 20)) {
        $('calibrate-error').textContent = 'That height does not fit this reading. Use an object that clearly stands out from the surface.';
        return;
      }
    }
    this.setCalibration(item.source, result);
    $('calibrate').close();
    if (result.focalKnown && width) this.showStatus(`Calibrated ${item.source}. It can be used for Two pictures too.`);
  }

  #download() {
    const unit = this.getUnit();
    const csv = toCsv(this.items.map((item) => {
      const round = (value) => (value === undefined ? undefined
        : Number((item.metric ? toUnit(value, unit) : value).toFixed(3)));
      const value = this.#recorded(item);
      const { shape } = item;
      const offset = item.surface ? { x: 0, y: 0, height: 0 } : this.#offset(item, (other) => this.#recorded(other));
      return [
        item.name, shape.width ? 'box' : 'point', item.source, item.time, item.metric ? unit : 'relative',
        round(value.depth), round(value.width), round(value.height), round(value.low), round(value.high),
        round(offset?.x), round(offset?.y), round(offset?.height),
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
