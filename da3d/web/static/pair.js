// Measure heights above a grid from two pictures, without using the depth model.
import { readExample, writeExample } from './example.js';
import { toCsv } from './measure.js';
import { base64, exportScan, heightHue, paintScan, readScan, scanObject } from './scan.js';
import { listSessions, readSession, removeSession, writeSession } from './sessions.js';
import { distanceBetween, guideLine, measureLine, pointAtHeight, project, triangulate } from './triangulate.js';
import { formatLength, formatSigned, parseLength, toUnit } from './units.js';

const SVG = 'http://www.w3.org/2000/svg';
const ZOOM = 5;
const MAX_MISMATCH = 4; // Pixels; clicks that disagree by more are probably different points.
const MIN_KNOWN_HEIGHT = 0.02; // Metres; a click error on anything lower would spoil the focal length.
const MAX_FOCAL_CHANGE = 1.25;
const SPOT_REACH = 6; // Pixels from a click to a coloured point.
const CLOSE_REACH = 8; // Pixels from the first traced point that finish the outline.
const SAVE_DELAY = 300; // Milliseconds, so that typing does not save every letter.
const MAX_TRACKED = 40; // The server follows no more points than this.
const STEADY = 0.005; // Metres between live pictures; a faster camera blurs and bends them.
const GOOD_MOVE = 1 / 3; // Of the camera's height: enough for good heights, and the grid stays in view.
const $ = (id) => document.getElementById(id);

function shape(tag, attributes, text = '') {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.textContent = text;
  return node;
}

/** Move rough corners to the exact grid crossings, so that errors do not build up when they are reused. seenBy is the view to find them in. */
const onGrid = (corners, camera, square, seenBy = camera) => corners.map((corner) => {
  const [x, y] = pointAtHeight(camera, corner, 0);
  return project(seenBy, [Math.round(x / square) * square, Math.round(y / square) * square, 0]);
});

/** The last grid that was matched: { picture, corners, columns, rows, square }. */
function rememberedGrid() {
  try {
    return JSON.parse(localStorage.getItem('knownGrid'));
  } catch {
    return null;
  }
}

const shortTime = (time) => new Date(time).toLocaleString(undefined, {
  day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit',
});

const newSession = (name = `Session ${shortTime(Date.now())}`) => ({ id: crypto.randomUUID(), name, stored: false });

const wait = (milliseconds) => new Promise((resolve) => { setTimeout(resolve, milliseconds); });

const apart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

/** The item seen closest to a pixel of the first picture, within reach of a click. */
const closest = (items, at) => items.filter(({ pixels }) => apart(pixels[0], at) <= SPOT_REACH)
  .sort((a, b) => apart(a.pixels[0], at) - apart(b.pixels[0], at))[0];

/** Put corners in order around their block, clockwise from the first one clicked. */
function aroundBlock(clicks) {
  const middle = [0, 1].map((axis) => clicks.reduce((sum, at) => sum + at[axis], 0) / clicks.length);
  const angle = ([x, y]) => Math.atan2(y - middle[1], x - middle[0]);
  const sorted = [...clicks].sort((a, b) => angle(a) - angle(b));
  const start = sorted.indexOf(clicks[0]);
  return [...sorted.slice(start), ...sorted.slice(0, start)];
}

function download(content, type, name) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(content instanceof Blob ? content : new Blob([content], { type }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

export class PairHeights {
  /**
   * takePicture() returns { canvas, source, focal }, or throws an Error that says why not;
   * its starting property is true if that will change by itself.
   * saveFocal(source, focal, canvas) updates that camera's calibration, and returns whether it had one.
   */
  constructor({ takePicture, saveFocal, getUnit, onToggle }) {
    Object.assign(this, { takePicture, saveFocal, getUnit, onToggle });
    this.views = [null, null];
    this.points = [];
    this.pending = null; // A point clicked in the first picture only.
    this.plain = null; // The pending point, if the server found nothing to match there.
    this.spots = []; // Places the server could match in both pictures.
    this.finding = false;
    this.byHand = false; // The user is clicking corners, so do not fill them in.
    this.locating = 0;
    this.notice = ''; // The result of calibrating, until the next point.
    this.nextId = 1;
    this.mode = ''; // 'pick' or 'trace' while choosing an object to scan, 'distance' while choosing two points.
    this.distances = []; // { name, ends: two points, actual }.
    this.ends = []; // Points chosen so far for the next distance.
    this.setupOpen = false; // Whether to show the grid settings after matching.
    this.trace = [];
    this.outline = null; // Of the scanned object. Saved, so that it can be scanned again.
    this.scan = null; // Its heights.
    this.scanRun = null; // Set while scanning.
    this.session = newSession();
    this.savedText = ''; // What was last saved, to notice changes.
    this.restoring = null; // Set while a session is opening: a half-opened one must not be saved.
    this.live = null; // While the live camera is picture 2: { good, moved, hint }. good means it shows the second view.
    this.kept = ''; // The session that was left as it was when new work started.
    this.sides = [0, 1].map((index) => {
      const root = document.querySelectorAll('.pair-view')[index];
      const side = {
        canvas: root.querySelector('canvas'), overlay: root.querySelector('svg'), take: root.querySelector('button'),
      };
      side.overlay.addEventListener('pointerdown', (event) => { if (event.button === 0) this.#click(index, event); });
      side.overlay.addEventListener('pointermove', (event) => this.#magnify(index, event));
      side.overlay.addEventListener('pointerleave', () => { $('loupe').hidden = true; });
      return side;
    });
    $('pair-form').addEventListener('submit', (event) => { event.preventDefault(); this.#match(); });
    $('pair-form').addEventListener('input', () => { this.#branch(); this.#unmatch(); });
    $('pair-restart').onclick = () => {
      this.#branch();
      for (const view of this.views) if (view) view.clicks = [];
      this.byHand = true;
      this.#unmatch();
    };
    $('pair-close').onclick = () => this.close();
    $('pair-live').onclick = () => this.#goLive();
    $('pair-download').onclick = () => this.#download();
    for (const mode of ['pick', 'trace']) $(`scan-${mode}`).onclick = () => this.#setMode(this.mode === mode ? '' : mode);
    $('distance-open').onclick = () => this.#setMode(this.mode === 'distance' ? '' : 'distance');
    $('height-open').onclick = () => this.#setMode('');
    $('scan-all').onclick = () => {
      this.#hold();
      const { width, height } = this.sides[0].canvas;
      this.#scan({ outline: [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]] });
    };
    $('setup-open').onclick = () => { this.setupOpen = true; this.refresh(); };
    $('export-open').onclick = () => this.#openExport();
    $('export-cancel').onclick = () => $('export').close();
    $('export-form').onsubmit = (event) => { event.preventDefault(); this.#export(); };
    $('pair-save').onclick = () => this.#saveFile();
    $('session-new').onclick = () => { this.#hold(); this.#flush(); this.#startNew(); };
    $('session-delete').onclick = () => this.#deleteSession();
    $('session-list').onchange = () => this.#openSession($('session-list').value);
    $('session-name').oninput = () => { this.session.name = $('session-name').value; this.#keep(); };
    addEventListener('visibilitychange', () => { if (document.hidden) this.#flush(); });
    addEventListener('pagehide', () => this.#flush());
    $('pair-load').onclick = () => $('pair-file').click();
    $('pair-file').onchange = () => {
      const [file] = $('pair-file').files;
      $('pair-file').value = ''; // Let the same file be opened again.
      if (file) this.#openFile(file);
    };
    addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && (this.pending || this.mode)) {
        this.pending = null;
        this.#setMode('');
      }
      if (event.key === 'Backspace' && this.trace.length && event.target.tagName !== 'INPUT') {
        this.trace.pop();
        this.refresh();
      }
    });
    this.#showTools();
  }

  get active() {
    return !$('pair').hidden;
  }

  open() {
    $('pair').hidden = false;
    if (!$('pair-square').value) $('pair-square').value = this.getUnit() === 'in' ? '1 in' : '25.4 mm';
    this.onToggle();
    this.refresh();
    this.#listSessions();
  }

  close() {
    this.#hold();
    this.#flush();
    $('pair').hidden = true;
    $('loupe').hidden = true;
    this.#showTools();
    this.onToggle();
  }

  refresh() {
    if (!this.active) return;
    this.#message((this.kept ? `Your earlier heights are saved as “${this.kept}”. ` : '') + this.#instruction());
    this.#draw();
    this.#buildRows();
    this.#keep();
  }

  get #ready() {
    return this.views.every((view) => view?.camera);
  }

  /** Whether nothing is left to do about the grid. The live camera finds it by itself. */
  get #gridDone() {
    return this.live ? Boolean(this.views[0]?.camera) : this.#ready;
  }

  /** Whether the corners of every picture that needs them are marked. */
  get #cornersDone() {
    return (this.live ? this.views.slice(0, 1) : this.views).every((view) => view?.clicks.length === 4);
  }

  #message(text, isError = false) {
    $('pair-message').textContent = text;
    $('pair-message').classList.toggle('error', isError);
  }

  #instruction() {
    const [first, second] = this.views;
    if (!first) return 'Put the objects on the grid, then take picture 1. Or open a saved session.';
    if (this.locating) return 'Looking for the grid…';
    if (!second && !this.live) return 'Without touching the objects, move the camera about 100 mm sideways and take picture 2. Or press Use live camera and watch the heights while you slide it.';
    for (const [index, view] of this.views.entries()) {
      if (view && view.clicks.length < 4) {
        const left = 4 - view.clicks.length;
        return `Picture ${index + 1}: click the 4 outside corners of a block of squares, all on bare grid, not on an object. `
          + (index ? 'Use the same block, and click the same corner first. ' : 'Remember which corner you click first. ')
          + `${left} to go.`;
      }
    }
    if (!this.#gridDone) return 'Count the squares inside your 4 clicks, enter them, then press Match grids.';
    if (!this.#ready) return 'Without touching the objects, slide the camera sideways, then hold it still.';
    if (this.pending && this.pending === this.plain) {
      return `This area is plain. In picture 1, click ${this.live ? 'a corner or mark' : 'a coloured point'} on the same flat, level surface to use its height here. `
        + 'Or, if you clicked an edge, click where the dashed line crosses it in picture 2. Esc cancels.';
    }
    if (this.pending) return 'Now click the same point in picture 2. It lies on the dashed line. Esc cancels.';
    if (this.scanRun) return 'Scanning the object. This takes a few seconds…';
    if (this.mode === 'distance') {
      return this.ends.length ? `From point ${this.ends[0].id}. Now click the other end in picture 1. Esc cancels.`
        : 'In picture 1, click one end of the distance: a point you measured, or any corner or mark. Esc cancels.';
    }
    if (this.mode === 'pick') return 'In picture 1, click the middle of the object. If it touches something else, use Trace object. Esc cancels.';
    if (this.mode === 'trace') {
      return this.trace.length < 3 ? 'In picture 1, click around the edge of the object. Esc cancels.'
        : 'Keep going around the edge. Click the first point, or double-click, to finish. Backspace removes the last point.';
    }
    if (this.notice) return this.notice;
    if (this.scan) return 'Scanned. Point at it in picture 1 to read its height, or click a mark to measure it exactly. Export saves maps, an outline and a 3D model.';
    if (this.live) {
      return 'In picture 1, click any corner or mark to measure its height. Heights update each time you hold the camera still. '
        + 'Press Keep this picture to save them, or to scan an object.';
    }
    if (this.finding) return 'Grids matched. Looking for points to measure…';
    return 'If the dashed block is not the same one in both pictures, press Change. The grid is 0 mm. In picture 1, click a coloured point, or any corner or mark, to measure its height.';
  }

  #unmatch() {
    this.run = null;
    this.restoring = null;
    this.pending = null;
    this.points = [];
    this.distances = [];
    this.spots = [];
    this.finding = false;
    this.notice = '';
    this.#dropScan();
    for (const view of this.views) if (view) view.camera = null;
    if (this.live) Object.assign(this, { views: [this.views[0], null], live: { good: false, moved: 0, hint: '' } });
    this.refresh();
  }

  #take(index) {
    let picture;
    try {
      picture = this.takePicture();
    } catch (error) {
      return this.#message(error.message, true);
    }
    if (index === 1) this.live = null;
    // With heights already measured, a new picture 1 begins a new pair.
    if (this.#branch(newSession()) && index === 0) this.#clear(1);
    this.#show(index, { ...picture, clicks: [], camera: null });
    this.byHand = false;
    this.#unmatch();
    this.#locate();
  }

  /** Fill in corners by recognising the grid, then match. Leaves them to the user if it cannot. */
  async #locate() {
    let filled = false;
    for (const [index, view] of this.views.entries()) {
      const other = this.views[1 - index];
      if (!view || view.clicks.length || this.byHand) continue;
      const known = [];
      // The other picture shows the same objects, so it is the easier one to recognise.
      if (other?.clicks.length === 4) {
        known.push({ picture: base64(other.canvas, 0.9), corners: other.clicks, columns: 1, rows: 1, ...this.#counts() });
      }
      const remembered = rememberedGrid();
      // Only if it is the same block as in the other picture.
      if (remembered && (!other?.clicks.length || other.remembered)) known.push(remembered);
      for (const grid of known) {
        this.locating += 1;
        this.refresh();
        let corners = null;
        try {
          const response = await fetch('/api/locate', {
            method: 'POST',
            body: JSON.stringify({
              pictures: [grid.picture, base64(view.canvas, 0.9)], corners: grid.corners, columns: grid.columns, rows: grid.rows,
            }),
          });
          if (response.ok) ({ corners } = await response.json());
        } catch { /* The user can still click the corners. */ }
        this.locating -= 1;
        // The user may have retaken the picture or started clicking meanwhile.
        if (this.views[index] !== view || view.clicks.length || this.byHand) {
          // Do not wipe an error about what they did instead.
          if (!$('pair-message').classList.contains('error')) this.refresh();
          return;
        }
        if (!corners) continue;
        view.clicks = corners;
        view.remembered = grid === remembered;
        filled = true;
        if (grid.square) {
          $('pair-columns').value = grid.columns;
          $('pair-rows').value = grid.rows;
          $('pair-square').value = this.#squareText(grid.square);
        }
        break;
      }
    }
    this.refresh();
    const { columns, rows } = this.#counts();
    if (filled && columns && rows && !this.#gridDone && this.#cornersDone) await this.#match();
  }

  #counts() {
    const counts = {};
    for (const name of ['columns', 'rows']) if ($(`pair-${name}`).validity.valid) counts[name] = Number($(`pair-${name}`).value);
    return counts;
  }

  #squareText(square) {
    const unit = this.getUnit();
    return `${Number(toUnit(square, unit).toFixed(4))} ${unit}`;
  }

  #remember(square) {
    const [{ canvas, clicks }] = this.views;
    const grid = { picture: base64(canvas, 0.9), corners: clicks, ...this.#counts(), square };
    try {
      localStorage.setItem('knownGrid', JSON.stringify(grid));
    } catch { /* No room: the corners will have to be clicked next time. */ }
  }

  #show(index, view) {
    this.views[index] = view;
    this.#paint(index, view.canvas);
  }

  #paint(index, picture) {
    const { canvas, overlay } = this.sides[index];
    canvas.width = picture.width;
    canvas.height = picture.height;
    canvas.getContext('2d').drawImage(picture, 0, 0);
    overlay.setAttribute('viewBox', `0 0 ${canvas.width} ${canvas.height}`);
  }

  #clear(index) {
    this.views[index] = null;
    const { canvas } = this.sides[index];
    canvas.width = canvas.width; // Setting the size wipes the picture.
  }

  // --- The live camera as picture 2. Its last steady picture is the second view. ---

  #goLive() {
    try {
      this.takePicture();
    } catch (error) {
      return this.#message(error.message, true);
    }
    // Carrying on from a picture kept earlier changes the same session; anything else stays as it was.
    if (this.outline || !this.session.live) this.#branch();
    this.session.live = true;
    const { points, distances, views: [first, second] } = this;
    const live = { good: false, moved: 0, hint: '' };
    const cameras = this.#ready ? [first.camera, second.camera] : null;
    this.live = live;
    this.#unmatch();
    // Points keep their places until the live camera sees them.
    if (cameras) {
      [first.camera, second.camera] = cameras;
      Object.assign(this, { points, distances, views: [first, second] });
    }
    this.refresh();
    const { columns, rows } = this.#counts();
    if (!first.camera && columns && rows) this.#match();
    this.#follow();
  }

  /** Stop following, and keep the last steady picture as picture 2. */
  #hold() {
    if (!this.live) return;
    this.live = null;
    this.pending = null;
    const [, second] = this.views;
    if (!second) this.#clear(1);
    else {
      this.#paint(1, second.canvas);
      this.#showSpots();
    }
    this.refresh();
  }

  async #follow() {
    const run = {};
    this.following = run;
    while (this.live && this.following === run) {
      let picture;
      try {
        picture = this.takePicture();
      } catch (error) {
        if (error.starting) { // It was restarted, or another camera was chosen.
          await wait(60);
          continue;
        }
        this.#hold();
        return this.#message(error.message, true);
      }
      const { live, views: [first] } = this;
      if (!first.camera || document.hidden) {
        this.#paint(1, picture.canvas);
        await wait(60);
        continue;
      }
      const { camera } = first;
      const points = this.points.filter(({ from, byHand }) => !from && !byHand).slice(-MAX_TRACKED);
      let reply = null;
      try {
        first.encoded ??= base64(first.canvas, 0.95);
        const response = await fetch('/api/live', {
          method: 'POST',
          body: JSON.stringify({
            pictures: [first.encoded, base64(picture.canvas, 0.95)], corners: first.clicks, ...this.matched,
            focal: picture.focal, camera, points: points.map(({ pixels }) => pixels[0]),
          }),
        });
        if (response.ok) reply = await response.json();
      } catch { /* Reported below. */ }
      // The user may have done something else meanwhile.
      if (this.live !== live || this.following !== run || this.views[0] !== first || first.camera !== camera) continue;
      this.#paint(1, picture.canvas);
      this.#showLive(picture, reply, points);
      await wait(reply ? 20 : 1000);
    }
  }

  #showLive(picture, reply, points) {
    const { live, views: [first] } = this;
    const { grid, spots } = reply ?? {};
    const was = live.position;
    live.position = grid?.camera.position;
    live.good = false;
    if (!reply) {
      live.hint = 'Not following the camera.';
      this.#message('Could not follow the camera. Check that “da3d ui” is running; restart it if it was updated.', true);
    }
    else if (!grid) live.hint = 'Cannot see the grid. Hold still.';
    else {
      live.moved = distanceBetween(first.camera, grid.camera) / (first.camera.position[2] * GOOD_MOVE);
      const far = formatLength(distanceBetween(first.camera, grid.camera), this.getUnit());
      const aim = formatLength(first.camera.position[2] * GOOD_MOVE, this.getUnit());
      const steady = was && Math.hypot(...was.map((value, axis) => value - live.position[axis])) < STEADY;
      live.good = Boolean(steady && spots);
      live.hint = `${far} of ${aim}. ${!spots ? 'Slide further.' : steady ? 'Measuring.' : 'Hold still.'}`;
    }
    if (!live.good) return this.#draw();

    const began = !this.#ready;
    const second = {
      ...picture, camera: grid.camera, found: grid.corners, clicks: onGrid(first.clicks, first.camera, this.matched.square, grid.camera),
    };
    this.views[1] = second;
    points.forEach((item, index) => {
      const pixels = spots[index]?.pixels;
      const result = pixels && triangulate(first.camera, pixels[0], second.camera, pixels[1]);
      if (result) Object.assign(item, { pixels }, result);
    });
    for (const item of this.points) {
      if (item.from) Object.assign(item, this.#level(item.pixels[0], item.from));
      else this.#settle(item);
    }
    if (began) return this.refresh();
    this.#draw();
    this.#updateRows();
  }

  /** Put a point where the second view sees it, so that the two agree if that picture is kept. */
  #settle(item) {
    item.pixels = [item.pixels[0], project(this.views[1].camera, item.point)];
  }

  // --- Sessions: the pictures and measurements save themselves in this browser. ---

  #text(saved) {
    // Matched counts, because the boxes may already hold the next ones.
    const grid = this.#ready ? this.matched : {
      columns: null, rows: null, ...this.#counts(), square: parseLength($('pair-square').value, this.getUnit()),
    };
    return writeExample({ name: this.session.name, saved, views: this.views, points: this.points, distances: this.distances, outline: this.outline, ...grid });
  }

  #keep() {
    clearTimeout(this.saveTimer);
    if (this.live) return this.#showSaved('Saved when you keep the picture'); // It changes all the time.
    this.saveTimer = setTimeout(() => this.#flush(), SAVE_DELAY);
  }

  /** Save now, if anything changed. */
  async #flush() {
    clearTimeout(this.saveTimer);
    if (this.restoring || !this.views.every(Boolean)) return;
    const text = this.#text('');
    if (text === this.savedText) return;
    this.savedText = text;
    const { session } = this;
    const changed = Date.now();
    try {
      await writeSession(
        { id: session.id, name: session.name, changed, heights: this.points.length, scanned: Boolean(this.outline) }, this.#text(new Date(changed).toISOString()),
      );
      session.stored = true;
      navigator.storage?.persist?.(); // Ask the browser not to clear this when the disk fills up.
      if (this.session === session) this.#showSaved(`Saved in this browser, ${shortTime(changed)}`);
    } catch {
      if (this.session === session) {
        this.savedText = '';
        this.#showSaved('Not saved: this browser would not store it. Use Save to file.', true);
      }
    }
    await this.#listSessions();
  }

  #showSaved(text, isError = false) {
    $('session-saved').textContent = text;
    $('session-saved').classList.toggle('error', isError);
  }

  async #listSessions() {
    let sessions = [];
    try {
      sessions = await listSessions();
    } catch { /* Nothing can be stored here; saving says so. */ }
    const options = sessions.map(({ id, name, changed, heights, scanned }) => (
      new Option(`${name || 'No name'} (${shortTime(changed)}, ${heights} ${heights === 1 ? 'height' : 'heights'}${scanned ? ', scan' : ''})`, id)));
    $('session-list').replaceChildren(new Option(sessions.length ? 'Choose…' : 'None yet', ''), ...options);
    this.#showSession();
  }

  #showSession() {
    const { id, name, stored } = this.session;
    if ($('session-name').value !== name) $('session-name').value = name;
    $('session-list').value = stored ? id : '';
    $('session-delete').disabled = !stored;
  }

  #useSession(session) {
    this.session = session;
    this.savedText = '';
    this.kept = '';
    this.#showSaved('');
    this.#showSession();
  }

  /** Before measured heights are cleared, leave them in their own session and carry on in another. */
  #branch(next = newSession(`${this.session.name} (2)`)) {
    if (!this.points.length && !this.outline) return false;
    this.#flush();
    const { name } = this.session;
    this.#useSession(next);
    this.kept = name;
    return true;
  }

  #startNew() {
    this.#useSession(newSession());
    this.#clear(0);
    this.#clear(1);
    this.byHand = false;
    this.#unmatch();
  }

  async #deleteSession() {
    const { id, name } = this.session;
    if (!confirm(`Delete “${name}”, with its pictures and heights?`)) return;
    this.#hold();
    clearTimeout(this.saveTimer);
    try {
      await removeSession(id);
    } catch {
      return this.#message('The session could not be deleted.', true);
    }
    if (this.session.id === id) this.#startNew();
    await this.#listSessions();
  }

  #saveFile() {
    const time = new Date().toISOString();
    download(this.#text(time), 'application/json', `da3d-heights-${time.slice(0, 19).replaceAll(':', '')}.json`);
  }

  /** Add a saved file to the sessions, then open it from there. */
  async #openFile(file) {
    const session = { ...newSession(file.name.replace(/\.json$/i, '')), stored: true };
    let text;
    let example;
    try {
      text = await file.text();
      example = await readExample(text);
    } catch {
      return this.#message(`${file.name} is not a saved measurement session.`, true);
    }
    this.#hold();
    // The page's own file names are only a time.
    session.name = example.name || (file.name.startsWith('da3d-heights-') ? `Session ${shortTime(example.saved)}` : session.name);
    try {
      await writeSession({ id: session.id, name: session.name, changed: example.saved, heights: example.points.length, scanned: Boolean(example.outline) }, text);
    } catch {
      session.stored = false; // It can still be opened.
    }
    await this.#restore(example, session);
    await this.#listSessions();
  }

  async #openSession(id) {
    if (!id) return this.#showSession();
    this.#hold();
    await this.#flush();
    const name = (await listSessions()).find((session) => session.id === id)?.name ?? '';
    let example;
    try {
      example = await readExample(await readSession(id));
    } catch {
      this.#showSession();
      return this.#message('That session could not be opened.', true);
    }
    await this.#restore(example, { id, name, stored: true });
  }

  /** Show a saved session, and work its heights out again from the pictures. */
  async #restore({ views, points, distances, outline, columns, rows, square }, session) {
    this.#flush();
    // Anything that goes wrong or interrupts this carries on in a copy, so the saved session stays whole.
    this.#useSession(newSession(`${session.name} (copy)`));
    $('pair-columns').value = columns ?? '';
    $('pair-rows').value = rows ?? '';
    $('pair-square').value = square ? this.#squareText(square) : '';
    views.forEach((view, index) => this.#show(index, view));
    this.byHand = false;
    this.#unmatch();
    const run = {};
    this.restoring = run;
    const lost = columns && rows && square && views.every((view) => view.clicks.length === 4)
      ? await this.#restorePoints(views, points, distances) : points.map(({ name }) => name);
    if (this.restoring !== run) return; // The user did something else meanwhile.
    if (outline && !this.#ready) lost.push('the scanned object');
    if (!lost.length) {
      this.#useSession(session);
      this.outline = outline;
    }
    this.savedText = this.#text(''); // Opening it changed nothing.
    this.restoring = null;
    if (lost.length) {
      this.#message(`These could not be worked out again: ${lost.join(', ')}. `
        + `“${session.name}” is unchanged; open it again to retry.${$('pair-message').classList.contains('error') ? ` ${$('pair-message').textContent}` : ''}`, true);
    } else if (this.#ready) {
      this.refresh();
      if (outline) this.#scan({ outline });
    }
  }

  /** Returns the names of points that could not be restored. */
  async #restorePoints(views, points, distances) {
    await this.#match();
    if (!this.#ready || this.views.some((view, index) => view !== views[index])) return points.map(({ name }) => name);
    const items = points.map(({ pixels, from = null }) => {
      const result = from === null && triangulate(views[0].camera, pixels[0], views[1].camera, pixels[1]);
      return result && result.mismatch <= MAX_MISMATCH ? { pixels, ...result } : null;
    });
    points.forEach(({ pixels, from = null }, index) => {
      if (from !== null && items[from]) items[index] = this.#level(pixels[0], items[from]);
    });
    points.forEach(({ name, actual, scanned }, index) => {
      if (items[index]) this.points.push(Object.assign(items[index], { id: this.nextId++, name, actual, scanned }));
    });
    for (const { name, ends, actual } of distances) {
      if (ends.every((end) => items[end])) this.distances.push({ name, actual, ends: ends.map((end) => items[end]) });
    }
    return points.filter((_, index) => !items[index]).map(({ name }) => name);
  }

  #position(index, event) {
    const { overlay, canvas } = this.sides[index];
    if (!this.views[index]) return null;
    const { x, y } = new DOMPoint(event.clientX, event.clientY).matrixTransform(overlay.getScreenCTM().inverse());
    // Pixel centres are whole numbers, so the picture starts at -0.5.
    return x >= 0 && y >= 0 && x < canvas.width && y < canvas.height ? [x - 0.5, y - 0.5] : null;
  }

  #click(index, event) {
    const at = this.#position(index, event);
    if (!at) return;
    const view = this.views[index];
    if (!this.#ready) {
      if (view.camera) return this.#message('Slide the camera sideways first, then hold it still.', true);
      if (view.clicks.length < 4) view.clicks.push(at);
      if (view.clicks.length === 4) view.clicks = aroundBlock(view.clicks);
      this.refresh();
      if (view.clicks.length === 4) this.#locate();
      return;
    }
    if (this.mode === 'distance' && index === 0 && !this.pending && !event.shiftKey) {
      const point = closest(this.points, at);
      if (point) return this.#end(point);
    } else if (this.mode && this.mode !== 'distance') return index ? this.#message('Choose the object in picture 1.', true) : this.#choose(at);
    if (index === 0) return event.shiftKey ? this.#matchByHand(at) : this.#measure(at);
    if (!this.pending) return this.#message('Click the point in picture 1 first.', true);
    if (this.live && !this.live.good) return this.#message('Hold the camera still, then click.', true);
    const result = triangulate(this.views[0].camera, this.pending, view.camera, at);
    if (!result || result.mismatch > MAX_MISMATCH) {
      return this.#message('That does not match the point in picture 1. Click the same point, on the dashed line.', true);
    }
    this.#end(this.#add([this.pending, at], { ...result, byHand: true }));
  }

  #add(pixels, result) {
    this.pending = null;
    this.notice = '';
    this.kept = '';
    let item = this.points.find((point) => apart(point.pixels[0], pixels[0]) < 0.5);
    if (!item) {
      const id = this.nextId++;
      item = { id, name: `Height ${id}`, pixels, ...result };
      this.points.push(item);
    }
    if (this.live) this.#settle(item); // The second view may be a newer one.
    this.refresh();
    return item;
  }

  /** Where a plain spot is, if it is level with a measured point. */
  #level(at, from) {
    const point = pointAtHeight(this.views[0].camera, at, from.point[2]);
    return { pixels: [at, project(this.views[1].camera, point)], point, error: from.error, from };
  }

  // --- Scanning: a height for every pixel of one object. ---

  #setMode(mode) {
    if (mode === 'pick' || mode === 'trace') this.#hold();
    this.mode = mode;
    this.trace = [];
    this.ends = [];
    this.pending = null;
    this.notice = '';
    this.refresh();
  }

  #dropScan() {
    Object.assign(this, { mode: '', trace: [], ends: [], outline: null, scan: null, scanRun: null });
  }

  #choose(at) {
    if (this.mode === 'pick') return this.#scan({ near: at });
    const { trace } = this;
    const last = trace.at(-1);
    const done = trace.length >= 3 && (apart(at, trace[0]) <= CLOSE_REACH || apart(at, last) < 2);
    if (done) return this.#scan({ outline: trace });
    if (!last || apart(at, last) >= 2) trace.push(at);
    this.refresh();
  }

  /** Returns whether it worked. The earlier scan stays if it did not. */
  async #scan(where) {
    const run = {};
    this.scanRun = run;
    $('loupe').hidden = true;
    this.mode = '';
    this.trace = [];
    this.notice = '';
    this.kept = '';
    this.refresh();
    let scan;
    let problem = '';
    try {
      scan = await scanObject(this.views, where);
    } catch (error) {
      problem = error.message;
    }
    if (this.scanRun !== run) return false;
    this.scanRun = null;
    if (scan) {
      this.scan = { ...scan, picture: paintScan(scan) };
      this.outline = where.outline ?? scan.outline;
    }
    this.notice = problem; // Stays until the next action.
    this.refresh();
    if (problem) this.#message(problem, true);
    return !problem;
  }

  /** Enable the tools that work now, and say why the others do not. */
  #showTools() {
    const [first, second] = this.views;
    const reason = !this.active ? 'Only with two pictures.' : !this.#ready ? (this.live ? 'Slide the camera sideways first.' : 'Take two pictures and match the grid first.')
      : this.scanRun ? 'Wait for the scan to finish.' : '';
    const tools = { 'height-open': '', 'distance-open': 'distance', 'scan-pick': 'pick', 'scan-trace': 'trace', 'scan-all': null };
    for (const [id, mode] of Object.entries(tools)) {
      $(id).disabled = Boolean(reason);
      $(id).title = reason;
      $(id).ariaPressed = String(!reason && this.mode === mode);
    }
    $('export-open').disabled = Boolean(reason) || !this.scan;
    $('export-open').title = reason || (this.scan ? '' : 'Scan an object first.');

    const folded = this.#gridDone && !this.setupOpen;
    $('pair-setup').hidden = folded;
    $('pair-ready').hidden = !folded;
    if (!folded) return;
    const unit = this.getUnit();
    const { columns, rows, square } = this.matched;
    $('pair-ready').firstElementChild.textContent = `Grid matched: ${columns} × ${rows} squares of ${this.#squareText(square)}. `
      + (this.live ? '' : `The camera moved ${formatLength(distanceBetween(first.camera, second.camera), unit)}.`);
  }

  #openExport() {
    const { pixel } = this.scan;
    const rough = pixel > 0.003;
    $('export-smoothing').value = rough ? 'strong' : 'light';
    $('export-note').textContent = rough
      ? 'The camera moved little between these pictures, so small bumps in the scan are mostly noise. Strong smoothing hides them. '
        + 'For finer detail, move the camera about a third of its distance to the grid.' : '';
    $('export-error').textContent = '';
    $('export').showModal();
  }

  async #export() {
    const parts = [...$('export-form').querySelectorAll('input:checked')].map(({ name }) => name);
    if (!parts.length) {
      $('export-error').textContent = 'Choose at least one.';
      return;
    }
    $('export-error').textContent = '';
    $('export-save').disabled = true;
    $('export-save').textContent = 'Working…';
    try {
      const bundle = await exportScan(this.views[0], this.scan, {
        parts, smoothing: $('export-smoothing').value, measurements: this.#csv(),
      });
      const name = this.session.name.replace(/[^\p{L}\p{N} _-]+/gu, '-').trim() || 'scan';
      download(bundle, 'application/zip', `${name}.zip`);
      $('export').close();
    } catch {
      $('export-error').textContent = 'The export failed. Check that “da3d ui” is running; restart it if it was updated.';
    }
    $('export-save').disabled = false;
    $('export-save').textContent = 'Download';
  }

  #downloadScan() {
    const { corner, width, heights, measured } = this.scan;
    const unit = this.getUnit();
    const round = (value) => toUnit(value, unit).toFixed(3);
    const lines = [`x_${unit},y_${unit},height_${unit},measured`];
    heights.forEach((height, index) => {
      if (Number.isNaN(height)) return;
      const pixel = [corner[0] + (index % width), corner[1] + Math.floor(index / width)];
      const [x, y] = pointAtHeight(this.views[0].camera, pixel, height);
      lines.push(`${round(x)},${round(y)},${round(height)},${measured[index]}`);
    });
    download(`${lines.join('\n')}\n`, 'text/csv', 'da3d-height-map.csv');
  }

  #matchByHand(at) {
    this.pending = at;
    this.refresh();
  }

  /** Spots the server can see in both pictures: all of them, or the one at a click. */
  async #findSpots(near = null, views = this.views) {
    const pictures = views.map(({ canvas }) => base64(canvas, 0.95));
    const response = await fetch('/api/match', {
      method: 'POST', body: JSON.stringify({ pictures, cameras: views.map(({ camera }) => camera), near }),
    });
    if (!response.ok) throw new Error();
    return (await response.json()).spots;
  }

  async #measure(at) {
    const run = {};
    this.run = run;
    this.notice = '';
    const plain = this.pending === this.plain ? this.pending : null;
    this.pending = null;
    const measured = this.points.filter(({ from }) => !from);
    let spot = closest([...this.spots, ...measured], at);
    const views = [...this.views]; // The live one may change during the search.
    try {
      spot ??= (await this.#findSpots(at, views))[0];
    } catch {
      if (this.run === run) this.#message('Could not search the pictures. Restart “da3d ui” if it was updated.', true);
      return;
    }
    if (this.run !== run) return;
    const result = spot && triangulate(views[0].camera, spot.pixels[0], views[1].camera, spot.pixels[1]);
    if (result) {
      const item = this.#add(spot.pixels, result);
      if (plain && !item.from) {
        const { pixels, ...level } = this.#level(plain, item);
        return this.#end(this.#add(pixels, level));
      }
      return this.#end(item);
    }
    const here = this.scan && readScan(this.scan, at);
    if (here) { // Plain, but the scan knows how high it is.
      const point = pointAtHeight(this.views[0].camera, at, here.height);
      const pixels = [at, project(this.views[1].camera, point)];
      const { error } = triangulate(this.views[0].camera, pixels[0], this.views[1].camera, pixels[1]);
      return this.#end(this.#add(pixels, { point, error, scanned: true }));
    }
    this.plain = at;
    this.#matchByHand(at);
  }

  /** Use a point as an end, if the user is measuring a distance. */
  #end(point) {
    if (this.mode !== 'distance') return;
    if (this.ends[0] === point) return this.#message('That is the same point. Click the other end.', true);
    this.ends.push(point);
    if (this.ends.length === 2) {
      const { ends } = this;
      const same = this.distances.find((other) => ends.every((end) => other.ends.includes(end)));
      if (!same) this.distances.push({ name: `Distance ${ends[0].id} to ${ends[1].id}`, ends });
      const { length } = measureLine(this.views[0].camera, ends);
      this.#setMode('');
      if (this.scan) $('loupe').hidden = true;
      this.notice = `From point ${ends[0].id} to point ${ends[1].id}: ${formatLength(length, this.getUnit())}.`;
    }
    this.refresh();
  }

  async #showSpots() {
    const { views } = this;
    const cameras = views.map(({ camera }) => camera);
    this.finding = true;
    this.refresh();
    let spots = [];
    try {
      spots = await this.#findSpots();
    } catch { /* Points can still be clicked, and a click reports the problem. */ }
    if (this.live || this.views.some((view, index) => view?.camera !== cameras[index])) return;
    this.finding = false;
    this.spots = spots;
    if (this.pending) this.#draw();
    else this.refresh();
  }

  async #match() {
    if (!this.#cornersDone) return this.refresh();
    const square = parseLength($('pair-square').value, this.getUnit());
    if (!square) return this.#message('Enter the size of one square, such as 1 in or 25.4 mm.', true);
    const run = {};
    this.run = run;
    $('pair-submit').disabled = true;
    const { live } = this;
    const { replies, error } = await this.#askGrids(square);
    if (this.run !== run) return;
    $('pair-submit').disabled = false;
    if (error) return this.#message(error, true);
    if (live) {
      const [first] = this.views;
      Object.assign(first, { clicks: onGrid(first.clicks, replies[0].camera, square), found: replies[0].corners });
      this.#gridMatched(square);
      first.camera = replies[0].camera; // The live camera is followed from now on.
      return this.refresh();
    }
    this.views.forEach((view, index) => { view.clicks = onGrid(view.clicks, replies[index].camera, square); });
    this.#gridMatched(square);
    this.#useCameras(replies);
  }

  #gridMatched(square) {
    this.#remember(square);
    this.setupOpen = false;
    this.matched = { columns: null, rows: null, ...this.#counts(), square };
  }

  #useCameras(replies) {
    this.spots = []; // Their heights came from the old cameras.
    this.views.forEach((view, index) => { Object.assign(view, { camera: replies[index].camera, found: replies[index].corners }); });
    this.#showSpots();
  }

  /** Find both cameras from the grid, with each focal length multiplied by change. */
  async #askGrids(square, change = 1) {
    let error = '';
    const views = this.live ? this.views.slice(0, 1) : this.views;
    const replies = await Promise.all(views.map(async ({ canvas, clicks, focal }, index) => {
      try {
        const query = new URLSearchParams({
          corners: clicks.flat().map((value) => Math.max(0, value).toFixed(2)).join(','),
          columns: $('pair-columns').value, rows: $('pair-rows').value, square, focal: focal * change, exact: true,
        });
        const body = await new Promise((resolve) => { canvas.toBlob(resolve, 'image/jpeg', 0.95); });
        const response = await fetch(`/api/grid?${query}`, { method: 'POST', body });
        if (!response.ok) throw new Error();
        const reply = await response.json();
        if (reply.error) error ||= `Picture ${index + 1}: ${reply.error}`;
        else if (!reply.camera) error ||= `Picture ${index + 1}: click the corners in order, going around the block.`;
        return reply;
      } catch {
        error ||= 'Could not measure the grids. Check that “da3d ui” is running; restart it if it was updated.';
        return null;
      }
    }));
    if (this.live) return { replies, error };
    if (!error && replies[0].firstSide !== replies[1].firstSide) {
      error = 'The first corner is not the same one in both pictures. Press Click corners again and start at the same corner.';
    }
    if (!error && distanceBetween(replies[0].camera, replies[1].camera) < 0.1 * replies[0].distance) {
      error = 'The camera hardly moved between the pictures. Move it further and retake picture 2.';
    }
    return { replies, error };
  }

  /** Correct the focal length so that a measured point gets its real height. */
  async #calibrateFrom(item) {
    this.#hold();
    const { views } = this;
    if (views[0].source !== views[1].source) {
      return this.#message('To calibrate, take both pictures with the same camera.', true);
    }
    const square = parseLength($('pair-square').value, this.getUnit());
    const { actual, pixels } = item;
    const run = {};
    this.run = run;
    this.pending = null;
    this.#message('Calibrating…');
    const attempt = async (change) => {
      const { replies, error } = await this.#askGrids(square, change);
      const result = error ? null : triangulate(replies[0].camera, pixels[0], replies[1].camera, pixels[1]);
      return result && { change, replies, height: result.point[2] };
    };
    // Height rises almost in a straight line with focal length, so a few guesses are enough.
    let [before, best] = await Promise.all([attempt(1), attempt(1.05)]);
    for (let tries = 0; before && best && tries < 6 && Math.abs(best.height - actual) > 2e-5; tries += 1) {
      const slope = (best.height - before.height) / (best.change - before.change);
      const change = best.change + (actual - best.height) / slope;
      if (!(slope > 0) || change > MAX_FOCAL_CHANGE || change < 1 / MAX_FOCAL_CHANGE) best = null;
      else [before, best] = [best, await attempt(change)];
    }
    if (this.run !== run) return;
    if (!before || !best || Math.abs(best.height - actual) > 2e-4) {
      return this.#message('No sensible focal length gives that height. Check the height you typed, '
        + 'and that the point is marked on the same spot in both pictures.', true);
    }
    for (const view of views) view.focal *= best.change;
    const cameras = best.replies.map(({ camera }) => camera);
    for (const point of this.points.filter(({ from }) => !from)) {
      Object.assign(point, triangulate(cameras[0], point.pixels[0], cameras[1], point.pixels[1]));
    }
    this.#useCameras(best.replies);
    for (const point of this.points.filter(({ from }) => from)) Object.assign(point, this.#level(point.pixels[0], point.from));
    if (this.outline) this.#scan({ outline: this.outline }); // With the corrected cameras.
    const saved = this.saveFocal(views[0].source, views[0].focal, views[0].canvas);
    const percent = (best.change - 1) * 100;
    this.notice = `Focal length changed by ${percent < 0 ? '−' : '+'}${Math.abs(percent).toFixed(1)}% to match point ${item.id}`
      + `${saved ? ', and saved for this camera' : '. It was not saved, because this camera is not calibrated in this browser'}. `
      + 'Check it against another object of known height.';
    this.refresh();
  }

  #draw() {
    $('pair-save').disabled = !this.views.every(Boolean);
    const step = this.#ready ? (this.scan ? 3 : 2) : this.live ? Number(!this.#gridDone) : Number(this.views.every(Boolean));
    [...$('pair-steps').children].forEach((item, index) => {
      if (index === step) item.setAttribute('aria-current', 'step');
      else item.removeAttribute('aria-current');
    });
    this.#showTools();
    this.#drawLegend();
    const top = this.#highest;
    $('pair-submit').disabled = !this.#cornersDone || this.#gridDone;
    this.#drawButtons();
    for (const [index, { overlay, canvas }] of this.sides.entries()) {
      if (index === 1 && this.live && !this.live.good) { // It shows another picture than the second view.
        overlay.replaceChildren();
        continue;
      }
      const view = this.views[index];
      const nodes = [];
      const size = canvas.width / 100;
      const cross = ([x, y], kind, text) => {
        // A cross leaves the exact spot visible.
        const [cx, cy] = [x + 0.5, y + 0.5];
        const d = `M${cx - size} ${cy}h${size * 2}M${cx} ${cy - size}v${size * 2}`;
        nodes.push(
          shape('path', { d, class: 'casing' }), // Dark edges, to show up on any picture.
          shape('path', { d, class: kind }),
          shape('text', { x: cx + size, y: cy - size / 2, 'font-size': size * 2.4 }, text),
        );
      };
      if (this.scan && index === 0) {
        const { corner: [x, y], width, rows, picture, outline } = this.scan;
        nodes.push(
          shape('image', { href: picture, x, y, width, height: rows }),
          shape('polygon', { points: outline.map((at) => `${at[0] + 0.5},${at[1] + 0.5}`).join(' '), class: 'outline' }),
        );
      }
      if (index === 0 && this.trace.length) {
        nodes.push(shape('path', { d: `M${this.trace.map(([x, y]) => `${x + 0.5} ${y + 0.5}`).join('L')}`, class: 'trace' }));
        for (const [x, y] of this.trace) nodes.push(shape('circle', { cx: x + 0.5, cy: y + 0.5, r: size / 3, class: 'found' }));
      }
      // The map and a traced edge are easier to see without the coloured points.
      for (const { pixels, height } of this.scan || this.trace.length ? [] : this.spots) {
        const [x, y] = pixels[index];
        // Blue on the grid, through green, to red at the highest point.
        const hue = heightHue(height / top);
        nodes.push(shape('circle', { cx: x + 0.5, cy: y + 0.5, r: size / 2.5, class: 'spot', fill: `hsl(${hue} 100% 55%)` }));
      }
      if (view?.camera && !this.spots.length) {
        for (const [x, y] of view.found) nodes.push(shape('circle', { cx: x + 0.5, cy: y + 0.5, r: size / 4, class: 'found' }));
      }
      if (view?.clicks.length === 4) {
        nodes.push(shape('polygon', { points: view.clicks.map(([x, y]) => `${x + 0.5},${y + 0.5}`).join(' '), class: 'block' }));
      }
      view?.clicks.forEach((at, corner) => cross(at, 'corner', corner ? '' : 'first'));
      for (const point of this.points) cross(point.pixels[index], 'point', `${point.id}: ${formatSigned(point.point[2], this.getUnit())}`);
      for (const { ends } of this.distances) {
        const [[x1, y1], [x2, y2]] = ends.map(({ pixels }) => pixels[index].map((value) => value + 0.5));
        const { length } = measureLine(this.views[0].camera, ends);
        nodes.push(
          shape('line', { x1, y1, x2, y2, class: 'distance' }),
          shape('text', { x: (x1 + x2) / 2 + size, y: (y1 + y2) / 2, 'font-size': size * 2.8, class: 'length' }, formatLength(length, this.getUnit())),
        );
      }
      if (this.pending && index === 0) cross(this.pending, 'draft', '');
      if (this.pending && index === 1) {
        const [[x1, y1], [x2, y2]] = guideLine(this.views[0].camera, this.pending, view.camera);
        nodes.push(shape('line', { x1: x1 + 0.5, y1: y1 + 0.5, x2: x2 + 0.5, y2: y2 + 0.5, class: 'guide' }));
      }
      overlay.replaceChildren(...nodes);
    }
  }

  #drawButtons() {
    const { live, views, sides } = this;
    sides.forEach(({ take }, index) => {
      const keep = live && index === 1 && views[1];
      take.textContent = keep ? 'Keep this picture' : `${views[index] && !(live && index === 1) ? 'Retake' : 'Take'} picture ${index + 1}`;
      take.onclick = () => (keep ? this.#hold() : this.#take(index));
      take.classList.toggle('go', Boolean(keep));
      take.classList.toggle('key', !keep);
    });
    const button = $('pair-live');
    button.hidden = Boolean(live);
    button.disabled = !views[0];
    button.title = views[0] ? 'Watch the heights while you slide the camera' : 'Take picture 1 first.';
    const moved = $('live-moved');
    moved.hidden = !live?.hint;
    if (moved.hidden) return;
    moved.querySelector('meter').value = live.moved;
    moved.querySelector('output').textContent = live.hint;
  }

  get #highest() {
    if (this.scan) return this.scan.high;
    return Math.max(0.01, ...this.spots.map(({ height }) => height));
  }

  #drawLegend(under = null) {
    const unit = this.getUnit();
    $('pair-legend').hidden = !this.spots.length && !this.scan;
    $('pair-highest').textContent = formatLength(this.#highest, unit);
    $('pair-under').textContent = under
      ? `${this.scan ? 'Here' : 'This point'}: ${formatSigned(under.height, unit)}${under.measured === false ? ' (filled in)' : ''}`
      : this.scan ? '' : `${this.spots.length} points found`;
  }

  #magnify(index, event) {
    const loupe = $('loupe');
    const at = this.#position(index, event);
    if (this.scan) this.#drawLegend(at && index === 0 ? readScan(this.scan, at) : null);
    else this.#drawLegend(at && this.spots.filter(({ pixels }) => apart(pixels[index], at) <= SPOT_REACH)
      .sort((a, b) => apart(a.pixels[index], at) - apart(b.pixels[index], at))[0]);
    loupe.hidden = !at || Boolean(this.scan && !this.mode && !this.pending); // It would cover the map.
    if (loupe.hidden) return;
    const context = loupe.getContext('2d');
    const span = loupe.width / ZOOM;
    context.imageSmoothingEnabled = false;
    context.fillStyle = '#000';
    context.fillRect(0, 0, loupe.width, loupe.height);
    context.drawImage(
      this.sides[index].canvas, at[0] + 0.5 - span / 2, at[1] + 0.5 - span / 2, span, span, 0, 0, loupe.width, loupe.height,
    );
    context.strokeStyle = getComputedStyle(loupe).borderColor;
    context.beginPath();
    const middle = loupe.width / 2;
    for (const [x, y] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      context.moveTo(middle + x * 5, middle + y * 5);
      context.lineTo(middle + x * middle, middle + y * middle);
    }
    context.stroke();
    const left = event.clientX + 24 + loupe.width > innerWidth ? event.clientX - 24 - loupe.width : event.clientX + 24;
    loupe.style.left = `${left}px`;
    loupe.style.top = `${Math.max(0, event.clientY - 24 - loupe.height)}px`;
  }

  /** One line of the results. Anything with an item can be named and compared with a hand measurement. */
  #row({ id, what, item, result, value, error = '', details, buttons, onActual }) {
    const unit = this.getUnit();
    const row = document.createElement('tr');
    const [name, actual, off] = ['input', 'input', 'span'].map((tag) => document.createElement(tag));
    if (item) {
      name.value = item.name;
      name.ariaLabel = `Name of ${what}`;
      name.oninput = () => { item.name = name.value; this.#keep(); };
      actual.ariaLabel = `${what[0].toUpperCase()}${what.slice(1)} measured by hand`;
      actual.value = item.actual ? formatLength(item.actual, unit) : '';
      const compare = () => {
        off.textContent = item.actual ? formatSigned(value() - item.actual, unit) : '';
        onActual?.();
      };
      actual.oninput = () => {
        item.actual = parseLength(actual.value, unit);
        actual.setAttribute('aria-invalid', Boolean(actual.value.trim()) && !item.actual);
        compare();
        this.#keep();
      };
      compare();
    }
    const last = document.createElement('span');
    last.append(...buttons.flatMap((button) => [button, ' ']));
    for (const content of [id, item ? name : what, result, error, item ? actual : '', off, details, last]) row.insertCell().append(content);
    row.cells[6].className = 'details';
    return row;
  }

  #button(text, onclick, title = '') {
    const button = document.createElement('button');
    Object.assign(button, { type: 'button', className: 'cr-btn sm quiet', textContent: text, onclick, title });
    return button;
  }

  #buildRows() {
    const unit = this.getUnit();
    const { scan } = this;
    $('pair-results').hidden = !this.points.length && !scan;
    $('scan-rows').replaceChildren(...(scan ? [this.#scanRow(scan, unit)] : []));
    $('distance-rows').replaceChildren(...this.distances.map((item) => this.#distanceRow(item, unit)));
    $('pair-rows-body').replaceChildren(...this.points.map((item) => this.#heightRow(item, unit)));
  }

  /** Refresh the numbers only, so that typing and clicking in the table are not interrupted. */
  #updateRows() {
    const unit = this.getUnit();
    const update = (id, items, build) => items.forEach((item, index) => {
      const [old, fresh] = [$(id).rows[index], build(item)];
      for (const cell of [2, 3, 5, 6]) old.cells[cell].firstChild.textContent = fresh.cells[cell].textContent;
    });
    update('distance-rows', this.distances, (item) => this.#distanceRow(item, unit));
    update('pair-rows-body', this.points, (item) => this.#heightRow(item, unit));
  }

  #scanRow(scan, unit) {
    const result = document.createElement('span');
    result.id = 'scan-summary';
    const [length, width] = scan.size.map((side) => formatLength(side, unit));
    result.textContent = `${length} long, ${width} wide`;
    return this.#row({
      id: '', what: 'Scan', result, error: `heights ± ${formatLength(scan.pixel, unit)}`,
      details: `Heights ${formatLength(scan.low, unit)} to ${formatLength(scan.high, unit)}. `
        + `${Math.round(100 * (1 - scan.share))}% filled in from its surroundings (paler).`,
      buttons: [
        this.#button('Points', () => this.#downloadScan(), 'Download X, Y and height of every pixel as CSV'),
        this.#button('Remove', () => { this.#dropScan(); this.refresh(); }),
      ],
    });
  }

  #heightRow(item, unit) {
    const [x, y, height] = item.point;
    const calibrate = this.#button('Calibrate', () => this.#calibrateFrom(item),
      `Correct this camera's focal length from the height measured by hand. Needs a measured point at least ${formatLength(MIN_KNOWN_HEIGHT, unit)} high.`);
    const remove = this.#button('Delete', () => {
      const sharing = this.points.filter((other) => other.from === item).length;
      this.points = this.points.filter((other) => other !== item && other.from !== item);
      const kept = (end) => this.points.includes(end);
      this.distances = this.distances.filter(({ ends }) => ends.every(kept));
      this.ends = this.ends.filter(kept);
      this.refresh();
      if (sharing) this.#message(`Deleted point ${item.id} and ${sharing} that used its height.`);
    });
    return this.#row({
      id: item.id, what: `height ${item.id}`, item, result: formatSigned(height, unit), value: () => item.point[2],
      error: item.from ? `same as point ${item.from.id}` : `${item.scanned ? 'from scan, ' : ''}± ${formatLength(item.error, unit)}`,
      details: `At X ${formatSigned(x, unit)}, Y ${formatSigned(y, unit)} from corner 1`,
      buttons: [calibrate, remove],
      onActual: () => { calibrate.disabled = Boolean(item.from) || !(item.actual >= MIN_KNOWN_HEIGHT); },
    });
  }

  #distanceRow(item, unit) {
    const { length, flat, rise, error } = measureLine(this.views[0].camera, item.ends);
    const between = item.ends.map(({ id }) => id).join(' to ');
    return this.#row({
      id: between, what: `distance ${between}`, item, result: formatLength(length, unit), value: () => measureLine(this.views[0].camera, item.ends).length,
      error: `± ${formatLength(error, unit)}`,
      details: `${formatLength(flat, unit)} along the grid, ${formatLength(rise, unit)} in height`,
      buttons: [this.#button('Delete', () => {
        this.distances = this.distances.filter((other) => other !== item);
        this.refresh();
      })],
    });
  }

  /** Every result in one table. */
  #csv() {
    const unit = this.getUnit();
    const round = (value) => (value === undefined || value === null ? '' : Number(toUnit(value, unit).toFixed(3)));
    const { scan } = this;
    return toCsv([
      ...(scan ? [
        ['length', 'Scan', scan.size[0]], ['width', 'Scan', scan.size[1]],
        ['lowest height', 'Scan', scan.low, scan.pixel], ['highest height', 'Scan', scan.high, scan.pixel],
      ] : []),
      ...this.distances.map(({ name, ends, actual }) => {
        const { length, flat, rise, error } = measureLine(this.views[0].camera, ends);
        return ['distance', name, length, error, actual, null, null, flat, rise];
      }),
      ...this.points.map(({ name, point: [x, y, height], error, actual, from }) => (
        ['height', name, height, error, actual, x, y, null, null, from?.name ?? ''])),
    ].map(([type, name, value, error, actual, x, y, flat, rise, from = '']) => [
      type, name, unit, ...[value, error, actual || null, x, y, flat, rise].map(round), from,
    ]), ['type', 'name', 'unit', 'value', 'one_pixel_error', 'measured_by_hand', 'x', 'y', 'along_grid', 'height_difference', 'same_height_as']);
  }

  #download() {
    download(this.#csv(), 'text/csv', 'da3d-measurements.csv');
  }
}
