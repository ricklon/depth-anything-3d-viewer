import { drawDepth } from './colormap.js';
import { GridCalibration, matchDepth } from './grid.js';
import { ObjectCalibration } from './known.js';
import { LithophaneDialog } from './lithophane.js';
import { planeNormal } from './measure.js';
import { Measurements } from './measurements.js';
import { PairHeights } from './pair.js';
import { PhoneLayout } from './phone.js';
import { readPhoto, writePhoto } from './photo.js';
import { decodeDepth } from './protocol.js';
import { report } from './report.js';
import { allowSound, signalCapture, stayAwake } from './signal.js';
import { FrameSource, frameScale } from './source.js';
import { formatLength } from './units.js';

const $ = (id) => document.getElementById(id);
const CLOSE_REPLACED = 4001;
const CLOSE_BUSY = 4002;
const BUSY = 'The computer is showing live 3D. Press Stop on the computer’s page, then try again here.';
const WAITING = 'A phone wants to take a 3D photo. Press Stop to let it.';
const WAITING_SHOWN = 20000; // Milliseconds.
const query = new URLSearchParams(location.search);

const source = new FrameSource();
let scene = null;
let loading3d = null;
let info = { encoder: 'vits', relative: true, metric: true };
let run = null; // The current session; null when stopped.
let file = null;
let latestSource = '';
let photo = null; // The picture of a 3D photo, while one is shown.
let photoSource = ''; // The camera that took it.
let unfinished = null; // A photo whose depth did not arrive.
let latest = null; // The newest depth, kept after stopping so it can still be measured.

// --- Calibration ------------------------------------------------------------

const DEFAULT_CALIBRATION = { scale: 1, focal: 470 };
let calibrations = {};
try {
  calibrations = JSON.parse(localStorage.getItem('calibrations')) ?? {};
} catch { /* Start uncalibrated if the saved values are unreadable. */ }

const sourceName = () => $('source').selectedOptions[0]?.text ?? '';
const getCalibration = (name) => calibrations[name] ?? DEFAULT_CALIBRATION;

function setCalibration(name, value) {
  if (value) calibrations[name] = value;
  else delete calibrations[name];
  localStorage.setItem('calibrations', JSON.stringify(calibrations));
  loadCalibration();
  measurements.refresh();
}

/** Show the chosen camera's own focal length. */
function loadCalibration() {
  $('focal').value = getCalibration(sourceName()).focal;
  applySettings();
}

const getUnit = () => document.querySelector('input[name=unit]:checked').value;
const savedUnit = localStorage.getItem('unit');
if (savedUnit === 'in' || savedUnit === 'mm') document.querySelector(`input[name=unit][value=${savedUnit}]`).checked = true;
const measurements = new Measurements({ getCalibration, setCalibration, getUnit, showStatus });
const grid = new GridCalibration({ getCalibration, setCalibration, getUnit, showStatus, onClose: applySettings });
/** Whether a camera's focal length was measured, not guessed. Heights from two pictures need nothing else. */
const isKnown = (name) => Boolean(getCalibration(name).normal || getCalibration(name).focalKnown);
const viewfinder = document.createElement('canvas');
const lookThrough = () => (source.draw ? source.still(viewfinder) : null);

/** Take a picture at full size. known is whether its focal length was measured. */
function shoot() {
  if (!run) throw new Error('Press Start first.');
  if (!source.draw) throw Object.assign(new Error('The camera is still starting. Try again in a moment.'), { starting: true });
  const name = sourceName();
  const canvas = source.still();
  return { canvas, source: name, focal: (getCalibration(name).focal * canvas.width) / source.canvas.width, known: isKnown(name) };
}
const pair = new PairHeights({
  getUnit,
  isPhone: () => phone.active,
  isRunning: () => Boolean(run?.source),
  isKnown: () => isKnown(sourceName()),
  onChange: () => phone.update(),
  takePicture() {
    const picture = shoot();
    if (!picture.known && !phone.active) throw new Error('This camera is not calibrated. Press Live view, then Calibrate from grid or Calibrate from object.');
    return picture;
  },
  lookThrough,
  saveFocal(name, focal, canvas, isNew = false) {
    const saved = getCalibration(name);
    if (!isKnown(name) && !isNew) return false;
    const value = focal * frameScale(canvas.width, canvas.height);
    if (!saved.normal) {
      setCalibration(name, { ...saved, focal: value, focalKnown: true });
      return true;
    }
    // The grid still looks the same size, so a longer focal length means it is further away.
    const change = value / saved.focal;
    const [x, y, z] = saved.normal;
    const length = Math.hypot(x * change, y * change, z);
    setCalibration(name, {
      ...saved, focal: value, scale: saved.scale * change, normal: [x * change, y * change, z].map((part) => part / length),
    });
    return true;
  },
  onToggle() {
    if (phone.active && run?.shot) stop();
    $('workspace').classList.toggle('pairing', pair.active);
    applySettings();
    useModelIfNeeded();
    phone.update();
  },
});
const known = new ObjectCalibration({
  getUnit,
  lookThrough,
  shoot: () => ({ ...shoot(), depth: !phone.active && latest?.metric && latestSource === sourceName() ? latest : null }),
  save({ canvas, source: name, depth }, reply, base) {
    pair.useBase(base); // Someone who calibrates with a card has no mat at hand.
    if (!saveWithDepth(name, canvas, depth, reply)) pair.saveFocal(name, reply.focal, canvas, true);
    if (pair.active) pair.cameraIsSetUp();
    else showStatus(`✓ Camera is ready: ${name} is calibrated. It can be used for Two pictures too.`, false, true);
  },
  useBox: () => measurements.chooseObject(true),
});

/** Correct the model's distances too, from a flat object seen in both a full-size picture and its depth. */
function saveWithDepth(name, canvas, depth, { focal, plane: [a, b, c], samples }) {
  if (!depth) return false;
  // The plane and places are in pixels of the picture, and the depth has fewer of them.
  const shrink = canvas.width / depth.width;
  const plane = [a * shrink, b * shrink, c + ((a + b) * (shrink - 1)) / 2];
  const match = matchDepth(depth, { corners: samples.map((at) => at.map((value) => (value + 0.5) / shrink - 0.5)), plane });
  if (!match) return false;
  const value = focal / shrink;
  setCalibration(name, {
    ...getCalibration(name), scale: match.scale, focal: value, focalKnown: true, normal: planeNormal(plane, value, depth.width, depth.height),
  });
  return true;
}
const phone = new PhoneLayout({
  pair: () => pair,
  act(name) {
    allowSound();
    if (name === 'start') start();
    else if (name === 'stop') stop();
    else if (name === 'photo') takePhoto();
    else if (name === 'save') savePhoto();
    else if (name === 'open') $('photo-file').click();
    else if (name === 'object') known.open();
    else if (name === 'retry') remakePhoto(unfinished, true);
    else pair.act(name);
  },
  liveGuide() {
    const stopKey = { label: 'Stop', act: 'stop' };
    if (run?.shot) return { main: { label: run.shot.still ? 'Making it 3D…' : 'Hold still…' }, side: { label: 'Cancel', act: 'stop' } };
    if (run) return { main: run.source ? { label: 'Take 3D photo', act: 'photo' } : { label: 'Starting…' }, side: stopKey };
    if (unfinished) return { main: { label: 'Try again', act: 'retry' }, side: { label: 'New photo', act: 'start' } };
    if (photo) return { main: { label: 'New 3D photo', act: 'start' }, side: { label: 'Save', act: 'save' } };
    return { main: { label: 'Start camera', act: 'start' }, side: { label: 'Open', act: 'open' } };
  },
  onChange() {
    useModelIfNeeded();
    pair.refresh();
    scene?.resize();
    phone.update();
  },
});

/** The 3D library is most of this page's size, so a phone fetches it only for 3D photos. */
function load3d() {
  loading3d ??= (async () => {
    try {
      const { DepthScene } = await import('./scene.js');
      scene = new DepthScene($('view'));
      applySettings();
    } catch {
      showStatus('3D is unavailable: its files did not arrive, or this browser has WebGL turned off. 2D depth still works.', true);
      document.querySelector('input[value=depth]').checked = true;
      applySettings();
    }
  })();
  return loading3d;
}

// --- Messages ---------------------------------------------------------------

function showStatus(text = '', isError = false, isDone = false) {
  $('status').textContent = text;
  $('status').classList.toggle('done', isDone);
  $('status').classList.toggle('error', isError);
  if (isError) report(`Shown: ${text}`);
}

function explain(error) {
  if (error.name === 'NotAllowedError' && phone.active) {
    return 'The camera is blocked. Allow it for this page (the icon beside the address), and for your browser in the phone’s settings. Then press Start camera.';
  }
  const reasons = {
    NotAllowedError: 'Camera access is blocked. Allow the camera for this page in your browser, then press Start.',
    NotFoundError: 'That camera is not connected.',
    OverconstrainedError: 'That camera is not connected. Choose another source.',
    NotReadableError: 'That camera is in use by another program, or attached to WSL. Close the other program, or run: usbipd detach',
    AbortError: 'The camera could not start. Unplug it, plug it back in and try again.',
  };
  return reasons[error.name] ?? error.message;
}

// --- Source list ------------------------------------------------------------

async function listSources() {
  const selected = $('source').value;
  const devices = navigator.mediaDevices ? await navigator.mediaDevices.enumerateDevices() : [];
  const cameras = devices.filter((device) => device.kind === 'videoinput');
  const named = cameras.filter((camera) => camera.label);

  const cameraGroup = document.createElement('optgroup');
  cameraGroup.label = 'Cameras';
  if (named.length) {
    for (const camera of named) cameraGroup.append(new Option(camera.label, `camera:${camera.deviceId}`));
  } else if (navigator.mediaDevices) {
    // Browsers hide camera names, and some phones hide the cameras too, until access is allowed.
    cameraGroup.append(new Option('Camera (press Start to allow access)', 'camera:'));
  } else {
    const none = new Option(isSecureContext ? 'This browser has no camera access' : 'The camera needs an https address', '');
    none.disabled = true;
    cameraGroup.append(none);
  }
  const testGroup = document.createElement('optgroup');
  testGroup.label = 'Without a camera';
  testGroup.append(new Option('Test pattern', 'pattern'));
  if (file) testGroup.append(new Option(file.name, 'file'));
  testGroup.append(new Option('Open image or video…', 'browse'));
  $('source').replaceChildren(cameraGroup, testGroup);

  const values = [...$('source').options].map((option) => option.value);
  // A phone starts with the camera used last, or one on its back.
  const last = localStorage.getItem('phoneCamera');
  const best = phone.active && (named.find(({ label }) => label === last) ?? named.find(({ label }) => /back|rear|environment/i.test(label)));
  $('source').value = values.includes(selected) && selected ? selected
    : best ? `camera:${best.deviceId}` : navigator.mediaDevices ? values[0] : 'pattern';
}

async function openSource(onEnded) {
  const choice = $('source').value;
  if (choice === 'pattern') return source.openPattern();
  if (choice === 'file') return source.openFile(file);
  let track = await source.openCamera(choice.slice('camera:'.length), onEnded);
  await listSources(); // Names are available now.
  if (phone.active) {
    // Some iPhones offer several lenses as one camera. It changes lens by itself, which spoils measurements.
    const single = /dual|triple/i.test(track.label) && choice === 'camera:'
      && [...$('source').options].find(({ text }) => /^back camera$/i.test(text));
    if (single) {
      source.close();
      track = await source.openCamera(single.value.slice('camera:'.length), onEnded);
    }
    localStorage.setItem('phoneCamera', track.label);
  }
  const { deviceId, width, height, zoom } = track.getSettings();
  $('source').value = `camera:${deviceId}`;
  $('camera-details').textContent = `${track.label}, ${width} × ${height} pixels${zoom ? `, zoom ${zoom}` : ''}.`;
  report(`Camera: ${$('camera-details').textContent}`);
  loadCalibration();
}

// --- Session ----------------------------------------------------------------

function modelRequest() {
  return JSON.stringify({
    type: 'start', metric: $('metric').checked, inputSize: Number($('input-size').value),
  });
}

async function start() {
  stop();
  photo = unfinished = null;
  loadCalibration(); // A saved 3D photo may have changed it.
  grid.close();
  const session = { socket: null, times: [], timer: null };
  run = session;
  $('start').disabled = true;
  $('stop').disabled = false;
  $('empty').hidden = true;
  phone.update();
  try {
    showStatus('Opening the source…');
    await openSource(() => { if (run === session) fail('The camera was disconnected.'); });
    if (run !== session) return source.close();
    session.source = sourceName();
    showStatus();
    useModelIfNeeded();
    if (phone.active) {
      stayAwake(true);
      pair.refresh();
    } else pair.showCamera();
  } catch (error) {
    if (run === session) fail(explain(error));
  }
}

/** Measuring from two pictures needs only the camera, so on a phone the model is left alone then. */
function useModelIfNeeded() {
  if (!phone.active || !pair.active) load3d();
  const session = run;
  if (!session?.source) return; // start() gets here once the camera is open.
  if (isFinder() && !session.finding) showFinder(session);
  if (phone.active && pair.active) {
    const { socket } = session;
    session.socket = null;
    clearTimeout(session.timer);
    socket?.close();
    $('stats').textContent = '';
    showStatus();
  } else if (session.socket && session.idle && !isFinder()) {
    sendFrame(session); // The page grew to its computer layout.
  } else if (!session.socket) {
    if (isFinder()) { // The model loads while the photo is being lined up.
      applySettings();
      phone.update();
    } else showStatus('Loading the depth model…');
    session.restart = false;
    session.ready = false;
    connect(session);
  }
}

function connect(session) {
  const socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws${phone.active ? '?photo=1' : ''}`);
  socket.binaryType = 'arraybuffer';
  session.socket = socket;
  socket.onopen = () => socket.send(modelRequest());
  const isOld = () => run !== session || session.socket !== socket;
  socket.onclose = (event) => {
    if (isOld()) return;
    if (isFinder() && !session.shot?.still) {
      session.socket = null; // It is opened again for the photo.
      if (event.code === CLOSE_BUSY) showStatus(BUSY, true);
      return;
    }
    fail(event.code === CLOSE_BUSY ? BUSY : event.code === CLOSE_REPLACED
      ? 'Stopped because the viewer was started in another tab.'
      : 'Lost the connection. Check that “da3d ui” is still running, then press Start.');
  };
  socket.onmessage = (event) => {
    if (isOld()) return;
    if (typeof event.data === 'string') {
      const message = JSON.parse(event.data);
      if (message.type === 'error') return fail(message.message);
      if (message.type === 'waiting') { // A frame is still on its way, so send nothing more.
        showStatus(WAITING, true);
        setTimeout(() => { if ($('status').textContent === WAITING) showStatus(); }, WAITING_SHOWN);
        return;
      }
      session.ready = true;
      showStatus();
    } else {
      try {
        const depth = decodeDepth(event.data);
        if (session.shot?.sent) return showPhoto(session, depth);
        showFrame(session, depth);
      } catch (error) {
        return fail(error.message);
      }
    }
    if (session.restart) {
      // The model was changed while a frame was being processed.
      session.restart = false;
      session.ready = false;
      socket.send(modelRequest());
    } else {
      sendFrame(session);
    }
  };
}

// --- 3D photos, instead of live video on a phone -----------------------------

const PHOTO_WAIT = 60000; // Milliseconds. The first photo may have to wait for the model to load.
const isFinder = () => phone.active && !pair.active && Boolean(run || unfinished);

/** Show the camera's picture until a photo is taken. */
function showFinder(session) {
  session.finding = run === session && isFinder() && !session.shot?.still;
  if (!session.finding) return;
  requestAnimationFrame(() => showFinder(session));
  if (source.draw?.()) source.still($('camera-view'));
}

/** Take one sharp picture and turn the camera off. Only then is the model asked for its depth. */
async function takePhoto() {
  const session = run;
  if (!session?.source || session.shot) return;
  session.shot = { still: null, isNew: true };
  phone.update();
  await source.sharpen();
  if (run !== session) return;
  const still = source.still();
  signalCapture();
  source.close();
  session.shot.still = still;
  askForDepth(session);
}

/** Ask again for the depth of a photo, after a failure or a change of model. */
function remakePhoto(still, isNew) {
  stop();
  run = { socket: null, times: [], timer: null, source: photoSource, shot: { still, isNew } };
  $('stop').disabled = false;
  askForDepth(run);
}

function askForDepth(session) {
  const { still } = session.shot;
  unfinished = null;
  photoSource = session.source;
  const view = $('camera-view');
  [view.width, view.height] = [still.width, still.height];
  view.getContext('2d').drawImage(still, 0, 0);
  applySettings();
  phone.update();
  session.timer = setTimeout(() => { if (run === session) fail('The computer did not answer. Check the connection, then try again.'); }, PHOTO_WAIT);
  if (!session.socket) connect(session);
  else if (session.ready) sendFrame(session);
}

async function showPhoto(session, depth) {
  await load3d();
  if (run !== session) return;
  const { still, isNew } = session.shot;
  photo = still;
  if (isNew && scene && isFlat()) document.querySelector('input[value=mesh]').checked = true;
  showFrame(session, depth);
  stop();
  applySettings();
  showStatus('Your 3D photo. Drag to turn it, pinch to zoom.');
  scene?.resize(); // The message takes some of its room.
  if (isNew) scene?.resetView();
}

const MAX_JUMP = 0.06; // As in scene.js.

async function savePhoto() {
  if (!latest) return showStatus('Start a source before saving a 3D photo.', true);
  const { scale } = getCalibration(latestSource);
  const { low, high, median } = latest;
  const blob = await writePhoto(photo ?? $('camera-preview'), { ...latest, low: low * scale, high: high * scale, median: median * scale }, {
    focal: Number($('focal').value), strength: Number($('depth-scale').value), step: subsample(),
    maxJump: $('trim').checked ? MAX_JUMP : Infinity,
  });
  const name = saveFile(blob, 'photo', 'glb');
  showStatus(`Saved ${name} in your downloads. Open it here again, or in another 3D app.`);
}

const lithophane = new LithophaneDialog({
  save: (files) => saveFile(files, 'lithophane', 'zip'),
  onSaved: (name) => showStatus(phone.active
    ? `Saved ${name}. To print it, open this page on your computer and press Get the last lithophane.`
    : `Saved ${name} in your downloads. Unpack it and start with Read me.`),
});

function makeLithophane() {
  if (!latest) return showStatus('Start a source or open a 3D photo before making a lithophane.', true);
  lithophane.open(photo ?? $('camera-preview'), latest);
}

/** Offer files that were made on a phone, as Orca runs on a computer. */
async function findLithophane() {
  if (phone.active || document.hidden) return;
  try {
    const { lithophane: isReady } = await (await fetch('/api/info')).json();
    $('lithophane-last').hidden = !isReady;
  } catch { /* The page already says when the app is not running. */ }
}

async function openPhoto(file) {
  let saved;
  try {
    saved = await readPhoto(file);
  } catch (error) {
    return showStatus(error.message, true);
  }
  stop();
  if (pair.active) pair.close();
  await load3d();
  unfinished = null;
  photo = saved.picture;
  photoSource = 'Saved 3D photo'; // Its distances are already corrected, so no camera's calibration applies.
  $('empty').hidden = true;
  $('metric').checked = saved.depth.metric;
  $('focal').value = saved.focal;
  if (scene && isFlat()) document.querySelector('input[value=mesh]').checked = true;
  source.use(photo);
  showFrame({ source: photoSource, times: [] }, saved.depth);
  $('stats').textContent = '';
  applySettings();
  phone.update();
  showStatus('Your 3D photo. Drag to turn it, pinch to zoom.');
  scene?.resize();
  scene?.resetView();
}

/** One frame is in flight at a time, so a slow model drops frames instead of lagging. */
async function sendFrame(session) {
  const { socket } = session;
  if (run !== session || !socket) return;
  const { shot } = session;
  session.idle = isFinder() && !shot?.still;
  if (session.idle) return; // A phone sends only its photo, not video.
  if (shot?.still) {
    source.use(shot.still);
    shot.sent = true;
  } else if (!source.draw()) {
    session.timer = setTimeout(() => sendFrame(session), 4);
    return;
  }
  try {
    const jpeg = await source.toJpeg();
    if (run === session && session.socket === socket && socket.readyState === WebSocket.OPEN) socket.send(jpeg);
  } catch (error) {
    if (run === session) fail(error.message);
  }
}

function showFrame(session, depth) {
  latest = depth;
  latestSource = session.source;
  const preview = $('camera-preview');
  preview.width = depth.width;
  preview.height = depth.height;
  preview.getContext('2d').drawImage(source.canvas, 0, 0);
  drawDepth($('depth-preview'), depth);
  drawFlatView();
  const { scale } = getCalibration(session.source);
  scene?.update(photo ?? source.canvas, depth.metric
    ? { ...depth, low: depth.low * scale, high: depth.high * scale, median: depth.median * scale } : depth);
  measurements.update({ depth, source: session.source });

  const now = performance.now();
  session.times.push(now);
  while (now - session.times[0] > 2000) session.times.shift();
  const span = now - session.times[0];
  const fps = span > 0 ? ((session.times.length - 1) * 1000) / span : 0;
  const range = depth.metric ? ` · ${formatLength(depth.low * scale, getUnit())} – ${formatLength(depth.high * scale, getUnit())}` : '';
  $('stats').textContent = `${fps.toFixed(0)} fps · model ${depth.inferMs.toFixed(0)} ms · ${depth.width}×${depth.height}${range}`;
}

function stop() {
  const session = run;
  run = null;
  if (session) {
    clearTimeout(session.timer);
    session.socket?.close();
  }
  source.close();
  $('start').disabled = false;
  $('stop').disabled = true;
  $('stats').textContent = '';
  showStatus();
  stayAwake(false);
  if (phone.active) pair.refresh();
  phone.update();
}

function fail(message) {
  const still = run?.shot?.still;
  stop();
  if (still) {
    unfinished = still;
    applySettings();
    phone.update();
  }
  showStatus(message, true);
}

function reloadModel() {
  if (photo && !run) return remakePhoto(photo, false);
  if (!run) return;
  if (run.idle && run.socket?.readyState === WebSocket.OPEN) {
    run.ready = false;
    return run.socket.send(modelRequest());
  }
  if (run.ready) showStatus('Switching model…');
  run.restart = true;
}

// --- Settings ---------------------------------------------------------------

const view = () => document.querySelector('input[name=view]:checked').value;
const isFlat = () => view() === 'camera' || view() === 'depth';

/** The large picture behind the measurement overlay. */
function drawFlatView() {
  if (!latest || grid.active) return; // The picture is frozen while calibrating.
  if (view() === 'depth') drawDepth($('depth-view'), latest);
  if (view() === 'camera') {
    const canvas = $('camera-view');
    canvas.width = latest.width;
    canvas.height = latest.height;
    canvas.getContext('2d').drawImage($('camera-preview'), 0, 0);
  }
}

function applySettings() {
  const metric = $('metric').checked;
  $('depth-scale-value').textContent = Number($('depth-scale').value).toFixed(2);
  $('detail-value').textContent = ['', 'finest', 'fine', 'medium', 'coarse'][$('detail').max - $('detail').value + 1];
  $('focal-value').textContent = `${$('focal').value} px`;
  $('depth-scale-row').hidden = metric;
  $('focal-row').hidden = !metric;
  $('calibrated').hidden = !metric || !isKnown(sourceName());
  const finding = isFinder();
  $('view').hidden = isFlat() || finding;
  $('camera-view').hidden = view() !== 'camera' && !finding;
  $('depth-view').hidden = view() !== 'depth' || finding;
  $('overlay').toggleAttribute('hidden', !isFlat() || grid.active || finding);
  showTools(metric);
  if (!isFlat() || !metric) measurements.chooseSurface(false);
  if (!isFlat() || !metric || grid.active || pair.active) measurements.chooseObject(false);
  $('reset-view').hidden = isFlat() || finding;
  $('snapshot').hidden = finding;
  for (const id of ['photo-save', 'photo-open', 'lithophane-open']) $(id).hidden = isFlat() || finding;
  $('measure-hint').hidden = !isFlat() || grid.active || finding;
  $('measure-hint').textContent = metric
    ? 'Click for distance. Drag a box for size.'
    : 'Click or drag to compare depth. Turn on Metric depth for real distances.';
  drawFlatView();
  scene?.apply({
    view: view(), detail: subsample(), strength: Number($('depth-scale').value),
    trim: $('trim').checked, focal: Number($('focal').value),
  });
  $('command').textContent = command();
}

/** Enable the tools that work in this mode, and say why the others do not. */
function showTools(metric) {
  const live = !pair.active;
  const measuring = live && isFlat() && metric;
  const enable = (id, reason) => {
    $(id).disabled = Boolean(reason);
    $(id).title = reason;
  };
  const finish = grid.active ? 'Finish calibrating first.' : '';
  const switchMode = live ? finish : `Only in ${$('pair-close').textContent}.`;
  enable('pair-open', finish); // A saved session needs no camera or model.
  enable('measure', switchMode);
  enable('object-open', switchMode || (info.metric ? '' : 'Needs the metric model. See MODELS.md.'));
  for (const id of ['surface-open', 'grid-open']) enable(id, switchMode || (measuring ? '' : 'Press Distance and size first.'));
  $('pair-open').ariaPressed = String(!live);
  $('pair-close').ariaPressed = String(live);
  $('measure').ariaPressed = String(measuring);
}

// The slider runs from coarse to fine; --subsample runs the other way.
const subsample = () => 5 - Number($('detail').value);

function command() {
  const choice = $('source').value;
  const words = ['uv run da3d'];
  const is3d = !isFlat();
  const fromFile = choice === 'file';
  const isImage = fromFile && file.type.startsWith('image/');
  const quoted = fromFile ? `'${file.name.replaceAll("'", "'\\''")}'` : '';
  if (isImage) words.push('view3d', quoted);
  else if (fromFile) words.push('video', quoted);
  else words.push(is3d ? 'webcam3d' : 'webcam', '--camera-id 0');
  words.push(`--encoder ${info.encoder}`, `--input-size ${$('input-size').value}`);
  if (isImage || (is3d && !fromFile)) {
    words.push(`--subsample ${subsample()}`);
    if (view() === 'pointcloud') words.push('--display-mode pointcloud');
    if (!$('metric').checked) words.push(`--depth-scale ${$('depth-scale').value}`);
  }
  if ($('metric').checked) {
    words.push('--metric');
    if (is3d || isImage) words.push(`--focal-length-x ${$('focal').value}`, `--focal-length-y ${$('focal').value}`);
    const { scale } = getCalibration(sourceName());
    if (scale !== 1 && (isImage || (is3d && !fromFile))) words.push(`--metric-depth-scale ${scale.toFixed(3)}`);
  }
  return words.join(' ');
}

async function snapshot() {
  const is3d = !isFlat();
  const canvas = is3d ? $('view') : $(`${view()}-view`);
  if (!latest) return showStatus('Start a source before saving a snapshot.', true);
  if (is3d && !scene) return showStatus('3D is still loading. Try again in a moment.', true);
  if (is3d) scene.render(); // WebGL clears its image after each display refresh.
  canvas.toBlob((blob) => saveFile(blob, '', 'png'));
}

function saveFile(blob, kind, type) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = `da3d-${kind && `${kind}-`}${new Date().toISOString().slice(0, 19).replaceAll(':', '')}.${type}`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  return link.download;
}

// --- Wiring -----------------------------------------------------------------

$('start').onclick = start;
$('stop').onclick = stop;
$('reset-view').onclick = () => scene?.resetView();
$('snapshot').onclick = snapshot;
$('photo-save').onclick = savePhoto;
$('lithophane-open').onclick = makeLithophane;
addEventListener('visibilitychange', findLithophane);
$('photo-open').onclick = () => $('photo-file').click();
$('photo-file').addEventListener('change', () => {
  const [saved] = $('photo-file').files;
  $('photo-file').value = '';
  if (saved) openPhoto(saved);
});
$('measure').onclick = () => {
  document.querySelector('input[value=camera]').checked = true;
  if (info.metric && !$('metric').checked) {
    $('metric').checked = true;
    reloadModel();
  }
  applySettings();
};
$('object-open').onclick = () => {
  if (!latest) return showStatus('Choose a camera and press Start, then calibrate.', true);
  $('measure').click(); // Shows the camera picture, with metric depth on.
  known.open();
};
$('camera-object').onclick = () => {
  if (!run) start();
  known.open();
};
$('surface-open').onclick = () => {
  if (!latest?.metric) return showStatus('Press Start with metric depth on, then set the surface.', true);
  measurements.chooseSurface(true);
};
$('grid-open').onclick = () => {
  if (!latest?.metric) return showStatus('Press Start with metric depth on, then calibrate.', true);
  document.querySelector('input[value=camera]').checked = true;
  applySettings();
  measurements.chooseSurface(false);
  grid.open({ depth: latest, source: latestSource, canvas: $('camera-view') });
  applySettings();
};
for (const input of document.querySelectorAll('input[name=view]')) {
  input.addEventListener('change', () => { grid.close(); pair.close(); });
}
$('pair-open').onclick = () => pair.open();
$('units').addEventListener('change', () => {
  localStorage.setItem('unit', getUnit());
  measurements.refresh();
  grid.refresh();
  pair.refresh();
});
$('focal').addEventListener('input', () => {
  const name = sourceName();
  calibrations[name] = { ...getCalibration(name), focal: Number($('focal').value) };
  localStorage.setItem('calibrations', JSON.stringify(calibrations));
  measurements.refresh();
});
$('copy').onclick = async () => {
  await navigator.clipboard.writeText($('command').textContent);
  $('copy').textContent = 'Copied';
  setTimeout(() => { $('copy').textContent = 'Copy'; }, 1500);
};
$('controls').addEventListener('submit', (event) => event.preventDefault());
$('controls').addEventListener('input', applySettings);
$('metric').addEventListener('change', reloadModel);
$('input-size').addEventListener('change', reloadModel);

let lastSource = '';
$('source').addEventListener('change', () => {
  if ($('source').value === 'browse') {
    $('source').value = lastSource;
    $('file').click();
    return;
  }
  lastSource = $('source').value;
  loadCalibration();
  if (run) start(); // Switch straight to the new source.
});
$('file').addEventListener('change', async () => {
  if (!$('file').files.length) return;
  file = $('file').files[0];
  $('file').value = '';
  await listSources();
  $('source').value = lastSource = 'file';
  loadCalibration();
  start();
});
navigator.mediaDevices?.addEventListener('devicechange', listSources);

showStatus(); // Until here the page says that it is loading.
if (phone.active) $('detail').value = $('detail').max; // A photo is drawn once, so it can be finer than video.
await listSources();
lastSource = $('source').value;
loadCalibration();
// ?source=<part of a camera name, or "pattern">&autostart=1 opens ready to go.
const wanted = query.get('source')?.toLowerCase();
if (phone.active && !wanted) pair.open(); // Measuring is what phones are for.
else await load3d();
phone.update();
try {
  info = await (await fetch('/api/info', { signal: AbortSignal.timeout(15000) })).json();
} catch {
  showStatus('This page cannot reach the computer that does the measuring. Check that “da3d ui” is running there and, on a phone, that Tailscale is connected. Then reload.', true);
}
$('metric').disabled = !info.metric;
$('lithophane-last').hidden = phone.active || !info.lithophane;
if (!info.metric) $('metric').parentElement.title = 'The metric model is not downloaded. See MODELS.md.';
if (!info.relative) showStatus('The depth model is not downloaded. Run: uv run da3d bootstrap', true);
applySettings();

if (wanted) {
  if (wanted !== 'pattern' && ![...$('source').options].some((o) => o.value.startsWith('camera:') && o.value.length > 7)) {
    try { // Ask for access first so that cameras can be found by name.
      (await navigator.mediaDevices.getUserMedia({ video: true })).getTracks().forEach((t) => t.stop());
      await listSources();
    } catch (error) { showStatus(explain(error), true); }
  }
  const match = [...$('source').options].find((o) => o.value === wanted || o.text.toLowerCase().includes(wanted));
  if (match) { $('source').value = lastSource = match.value; loadCalibration(); }
  else showStatus(`No source matches “${wanted}”.`, true);
  if (match && query.has('autostart')) start();
}

// A phone keeps a copy of the page, so that it opens at once, and completely, on a poor connection.
if (phone.active && navigator.serviceWorker) {
  const isUpdate = Boolean(navigator.serviceWorker.controller);
  navigator.serviceWorker.addEventListener('controllerchange', () => {
    if (isUpdate && !run && !pair.hasPicture(0)) location.reload(); // Nothing would be lost.
  });
  navigator.serviceWorker.register('sw.js').catch(() => {}); // Private windows do not allow it.
}
addEventListener('beforeinstallprompt', (event) => {
  event.preventDefault();
  $('install').hidden = false;
  $('install').onclick = () => { event.prompt(); $('install').hidden = true; };
});
document.body.dataset.ready = 'true';
report(`Ready, ${innerWidth} × ${innerHeight}${phone.active ? ', phone layout' : ''}, secure: ${isSecureContext}`);
