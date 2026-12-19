// The lithophane dialog: choices, a preview, and files to print from a 3D photo.
import { base64 } from './scan.js';

const $ = (id) => document.getElementById(id);
const CHOICES = ['size', 'nozzle', 'relief', 'cyan', 'magenta', 'yellow'];
const field = (name) => $(`lithophane-${name}`);

/** How near each place is, from 0 to 65535. Nearness makes a better relief than distance: rooms are deep. */
function nearness({ values, low, high, metric }) {
  const [near, far] = [1 / Math.max(low, 0.01), 1 / Math.max(high, 0.02)];
  return Uint16Array.from(values, (value) => {
    if (value < 0) return 0; // Too far to tell.
    const part = metric ? (1 / Math.max(low + value * (high - low), 0.01) - far) / (near - far || 1) : value;
    return Math.round(Math.min(1, Math.max(0, part)) * 65535);
  });
}

function encode(numbers) {
  const bytes = new Uint8Array(numbers.buffer);
  let text = '';
  for (let from = 0; from < bytes.length; from += 32768) text += String.fromCharCode(...bytes.subarray(from, from + 32768));
  return btoa(text);
}

export class LithophaneDialog {
  #shown = null; // The picture and depth being made, ready to send.
  #asking = null;

  /** save(blob) keeps the files and returns their name. onSaved(name) is told it. */
  constructor({ save, onSaved }) {
    this.save = save;
    this.onSaved = onSaved;
    const kept = JSON.parse(localStorage.getItem('lithophane') ?? '{}');
    for (const name of CHOICES) {
      if (kept[name]) field(name).value = kept[name];
      field(name).addEventListener('change', () => this.#preview());
    }
    $('lithophane-cancel').onclick = () => $('lithophane').close();
    $('lithophane').addEventListener('close', () => this.#asking?.abort());
    $('lithophane-form').addEventListener('submit', (event) => {
      event.preventDefault();
      this.#make();
    });
  }

  /** picture is a canvas that shows the same view as the depth. */
  open(picture, depth) {
    this.#shown = { picture: base64(picture, 0.92), near: encode(nearness(depth)), width: depth.width };
    $('lithophane-preview').hidden = true;
    $('lithophane').showModal();
    this.#preview();
  }

  async #ask(query, signal) {
    const chosen = Object.fromEntries(CHOICES.map((name) => [name, field(name).value]));
    localStorage.setItem('lithophane', JSON.stringify(chosen));
    const response = await fetch(`/api/lithophane${query}`, {
      method: 'POST',
      signal,
      body: JSON.stringify({
        ...this.#shown, size: chosen.size, nozzle: Number(chosen.nozzle), relief: Number(chosen.relief),
        steps: [chosen.cyan, chosen.magenta, chosen.yellow].map(Number),
      }),
    });
    if (!response.ok) throw new Error();
    return response.blob();
  }

  async #preview() {
    if (!$('lithophane-form').reportValidity()) return;
    this.#asking?.abort();
    const asking = new AbortController();
    this.#asking = asking;
    $('lithophane-error').textContent = '';
    try {
      const image = URL.createObjectURL(await this.#ask('?preview=true', asking.signal));
      if (this.#asking !== asking) return;
      const view = $('lithophane-preview');
      view.onload = () => URL.revokeObjectURL(image);
      view.src = image;
      view.hidden = false;
    } catch {
      if (!asking.signal.aborted) this.#fail();
    }
  }

  async #make() {
    const key = $('lithophane-save');
    this.#asking?.abort(); // The files matter more than the preview.
    $('lithophane-error').textContent = '';
    key.disabled = true;
    key.textContent = 'Working…';
    try {
      const name = this.save(await this.#ask(''));
      $('lithophane').close();
      this.onSaved(name);
    } catch {
      this.#fail();
    }
    key.disabled = false;
    key.textContent = 'Download';
  }

  #fail() {
    $('lithophane-error').textContent = 'That did not work. Check that “da3d ui” is running; restart it if it was updated.';
  }
}
