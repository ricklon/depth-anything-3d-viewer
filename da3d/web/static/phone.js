// The phone layout: one picture, one large key at the bottom, and the rest in two sheets.
import { allowSound, signalCount } from './signal.js';

const $ = (id) => document.getElementById(id);
const SMALL = matchMedia('(max-width: 760px), (max-height: 500px) and (pointer: coarse)');

/** Parts that live somewhere else on a phone. */
const MOVES = [
  ['.modes', '#phone-tabs'], ['#live-moved', '#guide-live'], ['.source', '#more-camera'], ['#start', '#more-camera'], ['#stop', '#more-camera'], ['#toolbox', '#more-tools'],
  ['.pair-view:first-child .pair-buttons', '#more-pictures'], ['.pair-view:last-child .pair-buttons', '#more-pictures'],
  ['#print-grid', '#more-pictures'], ['#pair-base-row', '#base-place'],
  ['#session-bar', '#more-session'], ['#controls', '#more-settings'], ['#pair-results', '#results-list'],
];

const TAKES_PICTURE = ['photo', 'take', 'keep'];
const TIMER_SECONDS = 3;
const SHUTTER_KEYS = ['Enter', ' ', 'AudioVolumeUp', 'AudioVolumeDown'];

export class PhoneLayout {
  /** act(name) does what a key says. liveGuide() describes the keys outside Two pictures. onChange() follows a change of layout. */
  constructor({ pair, act, liveGuide, onChange }) {
    Object.assign(this, { pair, act, liveGuide });
    this.moves = MOVES.map(([part, place]) => {
      const node = document.querySelector(part);
      const home = document.createComment(part);
      node.before(home);
      return { node, home, place: document.querySelector(place) };
    });
    for (const id of ['more', 'results', 'base']) {
      const sheet = $(id);
      // Pressing a key, or beside the sheet, is the end of choosing.
      sheet.addEventListener('click', (event) => {
        if (event.target === sheet || event.target.closest(id === 'more' ? 'button' : '.closes')) sheet.close();
      });
    }
    $('bar-more').onclick = () => $('more').showModal();
    $('bar-main').onclick = () => this.#press(this.guide.main);
    $('bar-side').onclick = () => this.#press(this.count ? { act: 'uncount' } : this.guide.side);
    $('guide-pictures').querySelectorAll('button').forEach((button, index) => { button.onclick = () => pair().show(index); });
    this.timed = localStorage.getItem('timer') !== 'off';
    this.count = null; // While counting down: what to do after it, and the seconds left.
    $('timer').onclick = () => {
      this.timed = !this.timed;
      localStorage.setItem('timer', this.timed ? 'on' : 'off');
      this.update();
    };
    this.#listenForShutter();
    SMALL.addEventListener('change', () => { this.#arrange(); onChange(); });
    this.#arrange();
  }

  get active() {
    return SMALL.matches;
  }

  #press({ act }) {
    if (act === 'results' || act === 'base') $(act).showModal();
    else if (act === 'uncount') this.#stopCount();
    else if (this.timed && TAKES_PICTURE.includes(act)) this.#startCount(act);
    else this.act(act);
  }

  /** Leave time to move a hand out of the picture, and for the phone to become still. */
  #startCount(act) {
    allowSound();
    this.count = { act, left: TIMER_SECONDS };
    const tick = () => {
      if (!this.count.left) {
        this.#stopCount();
        this.act(act);
        return;
      }
      signalCount();
      this.update(); // This also ends the count if the camera stopped.
      if (this.count) this.count.timer = setTimeout(() => { this.count.left -= 1; tick(); }, 1000);
    };
    tick();
  }

  #stopCount() {
    clearTimeout(this.count?.timer);
    this.count = null;
    this.update();
  }

  /** A keyboard, or a remote that acts as one, takes the picture at once: no hand is in the way. */
  #listenForShutter() {
    let byKeyboard = false; // Then Enter and Space must still press the chosen key.
    addEventListener('pointerdown', () => { byKeyboard = false; });
    addEventListener('keydown', (event) => {
      if (event.key === 'Tab') byKeyboard = true;
      if (!this.active || !SHUTTER_KEYS.includes(event.key) || !TAKES_PICTURE.includes(this.guide?.main.act)) return;
      if (document.querySelector('dialog[open]') || event.target.closest?.('input, select, textarea')) return;
      if (byKeyboard && event.target.closest?.('button, a') && event.target !== $('bar-main')) return;
      event.preventDefault();
      if (!event.repeat) this.act(this.guide.main.act);
    });
    // Firefox presses a focused key when Space is let go.
    addEventListener('keyup', (event) => { if (event.key === ' ' && this.active && !byKeyboard && event.target === $('bar-main')) event.preventDefault(); });
  }

  #arrange() {
    document.body.classList.toggle('phone', this.active);
    $('pair-close').textContent = this.active ? '3D photo' : 'Live view';
    for (const id of ['more', 'results', 'base']) $(id).close();
    for (const { node, home, place } of this.moves) {
      if (this.active) place.append(node);
      else home.after(node);
    }
  }

  /** Show the current step. The text under its title is the page's own message line. */
  update() {
    const pair = this.active ? this.pair() : null;
    if (this.active) this.guide = pair.active ? pair.guide : this.liveGuide();
    const takes = this.active && TAKES_PICTURE.includes(this.guide.main.act);
    if (this.count && !(takes && this.guide.main.act === this.count.act)) {
      clearTimeout(this.count.timer);
      this.count = null;
    }
    const { count } = this;
    $('timer').hidden = !takes || Boolean(count);
    $('timer').textContent = this.timed ? `Timer: ${TIMER_SECONDS} s` : 'Timer: off';
    $('countdown').hidden = !count;
    $('countdown').textContent = count?.left ?? '';
    if (!this.active) return;
    const { number, title } = this.guide;
    const { main, side } = count
      ? { main: { label: `Hands away… ${count.left}` }, side: { label: 'Cancel', act: 'uncount' } } : this.guide;
    document.body.classList.toggle('two', pair.active);
    document.body.classList.toggle('marked', main.act === 'match' || main.label === 'Matching…');
    $('guide-number').hidden = !number;
    $('guide-number').textContent = number ?? '';
    $('guide-title').textContent = title ?? '';
    $('guide-title').classList.toggle('done', Boolean(title?.endsWith('✓')));
    $('bar-main').textContent = main.label;
    $('bar-main').disabled = !main.act;
    $('bar-main').classList.toggle('stop', main.act === 'stop');
    $('bar-main').classList.toggle('go', main.act !== 'stop');
    $('bar-side').textContent = side?.label ?? '';
    $('bar-side').classList.toggle('none', !side);
    // Only to compare the pictures, so not before both are taken.
    $('guide-pictures').hidden = !pair.hasPicture(1) || Boolean(pair.live);
    $('guide-pictures').querySelectorAll('button').forEach((button, index) => {
      button.ariaPressed = String(pair.shown === index);
      button.disabled = !pair.hasPicture(index);
    });
  }
}
