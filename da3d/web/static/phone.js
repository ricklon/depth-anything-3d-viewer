// The phone layout: one picture, one large key at the bottom, and the rest in two sheets.
const $ = (id) => document.getElementById(id);
const SMALL = matchMedia('(max-width: 760px), (max-height: 500px) and (pointer: coarse)');

/** Parts that live somewhere else on a phone. */
const MOVES = [
  ['.modes', '#phone-tabs'], ['#live-moved', '#guide-live'], ['.source', '#more-camera'], ['#start', '#more-camera'], ['#stop', '#more-camera'], ['#toolbox', '#more-tools'],
  ['.pair-view:first-child .pair-buttons', '#more-pictures'], ['.pair-view:last-child .pair-buttons', '#more-pictures'],
  ['#print-grid', '#more-pictures'],
  ['#session-bar', '#more-session'], ['#controls', '#more-settings'], ['#pair-results', '#results-list'],
];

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
    for (const id of ['more', 'results']) {
      const sheet = $(id);
      // Pressing a key, or beside the sheet, is the end of choosing.
      sheet.addEventListener('click', (event) => {
        if (event.target === sheet || event.target.closest(id === 'more' ? 'button' : '.closes')) sheet.close();
      });
    }
    $('bar-more').onclick = () => $('more').showModal();
    $('bar-main').onclick = () => this.#press(this.guide.main);
    $('bar-side').onclick = () => this.#press(this.guide.side);
    [...$('guide-pictures').children].forEach((button, index) => { button.onclick = () => pair().show(index); });
    SMALL.addEventListener('change', () => { this.#arrange(); onChange(); });
    this.#arrange();
  }

  get active() {
    return SMALL.matches;
  }

  #press({ act }) {
    if (act === 'results') $('results').showModal();
    else this.act(act);
  }

  #arrange() {
    document.body.classList.toggle('phone', this.active);
    $('pair-close').textContent = this.active ? '3D photo' : 'Live view';
    for (const id of ['more', 'results']) $(id).close();
    for (const { node, home, place } of this.moves) {
      if (this.active) place.append(node);
      else home.after(node);
    }
  }

  /** Show the current step. The text under its title is the page's own message line. */
  update() {
    if (!this.active) return;
    const pair = this.pair();
    this.guide = pair.active ? pair.guide : this.liveGuide();
    const { number, title, main, side } = this.guide;
    document.body.classList.toggle('two', pair.active);
    document.body.classList.toggle('marked', main.act === 'match' || main.label === 'Matching…');
    $('guide-number').hidden = !number;
    $('guide-number').textContent = number ?? '';
    $('guide-title').textContent = title ?? '';
    $('bar-main').textContent = main.label;
    $('bar-main').disabled = !main.act;
    $('bar-main').classList.toggle('stop', main.act === 'stop');
    $('bar-main').classList.toggle('go', main.act !== 'stop');
    $('bar-side').textContent = side?.label ?? '';
    $('bar-side').classList.toggle('none', !side);
    [...$('guide-pictures').children].forEach((button, index) => {
      button.ariaPressed = String(pair.shown === index);
      button.disabled = !pair.hasPicture(index);
    });
  }
}
