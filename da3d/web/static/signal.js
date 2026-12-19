// Tell someone who is watching the objects, not the screen, that the picture is taken.
const $ = (id) => document.getElementById(id);
let audio = null;
let awake = null; // Set while the screen must stay on.

/** Browsers only allow sound after a touch or click, so call this from one. */
export function allowSound() {
  try {
    audio ??= new AudioContext();
    audio.resume().catch(() => {});
  } catch { /* The flash still shows. */ }
}

export function signalCapture() {
  const flash = $('flash');
  flash.classList.remove('on');
  flash.getBoundingClientRect(); // Restarts the animation.
  flash.classList.add('on');
  navigator.vibrate?.(120); // Not on iPhones.
  beep([[0, 880], [0.11, 1320]]);
}

/** One short sound for each second before a picture. */
export const signalCount = () => beep([[0, 660]]);

function beep(tones) {
  if (audio?.state !== 'running') return;
  const now = audio.currentTime;
  for (const [start, pitch] of tones) {
    const tone = audio.createOscillator();
    const volume = audio.createGain();
    tone.frequency.value = pitch;
    volume.gain.setValueAtTime(0.25, now + start);
    volume.gain.exponentialRampToValueAtTime(0.001, now + start + 0.1);
    tone.connect(volume).connect(audio.destination);
    tone.start(now + start);
    tone.stop(now + start + 0.1);
  }
}

/** Keep a phone's screen on while the camera runs. */
export async function stayAwake(on) {
  const wanted = on ? {} : null;
  awake?.lock?.release();
  awake = wanted;
  if (!wanted) return;
  try {
    const lock = await navigator.wakeLock.request('screen');
    if (awake === wanted) wanted.lock = lock;
    else lock.release();
  } catch { /* Not allowed, for example on low battery. */ }
}

// The browser lets go of the lock when the page is hidden.
addEventListener('visibilitychange', () => { if (awake && !document.hidden) stayAwake(true); });
