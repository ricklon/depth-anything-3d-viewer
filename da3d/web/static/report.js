// Tells "da3d ui --log" what happens on this device, because a phone hides its console.
const sent = new Set();

export function report(text) {
  const message = String(text).slice(0, 1000);
  if (sent.size >= 50 || sent.has(message)) return;
  sent.add(message);
  // Not sendBeacon: some browsers hide the page's origin there, and the server then refuses it.
  fetch('api/report', { method: 'POST', body: message, keepalive: true }).catch(() => {});
}

addEventListener('error', (event) => {
  const file = event.target?.src || event.target?.href;
  report(file ? `Did not arrive: ${file}` : `${event.message} (${event.filename}:${event.lineno})`);
}, true); // Files that fail to load are only seen while capturing.
addEventListener('unhandledrejection', ({ reason }) => report(reason?.stack ?? reason));

setTimeout(() => {
  if (document.body.dataset.ready) return;
  const arrived = performance.getEntriesByType('resource').filter((entry) => entry.responseEnd > 0);
  report(`Not ready after 10 seconds. Arrived: ${arrived.map(({ name }) => name.split('/').pop()).join(' ')}`);
}, 10000);
