// The height map of one object: asking the server for it, colouring it and reading it.

export const base64 = (canvas, quality) => canvas.toDataURL('image/jpeg', quality).split(',')[1];

const bytes = (text) => Uint8Array.from(atob(text), (letter) => letter.charCodeAt(0));

/** Blue at 0, through green, to red at 1. */
export const heightHue = (part) => 240 * (1 - Math.min(1, Math.max(0, part)));

/**
 * Scan the object at a pixel of the first view ({ near }), or inside an { outline }.
 * Throws an Error that says what to do if it cannot.
 */
export async function scanObject(views, where) {
  let reply;
  try {
    const response = await fetch('/api/scan', {
      method: 'POST',
      body: JSON.stringify({
        pictures: views.map(({ canvas }) => base64(canvas, 0.95)), cameras: views.map(({ camera }) => camera), ...where,
      }),
    });
    if (!response.ok) throw new Error();
    reply = await response.json();
  } catch {
    throw new Error('Could not scan. Check that “da3d ui” is running; restart it if it was updated.');
  }
  if (reply.error) throw new Error(reply.error);
  const heights = new Float32Array(bytes(reply.heights).buffer); // Metres; NaN outside the object.
  const sorted = heights.filter((height) => !Number.isNaN(height)).sort();
  const measured = bytes(reply.measured);
  return {
    ...reply, encoded: reply.heights, heights, measured,
    // A few stray pixels should not set the range.
    low: sorted[Math.floor(sorted.length * 0.01)],
    high: sorted[Math.floor(sorted.length * 0.99)],
    share: measured.reduce((sum, value) => sum + value, 0) / sorted.length,
  };
}

/** A zip Blob of { parts, smoothing, measurements } for a scan. */
export async function exportScan({ canvas, camera }, { corner, width, outline, encoded }, wanted) {
  const response = await fetch('/api/export', {
    method: 'POST',
    body: JSON.stringify({ picture: base64(canvas, 0.95), camera, corner, width, outline, heights: encoded, ...wanted }),
  });
  if (!response.ok) throw new Error();
  return response.blob();
}

/** { height, measured } at a pixel of the first picture, or null outside the object. */
export function readScan({ corner, width, heights, measured }, [x, y]) {
  const [column, row] = [Math.round(x) - corner[0], Math.round(y) - corner[1]];
  const index = row * width + column;
  if (column < 0 || column >= width || !(index >= 0) || !(heights[index] > -Infinity)) return null;
  return { height: heights[index], measured: Boolean(measured[index]) };
}

/** A coloured picture of the heights, as a URL. Filled-in places are paler. */
export function paintScan({ width, rows, heights, measured, high }) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = rows;
  const context = canvas.getContext('2d');
  const picture = context.createImageData(width, rows);
  heights.forEach((height, index) => {
    if (Number.isNaN(height)) return;
    const hue = heightHue(height / high) / 30;
    // The same as hsl(hue 100% 55%) in the scale.
    const colour = [0, 8, 4].map((from) => {
      const at = (from + hue) % 12;
      return 255 * (0.55 - 0.45 * Math.max(-1, Math.min(at - 3, 9 - at, 1)));
    });
    picture.data.set([...colour, measured[index] ? 190 : 120], index * 4);
  });
  context.putImageData(picture, 0, 0);
  return canvas.toDataURL();
}
