// A measurement session as text: both pictures, the clicks, the grid size and the measured points.
const FORMAT = 'da3d-heights';

const isPixel = (at) => Array.isArray(at) && at.length === 2 && at.every(Number.isFinite);
const isCount = (value) => value === null || (Number.isInteger(value) && value >= 1 && value <= 60);

export function writeExample({ name, saved, views, points, distances, outline, columns, rows, square, base = null }) {
  return JSON.stringify({
    format: FORMAT,
    version: 1,
    name,
    saved,
    columns,
    rows,
    square, // Metres, like every other length here.
    base, // The sides of what replaced the mat, if anything.
    outline, // Of the scanned object, in picture 1.
    views: views.map((view) => {
      view.picture ??= view.canvas.toDataURL('image/png'); // Slow, so only once.
      const { source, focal, clicks, picture } = view;
      return { source, focal, clicks, picture };
    }),
    distances: distances.map(({ name, ends, actual }) => ({
      name, ends: ends.map((end) => points.indexOf(end)), actual: actual ?? null,
    })),
    points: points.map(({ name, pixels, actual, from, scanned }) => ({
      name, pixels, scanned: Boolean(scanned), actual: actual ?? null, from: from ? points.indexOf(from) : null, // Whose height it shares.
    })),
  });
}

async function readPicture(url) {
  const image = new Image();
  image.src = url;
  await image.decode();
  const canvas = document.createElement('canvas');
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  canvas.getContext('2d').drawImage(image, 0, 0);
  return canvas;
}

/** Throws if the text is not a complete example. */
export async function readExample(text) {
  const { format, version, name: title, saved, columns, rows, square, views, points, distances = [], outline = null, base = null } = JSON.parse(text);
  const valid = format === FORMAT && version === 1 && isCount(columns) && isCount(rows)
    && (square === null || (Number.isFinite(square) && square > 0))
    && views.length === 2 && views.every(({ focal, clicks, picture }) => focal > 0 && Number.isFinite(focal)
      && clicks.length <= 4 && clicks.every(isPixel) && picture.startsWith('data:image/'))
    && (base === null || (base.length === 2 && base.every((side) => Number.isFinite(side) && side > 0)))
    && (outline === null || (outline.length >= 3 && outline.length <= 5000 && outline.every(isPixel)))
    && points.every(({ name, pixels, actual, from = null }) => typeof name === 'string' && pixels.length === 2
      && pixels.every(isPixel) && (actual === null || Number.isFinite(actual))
      && (from === null || (points[from] && (points[from].from ?? null) === null)))
    && distances.every(({ name, ends, actual }) => typeof name === 'string' && ends.length === 2 && ends[0] !== ends[1]
      && ends.every((end) => Number.isInteger(end) && points[end]) && (actual === null || Number.isFinite(actual)));
  if (!valid) throw new Error('Not an example');
  const canvases = await Promise.all(views.map(({ picture }) => readPicture(picture)));
  return {
    name: typeof title === 'string' ? title : '', saved: Date.parse(saved) || Date.now(), columns, rows, square, points, distances, outline, base,
    views: views.map(({ source, focal, clicks, picture }, index) => ({
      canvas: canvases[index], picture, source: String(source), focal, clicks, camera: null,
    })),
  };
}
