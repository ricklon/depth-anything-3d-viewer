// A measurement session as text: both pictures, the clicks, the grid size and the measured points.
const FORMAT = 'da3d-heights';

const isPixel = (at) => Array.isArray(at) && at.length === 2 && at.every(Number.isFinite);
const isCount = (value) => value === null || (Number.isInteger(value) && value >= 1 && value <= 60);

export function writeExample({ name, saved, views, points, outline, columns, rows, square }) {
  return JSON.stringify({
    format: FORMAT,
    version: 1,
    name,
    saved,
    columns,
    rows,
    square, // Metres, like every other length here.
    outline, // Of the scanned object, in picture 1.
    views: views.map((view) => {
      view.picture ??= view.canvas.toDataURL('image/png'); // Slow, so only once.
      const { source, focal, clicks, picture } = view;
      return { source, focal, clicks, picture };
    }),
    points: points.map(({ name, pixels, actual, from }) => ({
      name, pixels, actual: actual ?? null, from: from ? points.indexOf(from) : null, // Whose height it shares.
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
  const { format, version, name: title, saved, columns, rows, square, views, points, outline = null } = JSON.parse(text);
  const valid = format === FORMAT && version === 1 && isCount(columns) && isCount(rows)
    && (square === null || (Number.isFinite(square) && square > 0))
    && views.length === 2 && views.every(({ focal, clicks, picture }) => focal > 0 && Number.isFinite(focal)
      && clicks.length <= 4 && clicks.every(isPixel) && picture.startsWith('data:image/'))
    && (outline === null || (outline.length >= 3 && outline.length <= 5000 && outline.every(isPixel)))
    && points.every(({ name, pixels, actual, from = null }) => typeof name === 'string' && pixels.length === 2
      && pixels.every(isPixel) && (actual === null || Number.isFinite(actual))
      && (from === null || (points[from] && (points[from].from ?? null) === null)));
  if (!valid) throw new Error('Not an example');
  const canvases = await Promise.all(views.map(({ picture }) => readPicture(picture)));
  return {
    name: typeof title === 'string' ? title : '', saved: Date.parse(saved) || Date.now(), columns, rows, square, points, outline,
    views: views.map(({ source, focal, clicks, picture }, index) => ({
      canvas: canvases[index], picture, source: String(source), focal, clicks, camera: null,
    })),
  };
}
