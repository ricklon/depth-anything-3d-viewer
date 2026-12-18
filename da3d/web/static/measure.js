// Depth readings taken from one frame. Pure functions, with no page access.
//
// Readings keep the model's raw numbers and pixel positions. Distances are worked
// out when shown, so calibrating a camera also corrects its earlier readings.

const POINT_RADIUS = 2; // A 5x5 patch: steadier than a single pixel.

function validValues(depth, left, top, right, bottom) {
  const values = [];
  for (let y = Math.max(0, top); y < Math.min(depth.height, bottom); y++) {
    for (let x = Math.max(0, left); x < Math.min(depth.width, right); x++) {
      const value = depth.values[y * depth.width + x];
      if (value >= 0) values.push(value);
    }
  }
  return values.sort((a, b) => a - b);
}

const quantile = (sorted, q) => sorted[Math.round((sorted.length - 1) * q)];

/** Metres before calibration, or 0..1 (nearest is 1) when depth is only relative. */
const raw = (depth, value) => (depth.metric ? depth.low + value * (depth.high - depth.low) : value);

/** Read a shape {x, y, width, height}; zero size means a point. Null if no depth there. */
export function read(depth, shape) {
  if (!shape.width) {
    const x = Math.floor(shape.x);
    const y = Math.floor(shape.y);
    const values = validValues(depth, x - POINT_RADIUS, y - POINT_RADIUS, x + POINT_RADIUS + 1, y + POINT_RADIUS + 1);
    return values.length ? { depth: raw(depth, quantile(values, 0.5)) } : null;
  }
  const { x, y, width, height } = shape;
  const box = validValues(depth, Math.floor(x), Math.floor(y), Math.ceil(x + width), Math.ceil(y + height));
  // The corners of a box usually show background, so take distance from its middle.
  const middle = validValues(
    depth, Math.floor(x + width / 4), Math.floor(y + height / 4),
    Math.ceil(x + (width * 3) / 4), Math.ceil(y + (height * 3) / 4),
  );
  if (!middle.length) return null;
  const ends = [raw(depth, quantile(box, 0.05)), raw(depth, quantile(box, 0.95))];
  return { depth: raw(depth, quantile(middle, 0.5)), low: ends[0], high: ends[1] };
}

/** Apply a camera's calibration to a raw reading. */
export function resolve(reading, shape, metric, { scale, focal }) {
  if (!reading) return null;
  if (!metric) return { ...reading };
  const distance = reading.depth * scale;
  const result = { depth: distance };
  if (shape.width) {
    result.low = reading.low * scale;
    result.high = reading.high * scale;
    result.width = (shape.width * distance) / focal;
    result.height = (shape.height * distance) / focal;
  }
  return result;
}

/** Work out the calibration that makes a reading match real measurements in metres. */
export function calibrate(reading, shape, current, { distance, width }) {
  const scale = distance ? distance / reading.depth : current.scale;
  const focal = width ? (shape.width * reading.depth * scale) / width : current.focal;
  return { scale, focal };
}

export function formatLength(metres) {
  return metres < 1 ? `${(metres * 100).toFixed(metres < 0.1 ? 1 : 0)} cm` : `${metres.toFixed(2)} m`;
}

export const formatDepth = (value, metric) => (metric ? formatLength(value) : `${Math.round(value * 100)}% near`);

export function toCsv(rows) {
  const cell = (value) => {
    const text = value === undefined || value === null ? '' : String(value);
    return /[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
  };
  const header = ['name', 'type', 'source', 'time', 'unit', 'depth', 'width', 'height', 'near', 'far', 'x_px', 'y_px', 'width_px', 'height_px'];
  return [header, ...rows].map((row) => row.map(cell).join(',')).join('\r\n');
}
