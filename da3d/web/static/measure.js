// Depth readings taken from one frame. Pure functions, with no page access.
//
// Readings keep the model's raw numbers and pixel positions. Distances are worked
// out when shown, so calibrating a camera also corrects its earlier readings.

import { formatLength } from './units.js';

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

/** The surface direction, pointing away from the camera, from a plane measured by the grid. */
export function planeNormal([a, b, c], focal, width, height) {
  const normal = [a * focal, b * focal, c + (a * (width - 1)) / 2 + (b * (height - 1)) / 2];
  const length = Math.hypot(...normal);
  return normal.map((value) => value / length);
}

/** Where the middle of a shape is, in metres from the lens: right, down, forward. */
function position(shape, depth, [width, height], focal) {
  return [
    ((shape.x + shape.width / 2 - width / 2) * depth) / focal,
    ((shape.y + shape.height / 2 - height / 2) * depth) / focal,
    depth,
  ];
}

/**
 * Where one reading is compared with a surface point: x right, y up the picture, and
 * height towards the camera. Each place is { shape, depth, frame }, with calibrated depth.
 * lift corrects heights, which the model exaggerates even where its distances are right.
 */
export function fromSurface(place, surface, { focal, normal = [0, 0, 1], lift = 1 }) {
  const dot = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
  const from = position(surface.shape, surface.depth, surface.frame, focal);
  const offset = position(place.shape, place.depth, place.frame, focal).map((value, i) => value - from[i]);
  // The picture's "right", laid flat on the surface.
  const flat = [1, 0, 0].map((value, i) => value - normal[0] * normal[i]);
  const right = flat.map((value) => value / Math.hypot(...flat));
  const down = [
    normal[1] * right[2] - normal[2] * right[1],
    normal[2] * right[0] - normal[0] * right[2],
    normal[0] * right[1] - normal[1] * right[0],
  ];
  return { x: dot(offset, right), y: -dot(offset, down), height: -dot(offset, normal) * lift };
}

export const formatDepth = (value, metric, unit) => (metric ? formatLength(value, unit) : `${Math.round(value * 100)}% near`);

const MEASUREMENT_COLUMNS = ['name', 'type', 'source', 'time', 'unit', 'depth', 'width', 'height', 'near', 'far', 'surface_x', 'surface_y', 'surface_height', 'x_px', 'y_px', 'width_px', 'height_px'];

export function toCsv(rows, header = MEASUREMENT_COLUMNS) {
  const cell = (value) => {
    const text = value === undefined || value === null ? '' : String(value);
    return /[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
  };
  return [header, ...rows].map((row) => row.map(cell).join(',')).join('\r\n');
}
