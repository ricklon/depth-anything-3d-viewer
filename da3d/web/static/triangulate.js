// Where a point is in space, from its place in two pictures of the same grid.
//
// A view is { focal, middle, position, rotation }: its camera in the grid's own axes, in
// metres. x and y lie on the grid and z is height above it.

const dot = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
const along = (p, d, t) => p.map((value, i) => value + t * d[i]);

function ray({ focal, middle, rotation }, [x, y]) {
  const direction = [(x - middle[0]) / focal, (y - middle[1]) / focal, 1];
  return rotation.map((row) => dot(row, direction));
}

/** The pixel where a view sees a point. */
export function project({ focal, middle, position, rotation }, point) {
  const offset = point.map((value, i) => value - position[i]);
  const [x, y, z] = [0, 1, 2].map((column) => dot(rotation.map((row) => row[column]), offset));
  return [middle[0] + (focal * x) / z, middle[1] + (focal * y) / z];
}

/** The middle of the shortest line between two rays. Null if they are parallel. */
function nearest(first, a, second, b) {
  const [d, e] = [ray(first, a), ray(second, b)];
  const between = first.position.map((value, i) => value - second.position[i]);
  const [dd, de, ee] = [dot(d, d), dot(d, e), dot(e, e)];
  const spread = dd * ee - de * de;
  if (spread < 1e-9 * dd * ee) return null;
  const s = (de * dot(e, between) - ee * dot(d, between)) / spread;
  const t = (dd * dot(e, between) - de * dot(d, between)) / spread;
  if (s <= 0 || t <= 0) return null; // Behind a camera.
  const [p, q] = [along(first.position, d, s), along(second.position, e, t)];
  return p.map((value, i) => (value + q[i]) / 2);
}

/**
 * Returns { point, mismatch, error }: mismatch is how far apart the clicks are from
 * agreeing, in pixels, and error is the height change from clicking about a pixel off.
 */
export function triangulate(first, a, second, b) {
  const point = nearest(first, a, second, b);
  if (!point) return null;
  const miss = (view, pixel) => Math.hypot(...project(view, point).map((value, i) => value - pixel[i]));
  let variance = 0;
  for (const [da, db] of [[[1, 0], [0, 0]], [[0, 1], [0, 0]], [[0, 0], [1, 0]], [[0, 0], [0, 1]]]) {
    const moved = nearest(first, [a[0] + da[0], a[1] + da[1]], second, [b[0] + db[0], b[1] + db[1]]);
    if (!moved) return null;
    variance += (moved[2] - point[2]) ** 2;
  }
  return { point, mismatch: miss(first, a) + miss(second, b), error: Math.sqrt(variance) };
}

/** The point a view sees at a pixel, if it is at this height. */
export function pointAtHeight(view, pixel, height) {
  const direction = ray(view, pixel);
  return along(view.position, direction, (height - view.position[2]) / direction[2]);
}

/** Where the second view could see a point clicked in the first, from low to high. */
export function guideLine(first, a, second, low = -0.05, high = 0.6) {
  const top = Math.min(high, first.position[2] * 0.8, second.position[2] * 0.8);
  return [low, top].map((height) => project(second, pointAtHeight(first, a, height)));
}

/** The line between two measured points ({ point, error }), with the effect of a 1-pixel mismatch. */
export function measureLine(view, ends) {
  const [a, b] = ends.map(({ point }) => point);
  const across = b.map((value, i) => value - a[i]);
  const length = Math.hypot(...across);
  let variance = 0;
  for (const { point, error } of ends) {
    // A wrong height also slides the point along the line of sight.
    const moved = pointAtHeight(view, project(view, point), point[2] + error);
    const stretch = length ? dot(across, moved.map((value, i) => value - point[i])) / length : error;
    const pixel = Math.hypot(...point.map((value, i) => value - view.position[i])) / view.focal;
    variance += stretch ** 2 + pixel ** 2;
  }
  return { length, flat: Math.hypot(across[0], across[1]), rise: Math.abs(across[2]), error: Math.sqrt(variance) };
}

export const distanceBetween = (first, second) => Math.hypot(
  ...first.position.map((value, i) => value - second.position[i]),
);
