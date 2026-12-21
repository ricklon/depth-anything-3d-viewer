// What someone who slides the camera to picture 2 should do differently, in a few words.

const TURNED = 15; // Degrees, besides turning to keep aiming at the objects, which does no harm.
const LIFTED = 0.15; // Times the camera's height.
const EDGE = 0.04; // Share of the picture's width.

/** Which side of the picture corners are close to or past, or ''. */
export function nearEdge(corners, { width, height }) {
  const margin = EDGE * width;
  const [xs, ys] = [0, 1].map((axis) => corners.map((at) => at[axis]));
  const room = { left: Math.min(...xs), right: width - 1 - Math.max(...xs), top: Math.min(...ys), bottom: height - 1 - Math.max(...ys) };
  const [side, least] = Object.entries(room).sort((a, b) => a[1] - b[1])[0];
  return least < margin ? side : '';
}

/**
 * first and now are the cameras of picture 1 and of the live picture, or now is null if what they are
 * placed by is not seen. moved is the share of the needed move. thing is the card, or '' for a mat.
 * edge is the side that it is close to, or was when last seen.
 */
export function coach({ first, now, moved, thing, edge }) {
  if (!now) return thing && edge ? `The ${thing} left the picture (${edge}). Go back a little.` : '';
  if (moved >= 1) return '';
  if (thing && edge) return `The ${thing} is almost out of the picture (${edge}). Aim a little that way.`;
  const [dx, dy, dz] = now.position.map((value, axis) => value - first.position[axis]);
  if (Math.abs(dz) > LIFTED * first.position[2] && Math.abs(dz) > Math.hypot(dx, dy)) {
    return `Slide sideways, not ${dz > 0 ? 'up' : 'down'}.`;
  }
  const cosine = [0, 1, 2].reduce((sum, row) => sum + first.rotation[row][2] * now.rotation[row][2], 0);
  const aiming = Math.atan2(Math.hypot(dx, dy), first.position[2]);
  return Math.acos(Math.min(1, cosine)) > aiming + (TURNED * Math.PI) / 180 ? 'Slide the phone. Do not turn it.' : '';
}
