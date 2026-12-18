// Mirrors da3d/web/protocol.py.
const HEADER_BYTES = 32;

export function decodeDepth(buffer) {
  const view = new DataView(buffer);
  if (view.getUint32(0, false) !== 0x44413344) throw new Error('Unexpected reply from the server');
  const width = view.getUint16(4, true);
  const height = view.getUint16(6, true);
  const raw = new Uint16Array(buffer, HEADER_BYTES, width * height);
  // Normalised 0..1, with -1 marking pixels that have no depth.
  const values = new Float32Array(raw.length);
  for (let i = 0; i < raw.length; i++) values[i] = raw[i] ? (raw[i] - 1) / 65534 : -1;
  return {
    width, height, values,
    low: view.getFloat32(8, true),
    high: view.getFloat32(12, true),
    median: view.getFloat32(16, true),
    inferMs: view.getFloat32(20, true),
    metric: (view.getUint32(24, true) & 1) === 1,
    sequence: view.getUint32(28, true),
  };
}
