// A 3D photo as a .glb file: most 3D apps show it, and this page can open it again.
const MAGIC = 0x46546c67;
const JSON_CHUNK = 0x4e4f534a;
const BIN_CHUNK = 0x004e4942;
const MAX_FILE_BYTES = 100e6;
const MAX_SIDE = 1920;
const padded = (length) => Math.ceil(length / 4) * 4;

/** The points and triangles that scene.js draws. step is the pixels between points. */
function buildMesh({ width, height, values, low, high, metric }, { focal, strength, step, maxJump }) {
  const columns = Math.floor((width - 1) / step) + 1;
  const rows = Math.floor((height - 1) / step) + 1;
  const at = (column, row) => values[Math.min(row * step, height - 1) * width + Math.min(column * step, width - 1)];
  const positions = [];
  const places = [];
  const jumps = [];
  const numbers = new Int32Array(columns * rows).fill(-1); // The point at each place, if it has depth.
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      const value = at(column, row);
      if (value < 0) continue;
      let jump = 0;
      for (const [x, y] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const other = at(Math.max(0, column + x), Math.max(0, row + y));
        if (other >= 0) jump = Math.max(jump, Math.abs(other - value));
      }
      const [x, y] = [column * step - width / 2, height / 2 - row * step];
      const far = low + value * (high - low);
      const size = metric ? far / focal : 2 / Math.max(width, height);
      numbers[row * columns + column] = jumps.length;
      positions.push(x * size, y * size, metric ? -far : -(1 - value) * strength);
      places.push((column * step + 0.5) / width, (row * step + 0.5) / height);
      jumps.push(jump / step);
    }
  }
  const triangles = [];
  for (let row = 0; row < rows - 1; row++) {
    for (let column = 0; column < columns - 1; column++) {
      const a = row * columns + column;
      for (const corners of [[a, a + columns, a + 1], [a + 1, a + columns, a + columns + 1]]) {
        const [p, q, r] = corners.map((corner) => numbers[corner]);
        // The scene cuts where the surface jumps; a file can only leave out whole triangles.
        if (p >= 0 && q >= 0 && r >= 0 && (jumps[p] + jumps[q] + jumps[r]) / 3 <= maxJump) triangles.push(p, q, r);
      }
    }
  }
  return { positions: new Float32Array(positions), places: new Float32Array(places), triangles: new Uint32Array(triangles) };
}

/** A Blob of the photo: picture is a canvas, and look says how the scene draws its depth. */
export async function writePhoto(picture, depth, look) {
  const jpeg = await new Promise((resolve) => { picture.toBlob(resolve, 'image/jpeg', 0.92); });
  const { positions, places, triangles } = buildMesh(depth, look);
  const exact = Uint16Array.from(depth.values, (value) => (value < 0 ? 0 : 1 + Math.round(value * 65534)));
  const parts = [positions, places, triangles, new Uint8Array(await jpeg.arrayBuffer()), exact];
  const bufferViews = [];
  let length = 0;
  for (const { byteLength } of parts) {
    bufferViews.push({ buffer: 0, byteOffset: length, byteLength });
    length += padded(byteLength);
  }
  const ends = (pick, start) => [0, 1, 2].map((axis) => {
    let end = start;
    for (let i = axis; i < positions.length; i += 3) end = pick(end, positions[i]);
    return end;
  });
  const { width, height, low, high, median, metric } = depth;
  const text = new TextEncoder().encode(JSON.stringify({
    asset: { version: '2.0', generator: 'Depth Anything 3D Viewer' },
    extensionsUsed: ['KHR_materials_unlit'],
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0, name: '3D photo' }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, indices: 2, material: 0 }] }],
    materials: [{
      doubleSided: true, extensions: { KHR_materials_unlit: {} },
      pbrMetallicRoughness: { baseColorTexture: { index: 0 }, metallicFactor: 0, roughnessFactor: 1 },
    }],
    textures: [{ source: 0, sampler: 0 }],
    samplers: [{ magFilter: 9729, minFilter: 9729, wrapS: 33071, wrapT: 33071 }],
    images: [{ bufferView: 3, mimeType: 'image/jpeg' }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: positions.length / 3, type: 'VEC3', min: ends(Math.min, Infinity), max: ends(Math.max, -Infinity) },
      { bufferView: 1, componentType: 5126, count: places.length / 2, type: 'VEC2' },
      { bufferView: 2, componentType: 5125, count: triangles.length, type: 'SCALAR' },
    ],
    bufferViews,
    buffers: [{ byteLength: length }],
    extras: { depthPhoto: { bufferView: 4, width, height, low, high, median, metric, focal: look.focal } },
  }));

  const file = new Uint8Array(12 + 8 + padded(text.length) + 8 + length);
  const view = new DataView(file.buffer);
  const numbers = [MAGIC, 2, file.length, padded(text.length), JSON_CHUNK];
  numbers.forEach((number, index) => view.setUint32(index * 4, number, true));
  file.fill(0x20, 20, 20 + padded(text.length)); // JSON is padded with spaces.
  file.set(text, 20);
  const start = 20 + padded(text.length);
  view.setUint32(start, length, true);
  view.setUint32(start + 4, BIN_CHUNK, true);
  parts.forEach((part, index) => {
    file.set(new Uint8Array(part.buffer, part.byteOffset, part.byteLength), start + 8 + bufferViews[index].byteOffset);
  });
  return new Blob([file], { type: 'model/gltf-binary' });
}

/** { picture, depth, focal } from a file that writePhoto made. Throws an Error that says what is wrong. */
export async function readPhoto(file) {
  const wrong = new Error('That is not a 3D photo saved by this page.');
  if (file.size > MAX_FILE_BYTES || file.size < 28) throw wrong;
  try {
    const buffer = await file.arrayBuffer();
    const view = new DataView(buffer);
    if (view.getUint32(0, true) !== MAGIC) throw wrong;
    const length = view.getUint32(12, true);
    const data = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, length)));
    const part = (index) => {
      const { byteOffset, byteLength } = data.bufferViews[index];
      return buffer.slice(28 + length + byteOffset, 28 + length + byteOffset + byteLength);
    };
    const { bufferView, focal, width, height, low, high, median, metric } = data.extras.depthPhoto;
    const raw = new Uint16Array(part(bufferView));
    const sides = [width, height].every((side) => Number.isInteger(side) && side > 1 && side <= MAX_SIDE);
    if (!sides || raw.length !== width * height || ![low, high, median, focal].every(Number.isFinite)) throw wrong;
    const image = await createImageBitmap(new Blob([part(data.images[0].bufferView)], { type: 'image/jpeg' }));
    const picture = document.createElement('canvas');
    [picture.width, picture.height] = [image.width, image.height];
    picture.getContext('2d').drawImage(image, 0, 0);
    const values = Float32Array.from(raw, (value) => (value ? (value - 1) / 65534 : -1));
    return { picture, focal, depth: { width, height, values, low, high, median, metric: Boolean(metric), inferMs: 0 } };
  } catch {
    throw wrong;
  }
}
