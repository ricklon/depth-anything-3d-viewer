import * as THREE from './three/three.module.js';
import { OrbitControls } from './three/OrbitControls.js';

// The geometry follows DepthMeshViewer in da3d/viewing/mesh.py. Relative depth is
// orthographic and scaled so the longer image side spans 2 units; metric depth is
// projected through a pinhole camera in metres.
const VERTEX = `
precision highp float;
uniform highp sampler2D depthMap;
uniform vec2 frame;
uniform float strength, low, high, focal, step_, pointScale;
uniform bool metric;
out vec2 vUv;
out float vValid, vJump;

float depthAt(ivec2 p) {
  return texelFetch(depthMap, clamp(p, ivec2(0), ivec2(frame) - 1), 0).r;
}
void main() {
  ivec2 p = ivec2(position.xy);
  float d = depthAt(p);
  float jump = 0.0;
  ivec2 s = ivec2(int(step_), 0);
  for (int i = 0; i < 4; i++) {
    ivec2 o = i == 0 ? s.xy : i == 1 ? -s.xy : i == 2 ? s.yx : -s.yx;
    float n = depthAt(p + o);
    if (n >= 0.0) jump = max(jump, abs(n - d));
  }
  vJump = jump / step_;
  vValid = d < 0.0 ? 0.0 : 1.0;
  vUv = (vec2(p) + 0.5) / frame;

  vec2 centred = (vec2(p) - frame * 0.5) * vec2(1.0, -1.0);
  vec3 point;
  if (metric) {
    float z = low + max(d, 0.0) * (high - low);
    point = vec3(centred * z / focal, -z);
  } else {
    point = vec3(centred * 2.0 / max(frame.x, frame.y), -(1.0 - max(d, 0.0)) * strength);
  }
  gl_Position = projectionMatrix * modelViewMatrix * vec4(point, 1.0);
  float spacing = metric ? -point.z * step_ / focal : 2.0 * step_ / max(frame.x, frame.y);
  gl_PointSize = max(1.0, spacing * pointScale / gl_Position.w);
}`;

const FRAGMENT = `
precision highp float;
uniform sampler2D colorMap;
uniform float maxJump;
in vec2 vUv;
in float vValid, vJump;
out vec4 color;
void main() {
  if (vValid < 0.999 || vJump > maxJump) discard;
  color = vec4(texture(colorMap, vUv).rgb, 1.0);
}`;

export class DepthScene {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.setClearColor(getComputedStyle(document.documentElement).getPropertyValue('--cr-console-bg').trim());
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.01, 1000);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.rotateSpeed = 0.6;
    this.controls.addEventListener('change', () => this.render());
    this.scene = new THREE.Scene();
    this.material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      side: THREE.DoubleSide,
      uniforms: {
        depthMap: { value: null }, colorMap: { value: null },
        frame: { value: new THREE.Vector2(1, 1) },
        strength: { value: 0.5 }, low: { value: 0 }, high: { value: 1 },
        focal: { value: 470 }, step_: { value: 2 }, pointScale: { value: 1 },
        metric: { value: false }, maxJump: { value: 1e9 },
      },
    });
    this.settings = { view: 'mesh', detail: 2, strength: 0.5, trim: true, focal: 470 };
    this.object = null;
    this.depth = null;
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
  }

  apply(settings) {
    this.settings = { ...this.settings, ...settings };
    const { uniforms } = this.material;
    uniforms.strength.value = this.settings.strength;
    uniforms.focal.value = this.settings.focal;
    uniforms.step_.value = this.settings.detail;
    // Fraction of the whole depth range that neighbouring pixels may differ by.
    uniforms.maxJump.value = this.settings.trim ? 0.06 : 1e9;
    if (this.depth) { this.#build(); this.render(); }
  }

  update(sourceCanvas, depth) {
    const { uniforms } = this.material;
    const previous = this.depth;
    this.depth = depth;
    const resized = !previous || previous.width !== depth.width || previous.height !== depth.height;
    const size = `${sourceCanvas.width}x${sourceCanvas.height}`;
    if (uniforms.colorMap.value?.image !== sourceCanvas || size !== this.colorSize) {
      this.colorSize = size; // The picture may be sharper than its depth.
      uniforms.colorMap.value?.dispose();
      const color = new THREE.CanvasTexture(sourceCanvas);
      color.flipY = false;
      color.generateMipmaps = false;
      color.minFilter = THREE.LinearFilter;
      uniforms.colorMap.value = color;
    }
    if (resized) {
      uniforms.depthMap.value?.dispose();
      const map = new THREE.DataTexture(
        depth.values, depth.width, depth.height, THREE.RedFormat, THREE.FloatType,
      );
      map.internalFormat = 'R32F';
      uniforms.depthMap.value = map;
      uniforms.frame.value.set(depth.width, depth.height);
    }
    uniforms.depthMap.value.image.data = depth.values;
    uniforms.depthMap.value.needsUpdate = true;
    uniforms.colorMap.value.needsUpdate = true;
    uniforms.low.value = depth.low;
    uniforms.high.value = depth.high;
    uniforms.metric.value = depth.metric;
    this.#build();
    if (resized || previous.metric !== depth.metric) this.resetView();
    this.render();
  }

  /** Create the vertex grid; the shader moves its points, so it rarely changes. */
  #build() {
    const { width, height } = this.depth;
    const { detail, view } = this.settings;
    const points = view === 'pointcloud';
    const key = `${width}x${height}/${detail}/${points}`;
    if (key === this.key) return;
    this.key = key;

    const columns = Math.floor((width - 1) / detail) + 1;
    const rows = Math.floor((height - 1) / detail) + 1;
    const positions = new Float32Array(columns * rows * 3);
    for (let row = 0, i = 0; row < rows; row++) {
      for (let column = 0; column < columns; column++, i += 3) {
        positions[i] = column * detail;
        positions[i + 1] = row * detail;
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    if (!points) {
      const index = new Uint32Array((columns - 1) * (rows - 1) * 6);
      for (let row = 0, i = 0; row < rows - 1; row++) {
        for (let column = 0; column < columns - 1; column++) {
          const a = row * columns + column;
          index.set([a, a + columns, a + 1, a + 1, a + columns, a + columns + 1], i);
          i += 6;
        }
      }
      geometry.setIndex(new THREE.BufferAttribute(index, 1));
    }
    if (this.object) { this.scene.remove(this.object); this.object.geometry.dispose(); }
    this.object = points ? new THREE.Points(geometry, this.material) : new THREE.Mesh(geometry, this.material);
    this.object.frustumCulled = false; // The shader moves vertices outside the grid's bounds.
    this.scene.add(this.object);
  }

  resetView() {
    if (!this.depth) return;
    const { width, height, metric, median } = this.depth;
    if (metric) {
      // Stand where the real camera is and orbit around the middle of the scene.
      const halfHeight = Math.max(height, width / this.camera.aspect) / 2;
      this.camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan((halfHeight * 1.1) / this.settings.focal));
      this.camera.position.set(0, 0, 0);
      this.controls.target.set(0, 0, -Math.max(median, 0.1));
    } else {
      this.camera.fov = 45;
      const halfHeight = height / Math.max(width, height);
      const halfWidth = width / Math.max(width, height);
      const distance = Math.max(halfHeight, halfWidth / this.camera.aspect) / Math.tan(Math.PI / 8);
      this.camera.position.set(0, 0, distance * 1.1);
      this.controls.target.set(0, 0, -this.settings.strength / 2);
    }
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this.render();
  }

  resize() {
    const { clientWidth, clientHeight } = this.canvas.parentElement;
    if (!clientWidth || !clientHeight) return;
    this.renderer.setSize(clientWidth, clientHeight, false);
    this.camera.aspect = clientWidth / clientHeight;
    this.camera.updateProjectionMatrix();
    this.render();
  }

  render() {
    const pixels = this.canvas.height;
    this.material.uniforms.pointScale.value =
      pixels / (2 * Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2)));
    this.renderer.render(this.scene, this.camera);
  }
}
