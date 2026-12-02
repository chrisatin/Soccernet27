import * as THREE from "three";
import { OrbitControls } from "three/addons/OrbitControls.js";

/* -------------------------------------------------------------------------
 * Constants / DOM
 * ---------------------------------------------------------------------- */
const SPLIT = {
  train: { color: 0x22c55e, css: "#22c55e", label: "Train" },
  test: { color: 0xef4444, css: "#ef4444", label: "Test" },
};
const SELECTED_COLOR = 0xffffff;
const FOCUS_COLOR = 0xfacc15;

const $ = (id) => document.getElementById(id);
const els = {
  viewport: $("viewport"),
  sceneSelect: $("scene-select"),
  sceneMeta: $("scene-meta"),
  pointColor: $("point-color"),
  pointSize: $("point-size"),
  pointSizeVal: $("point-size-val"),
  showPoints: $("show-points"),
  showGrid: $("show-grid"),
  showOtherCams: $("show-other-cams"),
  fitCameras: $("fit-cameras"),
  fitAll: $("fit-all"),
  filterGroup: $("filter-group"),
  search: $("search"),
  cameraList: $("camera-list"),
  selectedBadge: $("selected-badge"),
  cameraEmpty: $("camera-empty"),
  cameraDetails: $("camera-details"),
  cameraTitle: $("camera-title"),
  statId: $("stat-id"),
  statRes: $("stat-res"),
  statFocal: $("stat-focal"),
  statCenter: $("stat-center"),
  statObsLabel: $("stat-obs-label"),
  statObs: $("stat-obs"),
  showImage: $("show-image"),
  imageSource: $("image-source"),
  opacity: $("opacity"),
  opacityVal: $("opacity-val"),
  imageNote: $("image-note"),
  show2d: $("show-2d"),
  show3d: $("show-3d"),
  focusCamera: $("focus-camera"),
  cameraView: $("camera-view"),
  loading: $("loading"),
  loadingText: $("loading-text"),
  toast: $("toast"),
};

/* -------------------------------------------------------------------------
 * Three.js bootstrap
 * ---------------------------------------------------------------------- */
const renderer = new THREE.WebGLRenderer({
  antialias: true,
  powerPreference: "high-performance",
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;
renderer.setClearColor(0x070b10, 1);
els.viewport.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(
  50,
  window.innerWidth / window.innerHeight,
  0.1,
  50000
);
camera.position.set(180, 150, 200);
camera.up.set(0, 1, 0);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.screenSpacePanning = true;
controls.minDistance = 0.2;
controls.maxDistance = 20000;
controls.zoomSpeed = 0.9;
controls.rotateSpeed = 0.85;
controls.panSpeed = 0.9;
controls.target.set(0, 10, 0);
controls.update();

const root = new THREE.Group();
scene.add(root);
const pointsGroup = new THREE.Group();
const camerasGroup = new THREE.Group();
const overlayGroup = new THREE.Group();
const gridGroup = new THREE.Group();
root.add(pointsGroup, camerasGroup, overlayGroup, gridGroup);

const raycaster = new THREE.Raycaster();
const pointerNdc = new THREE.Vector2();
const textureLoader = new THREE.TextureLoader();

/* -------------------------------------------------------------------------
 * State
 * ---------------------------------------------------------------------- */
const state = {
  index: null,
  data: null,
  sceneName: "",
  cameras: [],
  selected: -1,
  filter: "all",
  search: "",
  showPoints: true,
  showGrid: true,
  showOtherCams: true,
  showImage: true,
  show2D: true,
  show3D: true,
  opacity: 0.85,
  imageSource: "auto",
  pointSize: 2,
  pointColor: "uniform",
  lookThrough: false,
  savedView: null,
  textures: new Map(),
  placeholderTex: null,
  basePoints: null,
  matUniform: null,
  matSource: null,
  positionsDisplay: null,
  pointsBox: null,
  proj2D: null,
  highlight3D: null,
  imagePlane: null,
  hitMeshes: [],
  loadToken: 0,
  pointerDown: null,
  toastTimer: null,
};

/* -------------------------------------------------------------------------
 * Small helpers
 * ---------------------------------------------------------------------- */
function dsp(x, y, z) {
  // COLMAP world (z up) -> three.js display (y up): (x, y, z) -> (x, z, -y)
  return new THREE.Vector3(x, z, -y);
}
function dspV(v) {
  return new THREE.Vector3(v.x, v.z, -v.y);
}
function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}
function fmt(v, digits = 2) {
  return Number(v).toFixed(digits);
}
function fmtVec(v, digits = 2) {
  return `${fmt(v.x, digits)}, ${fmt(v.y, digits)}, ${fmt(v.z, digits)}`;
}
function fetchJson(url) {
  return fetch(url, { cache: "no-store" }).then((r) => {
    if (!r.ok) throw new Error(`${r.status} ${r.statusText} — ${url}`);
    return r.json();
  });
}
// Older bundles stored positions/colors as [x, y, z] triples; accept both.
function flattenTriples(values) {
  if (!Array.isArray(values) || !values.length) return [];
  return Array.isArray(values[0]) ? values.flat() : values;
}
function setLoading(on, text = "") {
  if (on) {
    els.loadingText.textContent = text;
    els.loading.style.display = "flex";
    els.loading.classList.remove("fade");
  } else {
    els.loading.classList.add("fade");
    window.setTimeout(() => {
      if (els.loading.classList.contains("fade")) els.loading.style.display = "none";
    }, 260);
  }
}
function toast(message, isError = false) {
  els.toast.textContent = message;
  els.toast.classList.toggle("error", isError);
  els.toast.classList.remove("hidden");
  clearTimeout(state.toastTimer);
  state.toastTimer = window.setTimeout(() => els.toast.classList.add("hidden"), 3600);
}

/* -------------------------------------------------------------------------
 * Camera preparation
 * ---------------------------------------------------------------------- */
function pixelPoint(cam, u, v, depth) {
  const d = cam.data;
  const xc = ((u - d.cx) / d.fx) * depth;
  const yc = ((v - d.cy) / d.fy) * depth;
  return cam.center
    .clone()
    .addScaledVector(cam.ex, xc)
    .addScaledVector(cam.ey, yc)
    .addScaledVector(cam.ez, depth);
}

function prepareCamera(data, index) {
  // COLMAP qvec = (qw, qx, qy, qz) represents world -> camera rotation R.
  const q = new THREE.Quaternion(data.q[1], data.q[2], data.q[3], data.q[0]).normalize();
  const rInv = q.clone().invert(); // camera -> world
  const t = new THREE.Vector3(data.t[0], data.t[1], data.t[2]);

  const centerWorld = t.clone().applyQuaternion(rInv).multiplyScalar(-1);
  const center = dspV(centerWorld);

  const exW = new THREE.Vector3(1, 0, 0).applyQuaternion(rInv);
  const eyW = new THREE.Vector3(0, 1, 0).applyQuaternion(rInv);
  const ezW = new THREE.Vector3(0, 0, 1).applyQuaternion(rInv);
  const ex = dspV(exW);
  const ey = dspV(eyW);
  const ez = dspV(ezW);

  // Target image-plane width of ~8 world units (identical visual scale),
  // capped so very long lenses do not produce absurd frusta.
  const depth = clamp((8 * data.fx) / data.width, 2, 80);
  const cam = {
    data,
    index,
    q,
    t,
    centerWorld,
    center,
    ex,
    ey,
    ez,
    forward: ez.clone(),
    up: ey.clone().negate(), // camera +y is down, so up = -ey
    depth,
    corners: [],
    baseColor: SPLIT[data.split].color,
    group: null,
    line: null,
    centerMesh: null,
    hit: null,
  };
  cam.corners = [
    pixelPoint(cam, 0, 0, depth),
    pixelPoint(cam, data.width, 0, depth),
    pixelPoint(cam, data.width, data.height, depth),
    pixelPoint(cam, 0, data.height, depth),
  ];
  return cam;
}

/* -------------------------------------------------------------------------
 * Build / dispose scene
 * ---------------------------------------------------------------------- */
function disposeMaterial(material) {
  if (!material) return;
  const mats = Array.isArray(material) ? material : [material];
  for (const m of mats) m.dispose();
}

function disposeObject(obj) {
  if (!obj) return;
  if (obj.parent) obj.parent.remove(obj);
  if (obj.geometry) obj.geometry.dispose();
  disposeMaterial(obj.material);
}

function disposeScene() {
  for (const tex of state.textures.values()) tex.dispose();
  state.textures.clear();

  root.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) disposeMaterial(obj.material);
  });
  // Materials that may currently be detached from the mesh (the inactive
  // point-colour variant) are not reached by traverse(), so release them too.
  if (state.matUniform) state.matUniform.dispose();
  if (state.matSource) state.matSource.dispose();
  pointsGroup.clear();
  camerasGroup.clear();
  overlayGroup.clear();
  gridGroup.clear();

  state.cameras = [];
  state.selected = -1;
  state.data = null;
  state.basePoints = null;
  state.matUniform = null;
  state.matSource = null;
  state.positionsDisplay = null;
  state.pointsBox = null;
  state.proj2D = null;
  state.highlight3D = null;
  state.imagePlane = null;
  state.hitMeshes = [];
  state.lookThrough = false;
  state.savedView = null;
  camera.up.set(0, 1, 0);
  camera.fov = 50;
  camera.updateProjectionMatrix();
}

function buildPoints(data) {
  const flat = data.points.positions;
  const n = Math.floor(flat.length / 3);
  const positions = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const x = flat[i * 3];
    const y = flat[i * 3 + 1];
    const z = flat[i * 3 + 2];
    positions[i * 3] = x;
    positions[i * 3 + 1] = z;
    positions[i * 3 + 2] = -y;
  }
  state.positionsDisplay = positions;
  state.pointsBox = new THREE.Box3().setFromArray(positions);

  const src = data.points.colors;
  const colors = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) colors[i] = src[i] / 255;

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));

  state.matUniform = new THREE.PointsMaterial({
    color: 0xb6c8dc,
    size: state.pointSize,
    sizeAttenuation: false,
    transparent: true,
    opacity: 0.9,
    depthWrite: false,
    toneMapped: false,
  });
  state.matSource = new THREE.PointsMaterial({
    vertexColors: true,
    size: state.pointSize,
    sizeAttenuation: false,
    transparent: true,
    opacity: 0.95,
    depthWrite: false,
    toneMapped: false,
  });

  state.basePoints = new THREE.Points(geometry, state.matUniform);
  state.basePoints.frustumCulled = false;
  state.basePoints.renderOrder = 2;
  pointsGroup.add(state.basePoints);
  applyPointStyle();
}

function buildCameraObjects() {
  for (const cam of state.cameras) {
    const group = new THREE.Group();
    group.userData.index = cam.index;

    const segs = [];
    const push = (a, b) => segs.push(a.x, a.y, a.z, b.x, b.y, b.z);
    for (const corner of cam.corners) push(cam.center, corner);
    for (let i = 0; i < 4; i++) push(cam.corners[i], cam.corners[(i + 1) % 4]);

    const lineGeom = new THREE.BufferGeometry();
    lineGeom.setAttribute("position", new THREE.Float32BufferAttribute(segs, 3));
    const line = new THREE.LineSegments(
      lineGeom,
      new THREE.LineBasicMaterial({
        color: cam.baseColor,
        transparent: true,
        opacity: 0.85,
        depthWrite: false,
      })
    );
    line.renderOrder = 5;
    group.add(line);

    const centerMesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.85, 8, 6),
      new THREE.MeshBasicMaterial({ color: cam.baseColor, toneMapped: false })
    );
    centerMesh.position.copy(cam.center);
    group.add(centerMesh);

    // Large, fully transparent sphere for easier click picking.
    const hit = new THREE.Mesh(
      new THREE.SphereGeometry(2.8, 6, 4),
      new THREE.MeshBasicMaterial({
        transparent: true,
        opacity: 0,
        depthWrite: false,
        toneMapped: false,
      })
    );
    hit.position.copy(cam.center);
    hit.userData.index = cam.index;
    group.add(hit);

    cam.group = group;
    cam.line = line;
    cam.centerMesh = centerMesh;
    cam.hit = hit;
    camerasGroup.add(group);
    state.hitMeshes.push(hit);
  }
  updateCameraVisibility();
}

function buildImagePlane() {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute(
    "position",
    new THREE.Float32BufferAttribute(new Float32Array(12), 3)
  );
  // c0 top-left, c1 top-right, c2 bottom-right, c3 bottom-left
  geometry.setAttribute(
    "uv",
    new THREE.Float32BufferAttribute([0, 1, 1, 1, 1, 0, 0, 0], 2)
  );
  geometry.setIndex([0, 1, 2, 0, 2, 3]);
  const material = new THREE.MeshBasicMaterial({
    transparent: true,
    opacity: state.opacity,
    side: THREE.DoubleSide,
    depthWrite: false,
    toneMapped: false,
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.visible = false;
  mesh.renderOrder = 8;
  overlayGroup.add(mesh);
  state.imagePlane = mesh;
}

function buildGrid() {
  if (!state.cameras.length) return;
  const box = cameraBounds();
  const spanX = box.max.x - box.min.x;
  const spanZ = box.max.z - box.min.z;
  const size = Math.max(60, Math.ceil((Math.max(spanX, spanZ) * 1.5) / 20) * 20);
  const divisions = Math.max(6, Math.round(size / 10));
  const grid = new THREE.GridHelper(size, divisions, 0x2b4256, 0x16232f);
  grid.position.set((box.min.x + box.max.x) / 2, 0, (box.min.z + box.max.z) / 2);
  grid.material.transparent = true;
  grid.material.opacity = 0.4;
  grid.material.depthWrite = false;
  grid.renderOrder = 1;
  gridGroup.add(grid);
  gridGroup.visible = state.showGrid;
}

function buildScene(data, sceneName) {
  state.data = data;
  state.sceneName = sceneName;

  data.points.positions = flattenTriples(data.points.positions);
  data.points.colors = flattenTriples(data.points.colors);

  buildPoints(data);
  state.cameras = data.cameras.map((c, i) => prepareCamera(c, i));
  buildCameraObjects();
  buildImagePlane();
  buildGrid();
  updateImageSourceOptions();
  renderList();
  updateMeta();
  applyPointStyle();
  applyOverlayVisibility();
  fitCameras();

  // Show the first train camera's image without moving the fitted view.
  const firstTrain = state.cameras.findIndex((c) => c.data.split === "train");
  if (firstTrain >= 0) selectCamera(firstTrain, { pan: false, scroll: true });
}

/* -------------------------------------------------------------------------
 * Texture helpers
 * ---------------------------------------------------------------------- */
function getTexture(url) {
  if (state.textures.has(url)) return state.textures.get(url);
  const tex = textureLoader.load(
    url,
    undefined,
    undefined,
    () => console.warn(`[viewer] failed to load texture: ${url}`)
  );
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  state.textures.set(url, tex);
  return tex;
}

function placeholderTexture() {
  if (state.placeholderTex) return state.placeholderTex;
  const canvas = document.createElement("canvas");
  canvas.width = 640;
  canvas.height = 360;
  const ctx = canvas.getContext("2d");
  const grad = ctx.createLinearGradient(0, 0, 640, 360);
  grad.addColorStop(0, "#17090b");
  grad.addColorStop(1, "#2a0f13");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 640, 360);
  ctx.strokeStyle = "rgba(239,68,68,0.55)";
  ctx.lineWidth = 4;
  ctx.strokeRect(10, 10, 620, 340);
  ctx.fillStyle = "#ef4444";
  ctx.font = "700 34px Segoe UI, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("TEST CAMERA", 320, 158);
  ctx.fillStyle = "#fca5a5";
  ctx.font = "500 20px Segoe UI, sans-serif";
  ctx.fillText("image withheld", 320, 195);
  ctx.fillStyle = "rgba(252,165,165,0.6)";
  ctx.font = "400 15px Segoe UI, sans-serif";
  ctx.fillText("camera-only test configuration", 320, 230);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  state.placeholderTex = tex;
  return tex;
}

function resolveImage(cam) {
  const images = cam.data.images || {};
  const prefix = `data/${state.sceneName}/`;
  const pick = (key) =>
    images[key] ? { key, url: prefix + images[key] } : null;
  if (state.imageSource === "auto") return pick("orig");
  return pick(state.imageSource) || pick("orig");
}

function updateImageSourceOptions() {
  const available = new Set();
  for (const cam of state.cameras) {
    for (const key of Object.keys(cam.data.images || {})) available.add(key);
  }
  for (const opt of els.imageSource.options) {
    if (opt.value === "auto") continue;
    opt.disabled = !available.has(opt.value);
    opt.textContent =
      opt.value === "orig"
        ? "Original image"
        : opt.value === "3dgs"
          ? "3DGS render"
          : "TS render";
  }
  if (state.imageSource !== "auto" && !available.has(state.imageSource)) {
    state.imageSource = "auto";
  }
  els.imageSource.value = state.imageSource;
}

function updateImagePlane(cam) {
  const plane = state.imagePlane;
  if (!plane || !cam) {
    if (plane) plane.visible = false;
    return;
  }
  const pos = plane.geometry.attributes.position;
  for (let i = 0; i < 4; i++) {
    const p = cam.corners[i];
    pos.setXYZ(i, p.x, p.y, p.z);
  }
  pos.needsUpdate = true;
  plane.geometry.computeBoundingSphere();

  const img = resolveImage(cam);
  plane.material.map = img ? getTexture(img.url) : placeholderTexture();
  plane.material.opacity = state.opacity;
  plane.material.needsUpdate = true;
  plane.visible = state.showImage;

  if (img) {
    els.imageNote.classList.add("hidden");
    els.imageNote.textContent = "";
  } else {
    const note =
      cam.data.split === "test"
        ? "Challenge images are blank placeholders. The test model is camera-only. " +
          "Use Source → 3DGS / TS render if available."
        : "No image texture available for this camera.";
    els.imageNote.textContent = note;
    els.imageNote.classList.remove("hidden");
  }
}

/* -------------------------------------------------------------------------
 * Point overlays (2D projection + 3D highlight)
 * ---------------------------------------------------------------------- */
function disposeOverlayPoints() {
  if (state.proj2D) {
    disposeObject(state.proj2D);
    state.proj2D = null;
  }
  if (state.highlight3D) {
    disposeObject(state.highlight3D);
    state.highlight3D = null;
  }
}

function computeProjections(cam) {
  const flat = state.data.points.positions;
  const base = state.positionsDisplay;
  const total = flat.length / 3;
  const observed =
    cam.data.split === "train" && Array.isArray(cam.data.obs) ? cam.data.obs : null;
  const count = observed ? observed.length : total;

  const p2d = [];
  const p3d = [];
  const tmp = new THREE.Vector3();
  const d2 = cam.depth * 0.992;

  for (let k = 0; k < count; k++) {
    const i = observed ? observed[k] : k;
    tmp
      .set(flat[i * 3], flat[i * 3 + 1], flat[i * 3 + 2])
      .applyQuaternion(cam.q)
      .add(cam.t);
    const z = tmp.z;
    if (z <= 1e-4) continue;
    const u = (cam.data.fx * tmp.x) / z + cam.data.cx;
    const v = (cam.data.fy * tmp.y) / z + cam.data.cy;
    if (u < 0 || u > cam.data.width || v < 0 || v > cam.data.height) continue;

    const xc = ((u - cam.data.cx) / cam.data.fx) * d2;
    const yc = ((v - cam.data.cy) / cam.data.fy) * d2;
    p2d.push(
      cam.center.x + cam.ex.x * xc + cam.ey.x * yc + cam.ez.x * d2,
      cam.center.y + cam.ex.y * xc + cam.ey.y * yc + cam.ez.y * d2,
      cam.center.z + cam.ex.z * xc + cam.ey.z * yc + cam.ez.z * d2
    );
    p3d.push(base[i * 3], base[i * 3 + 1], base[i * 3 + 2]);
  }

  return {
    count: p2d.length / 3,
    p2d: new Float32Array(p2d),
    p3d: new Float32Array(p3d),
    observed: !!observed,
  };
}

function updatePointOverlays(cam) {
  disposeOverlayPoints();
  if (!cam) return;

  const { count, p2d, p3d, observed } = computeProjections(cam);

  if (count > 0) {
    const geom2d = new THREE.BufferGeometry();
    geom2d.setAttribute("position", new THREE.BufferAttribute(p2d, 3));
    state.proj2D = new THREE.Points(
      geom2d,
      new THREE.PointsMaterial({
        color: 0xfacc15,
        size: 3,
        sizeAttenuation: false,
        depthTest: false,
        depthWrite: false,
        transparent: true,
        opacity: 0.95,
        toneMapped: false,
      })
    );
    state.proj2D.renderOrder = 30;
    state.proj2D.frustumCulled = false;
    state.proj2D.visible = state.show2D;
    overlayGroup.add(state.proj2D);

    const geom3d = new THREE.BufferGeometry();
    geom3d.setAttribute("position", new THREE.BufferAttribute(p3d, 3));
    state.highlight3D = new THREE.Points(
      geom3d,
      new THREE.PointsMaterial({
        color: 0xfde68a,
        size: 4,
        sizeAttenuation: false,
        depthWrite: false,
        transparent: true,
        opacity: 0.95,
        toneMapped: false,
      })
    );
    state.highlight3D.renderOrder = 15;
    state.highlight3D.frustumCulled = false;
    state.highlight3D.visible = state.show3D;
    overlayGroup.add(state.highlight3D);
  }

  if (observed) {
    els.statObsLabel.textContent = "Observed points";
    els.statObs.textContent = count.toLocaleString();
  } else {
    els.statObsLabel.textContent = "Projected train points";
    els.statObs.textContent = `${count.toLocaleString()} / ${(
      state.data.points.positions.length / 3
    ).toLocaleString()}`;
  }
}

/* -------------------------------------------------------------------------
 * UI: list / info / meta
 * ---------------------------------------------------------------------- */
function matchSearch(cam) {
  if (!state.search) return true;
  const s = state.search.toLowerCase();
  return (
    cam.data.name.toLowerCase().includes(s) ||
    String(cam.data.id).includes(s) ||
    cam.data.split.includes(s)
  );
}

function renderList() {
  const visible = state.cameras.filter(matchSearch);
  const splits =
    state.filter === "all" ? ["train", "test"] : [state.filter];
  els.cameraList.innerHTML = "";

  for (const split of splits) {
    const items = visible.filter((c) => c.data.split === split);
    if (!items.length) continue;

    const section = document.createElement("div");
    section.className = "list-section";
    const head = document.createElement("div");
    head.className = "list-section-head";
    head.innerHTML = `<span class="dot ${split}"></span><span>${SPLIT[split].label}</span><span class="count">${items.length}</span>`;
    section.appendChild(head);

    for (const cam of items) {
      const item = document.createElement("div");
      item.className = "cam-item";
      if (cam.index === state.selected) item.classList.add("active");
      item.dataset.index = cam.index;
      item.title = `${cam.data.name} · camera id ${cam.data.id}`;
      const badge =
        cam.data.split === "train" && Array.isArray(cam.data.obs)
          ? `${cam.data.obs.length}`
          : "—";
      item.innerHTML = `<span class="dot ${split}"></span>
        <span class="cam-name">${cam.data.name}</span>
        <span class="cam-id">#${cam.data.id}</span>
        <span class="cam-badge">${badge}</span>`;
      section.appendChild(item);
    }
    els.cameraList.appendChild(section);
  }

  if (!els.cameraList.children.length) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "No cameras match.";
    els.cameraList.appendChild(empty);
  }
}

function updateListSelection(scroll = true) {
  for (const el of els.cameraList.querySelectorAll(".cam-item.active")) {
    el.classList.remove("active");
  }
  const item = els.cameraList.querySelector(
    `.cam-item[data-index="${state.selected}"]`
  );
  if (item) {
    item.classList.add("active");
    if (scroll) item.scrollIntoView({ block: "nearest" });
  }
}

function updateMeta() {
  const stats = state.data.stats;
  const baselineKeys = new Set();
  for (const cam of state.cameras) {
    for (const key of Object.keys(cam.data.images || {})) {
      if (key !== "orig") baselineKeys.add(key);
    }
  }
  const extras = [];
  if (baselineKeys.has("3dgs")) extras.push("3DGS renders");
  if (baselineKeys.has("ts")) extras.push("TS renders");
  els.sceneMeta.textContent =
    `${stats.trainCameras} train · ${stats.testCameras} test · ` +
    `${stats.points.toLocaleString()} points` +
    (extras.length ? ` · ${extras.join(" + ")}` : "");
}

function updateInfo(cam) {
  els.cameraEmpty.classList.add("hidden");
  els.cameraDetails.classList.remove("hidden");

  const split = cam.data.split;
  els.selectedBadge.textContent = SPLIT[split].label;
  els.selectedBadge.className = `badge ${split}`;

  els.cameraTitle.innerHTML = `${cam.data.name} <small>camera #${cam.data.id}</small>`;
  els.statId.textContent = cam.data.id;
  els.statRes.textContent = `${cam.data.width} × ${cam.data.height}`;
  els.statFocal.textContent = `${fmt(cam.data.fx, 1)}, ${fmt(cam.data.fy, 1)}`;
  els.statCenter.textContent = fmtVec(cam.centerWorld, 2);
  els.statObsLabel.textContent =
    split === "train" ? "Observed points" : "Projected train points";
  els.statObs.textContent =
    split === "train" && Array.isArray(cam.data.obs)
      ? cam.data.obs.length.toLocaleString()
      : "…";

  // Per-camera availability of image sources.
  for (const opt of els.imageSource.options) {
    if (opt.value === "auto") continue;
    opt.disabled = !(cam.data.images && cam.data.images[opt.value]);
  }
}

/* -------------------------------------------------------------------------
 * Selection / navigation
 * ---------------------------------------------------------------------- */
function selectCamera(index, opts = {}) {
  const { pan = true, scroll = true } = opts;
  const cam = state.cameras[index];
  if (!cam) return;

  const prev = state.selected;
  if (prev >= 0 && prev !== index) {
    const p = state.cameras[prev];
    p.line.material.color.setHex(p.baseColor);
    p.line.material.opacity = 0.85;
    p.centerMesh.material.color.setHex(p.baseColor);
    p.centerMesh.scale.setScalar(1);
  }

  state.selected = index;
  updateCameraVisibility();
  cam.line.material.color.setHex(SELECTED_COLOR);
  cam.line.material.opacity = 1;
  cam.centerMesh.material.color.setHex(FOCUS_COLOR);
  cam.centerMesh.scale.setScalar(1.45);

  updateInfo(cam);
  updateImagePlane(cam);
  updatePointOverlays(cam);
  updateListSelection(scroll);

  if (state.lookThrough) {
    applyCameraView(cam);
  } else if (pan) {
    // Pan the view so the selected camera becomes the orbit target while
    // preserving the current orientation and distance.
    const delta = cam.center.clone().sub(controls.target);
    controls.target.add(delta);
    camera.position.add(delta);
    controls.update();
  }
}

function visibleIndices() {
  return state.cameras
    .filter(
      (c) =>
        (state.filter === "all" || c.data.split === state.filter) &&
        matchSearch(c)
    )
    .map((c) => c.index);
}

function navigate(delta) {
  const vis = visibleIndices();
  if (!vis.length) return;
  let pos = vis.indexOf(state.selected);
  if (pos === -1) pos = delta > 0 ? -1 : 0;
  const next = vis[(pos + delta + vis.length) % vis.length];
  selectCamera(next);
}

function ensureVisible(cam) {
  let changed = false;
  if (state.filter !== "all" && state.filter !== cam.data.split) {
    state.filter = "all";
    for (const btn of els.filterGroup.querySelectorAll("button")) {
      btn.classList.toggle("active", btn.dataset.filter === "all");
    }
    updateCameraVisibility();
    changed = true;
  }
  if (state.search && !matchSearch(cam)) {
    state.search = "";
    els.search.value = "";
    changed = true;
  }
  if (changed) renderList();
}

function navigateOtherSplit(delta) {
  if (state.selected < 0) {
    navigate(delta);
    return;
  }
  const cur = state.cameras[state.selected];
  const otherSplit = cur.data.split === "train" ? "test" : "train";
  const others = state.cameras
    .filter((c) => c.data.split === otherSplit)
    .sort((a, b) => a.data.id - b.data.id);
  if (!others.length) {
    toast(`No ${otherSplit} cameras in this scene.`);
    return;
  }
  let best = 0;
  let bestDist = Infinity;
  for (let i = 0; i < others.length; i++) {
    const dist = Math.abs(others[i].data.id - cur.data.id);
    if (dist < bestDist) {
      bestDist = dist;
      best = i;
    }
  }
  const pos = (best + delta + others.length) % others.length;
  ensureVisible(others[pos]);
  selectCamera(others[pos].index);
}

/* -------------------------------------------------------------------------
 * View controls
 * ---------------------------------------------------------------------- */
function cameraBounds() {
  const box = new THREE.Box3();
  for (const cam of state.cameras) {
    box.expandByPoint(cam.center);
    for (const p of cam.corners) box.expandByPoint(p);
  }
  if (box.isEmpty()) box.setFromCenterAndSize(new THREE.Vector3(), new THREE.Vector3(20, 20, 20));
  return box;
}

function fitBox(box) {
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const radius = Math.max(size.x, size.y, size.z, 1) * 0.5;
  const fov = THREE.MathUtils.degToRad(camera.fov);
  const distance = (radius / Math.sin(fov / 2)) * 1.25;
  const dir = new THREE.Vector3(0.78, 0.58, 0.72).normalize();
  camera.position.copy(center).addScaledVector(dir, distance);
  controls.target.copy(center);
  camera.up.set(0, 1, 0);
  controls.update();
}

function fitCameras() {
  fitBox(cameraBounds());
}

function fitAll() {
  if (!state.pointsBox) {
    fitCameras();
    return;
  }
  const box = cameraBounds().clone().union(state.pointsBox);
  fitBox(box);
}

function focusSelected() {
  const cam = state.cameras[state.selected];
  if (!cam) return;
  if (state.lookThrough) exitCameraView(false);
  const d = cam.depth;
  camera.up.copy(cam.up);
  camera.position
    .copy(cam.center)
    .addScaledVector(cam.forward, -d * 1.8)
    .addScaledVector(cam.up, d * 0.65)
    .addScaledVector(cam.ex, d * 0.55);
  controls.target.copy(cam.center).addScaledVector(cam.forward, d * 0.35);
  camera.fov = 50;
  camera.updateProjectionMatrix();
  controls.update();
}

function applyCameraView(cam) {
  const aspect = camera.aspect;
  const fovYImg = 2 * Math.atan(cam.data.height / (2 * cam.data.fy));
  const fovXImg = 2 * Math.atan(cam.data.width / (2 * cam.data.fx));
  const fovY = Math.max(
    fovYImg,
    2 * Math.atan(Math.tan(fovXImg / 2) / Math.max(aspect, 1e-3))
  );
  camera.fov = clamp(THREE.MathUtils.radToDeg(fovY), 1.5, 110);
  camera.up.copy(cam.up);
  camera.position.copy(cam.center);
  controls.target.copy(cam.center).addScaledVector(cam.forward, cam.depth * 2);
  camera.updateProjectionMatrix();
  controls.update();
}

function enterCameraView() {
  const cam = state.cameras[state.selected];
  if (!cam) {
    toast("Select a camera first.");
    return;
  }
  if (state.lookThrough) {
    exitCameraView(true);
    return;
  }
  state.savedView = {
    position: camera.position.clone(),
    target: controls.target.clone(),
    fov: camera.fov,
    up: camera.up.clone(),
  };
  state.lookThrough = true;
  if (!state.showImage) {
    state.showImage = true;
    els.showImage.checked = true;
    updateImagePlane(cam);
  }
  updateCameraVisibility();
  els.cameraView.innerHTML = "Exit view <kbd>V</kbd>";
  applyCameraView(cam);
}

function exitCameraView(restore = true) {
  state.lookThrough = false;
  updateCameraVisibility();
  els.cameraView.innerHTML = "Camera view <kbd>V</kbd>";
  camera.up.set(0, 1, 0);
  if (restore && state.savedView) {
    camera.position.copy(state.savedView.position);
    controls.target.copy(state.savedView.target);
    camera.fov = state.savedView.fov;
    camera.up.copy(state.savedView.up);
    camera.updateProjectionMatrix();
    controls.update();
  } else {
    camera.fov = 50;
    camera.updateProjectionMatrix();
    fitCameras();
  }
  state.savedView = null;
}

/* -------------------------------------------------------------------------
 * Style toggles
 * ---------------------------------------------------------------------- */
function applyPointStyle() {
  if (!state.basePoints) return;
  state.basePoints.material =
    state.pointColor === "source" ? state.matSource : state.matUniform;
  state.matUniform.size = state.pointSize;
  state.matSource.size = state.pointSize;
  state.basePoints.visible = state.showPoints;
  els.pointSizeVal.textContent = state.pointSize;
}

function applyOverlayVisibility() {
  if (state.proj2D) state.proj2D.visible = state.show2D;
  if (state.highlight3D) state.highlight3D.visible = state.show3D;
  if (state.imagePlane) state.imagePlane.visible = state.showImage;
}

// Camera frusta are hidden in camera view (V) so the image plane and points
// are unobstructed, and other cameras can be hidden to declutter the scene.
function cameraVisible(cam) {
  if (state.lookThrough) return false;
  if (state.filter !== "all" && cam.data.split !== state.filter) return false;
  if (!state.showOtherCams && state.selected >= 0 && cam.index !== state.selected) {
    return false;
  }
  return true;
}

function updateCameraVisibility() {
  for (const cam of state.cameras) cam.group.visible = cameraVisible(cam);
}

function setFilter(filter) {
  state.filter = filter;
  for (const btn of els.filterGroup.querySelectorAll("button")) {
    btn.classList.toggle("active", btn.dataset.filter === filter);
  }
  updateCameraVisibility();
  renderList();
  const vis = visibleIndices();
  if (vis.length && !vis.includes(state.selected)) {
    selectCamera(vis[0]);
  }
}

/* -------------------------------------------------------------------------
 * Picking
 * ---------------------------------------------------------------------- */
function pickCamera(clientX, clientY) {
  const rect = renderer.domElement.getBoundingClientRect();
  pointerNdc.set(
    ((clientX - rect.left) / rect.width) * 2 - 1,
    -((clientY - rect.top) / rect.height) * 2 + 1
  );
  raycaster.setFromCamera(pointerNdc, camera);
  const hits = raycaster.intersectObjects(state.hitMeshes, false);
  for (const hit of hits) {
    const parent = hit.object.parent;
    if (!parent || parent.visible) return hit.object.userData.index;
  }
  return -1;
}

renderer.domElement.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  state.pointerDown = { x: e.clientX, y: e.clientY };
});
renderer.domElement.addEventListener("pointerup", (e) => {
  const start = state.pointerDown;
  state.pointerDown = null;
  if (e.button !== 0 || !start) return;
  if (Math.hypot(e.clientX - start.x, e.clientY - start.y) > 6) return;
  const index = pickCamera(e.clientX, e.clientY);
  if (index >= 0) selectCamera(index);
});

let hoverRaf = 0;
renderer.domElement.addEventListener("pointermove", (e) => {
  if (hoverRaf) return;
  hoverRaf = requestAnimationFrame(() => {
    hoverRaf = 0;
    renderer.domElement.style.cursor =
      pickCamera(e.clientX, e.clientY) >= 0 ? "pointer" : "grab";
  });
});

/* -------------------------------------------------------------------------
 * Collapsible panels
 * ---------------------------------------------------------------------- */
function setupCollapsiblePanel(panel, storageKey, name, autoCollapse = false) {
  const head = panel.querySelector(".panel-head");
  const toggle = panel.querySelector(".panel-toggle");
  if (!head) return;

  const apply = (collapsed) => {
    panel.classList.toggle("collapsed", collapsed);
    if (toggle) {
      const label = collapsed
        ? `Expand ${name} panel`
        : `Collapse ${name} panel`;
      toggle.setAttribute("aria-expanded", String(!collapsed));
      toggle.title = label;
      toggle.setAttribute("aria-label", label);
    }
  };

  let stored = null;
  try {
    stored = window.localStorage.getItem(storageKey);
  } catch {
    stored = null;
  }
  const narrow = window.matchMedia("(max-width: 980px)").matches;
  apply(stored === "1" || (stored === null && autoCollapse && narrow));

  head.addEventListener("click", (event) => {
    // Never collapse while interacting with a control inside the header.
    if (
      event.target.closest("input, select, button:not(.panel-toggle), a, .segmented")
    ) {
      return;
    }
    // On narrow screens the left panel is a bottom sheet, not a side rail.
    if (window.matchMedia("(max-width: 720px)").matches) return;
    const collapsed = !panel.classList.contains("collapsed");
    apply(collapsed);
    try {
      window.localStorage.setItem(storageKey, collapsed ? "1" : "0");
    } catch {
      /* storage may be unavailable */
    }
  });
}

setupCollapsiblePanel($("left-panel"), "viewer.panel.left.collapsed", "cameras", true);
setupCollapsiblePanel($("right-panel"), "viewer.panel.right.collapsed", "details");

/* -------------------------------------------------------------------------
 * UI events
 * ---------------------------------------------------------------------- */
els.sceneSelect.addEventListener("change", () => loadScene(els.sceneSelect.value));

els.filterGroup.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-filter]");
  if (btn) setFilter(btn.dataset.filter);
});

els.search.addEventListener("input", () => {
  state.search = els.search.value.trim();
  renderList();
  updateListSelection(false);
});

els.pointColor.addEventListener("change", () => {
  state.pointColor = els.pointColor.value;
  applyPointStyle();
});

els.pointSize.addEventListener("input", () => {
  state.pointSize = Number(els.pointSize.value);
  applyPointStyle();
});

els.showPoints.addEventListener("change", () => {
  state.showPoints = els.showPoints.checked;
  applyPointStyle();
});

els.showGrid.addEventListener("change", () => {
  state.showGrid = els.showGrid.checked;
  gridGroup.visible = state.showGrid;
});

els.showOtherCams.addEventListener("change", () => {
  state.showOtherCams = els.showOtherCams.checked;
  updateCameraVisibility();
});

els.opacity.addEventListener("input", () => {
  state.opacity = Number(els.opacity.value) / 100;
  els.opacityVal.textContent = `${els.opacity.value}%`;
  if (state.imagePlane) state.imagePlane.material.opacity = state.opacity;
});

els.showImage.addEventListener("change", () => {
  state.showImage = els.showImage.checked;
  if (state.imagePlane) state.imagePlane.visible = state.showImage;
});

els.imageSource.addEventListener("change", () => {
  state.imageSource = els.imageSource.value;
  if (state.selected >= 0) {
    updateImagePlane(state.cameras[state.selected]);
  }
});

els.show2d.addEventListener("change", () => {
  state.show2D = els.show2d.checked;
  applyOverlayVisibility();
});

els.show3d.addEventListener("change", () => {
  state.show3D = els.show3d.checked;
  applyOverlayVisibility();
});

els.fitCameras.addEventListener("click", fitCameras);
els.fitAll.addEventListener("click", fitAll);
els.focusCamera.addEventListener("click", focusSelected);
els.cameraView.addEventListener("click", enterCameraView);

els.cameraList.addEventListener("click", (e) => {
  const item = e.target.closest(".cam-item");
  if (!item) return;
  selectCamera(Number(item.dataset.index));
});

window.addEventListener("keydown", (e) => {
  if (e.target.matches("input, select, textarea")) return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const key = e.key;
  if (key === "ArrowLeft") {
    e.preventDefault();
    navigate(-1);
  } else if (key === "ArrowRight") {
    e.preventDefault();
    navigate(1);
  } else if (key === "ArrowUp") {
    e.preventDefault();
    navigateOtherSplit(-1);
  } else if (key === "ArrowDown") {
    e.preventDefault();
    navigateOtherSplit(1);
  } else if (key === " ") {
    e.preventDefault();
    els.showImage.click();
  } else if (key === "f" || key === "F") {
    focusSelected();
  } else if (key === "v" || key === "V") {
    enterCameraView();
  } else if (key === "p" || key === "P") {
    els.show2d.click();
  } else if (key === "h" || key === "H") {
    els.show3d.click();
  } else if (key === "w" || key === "W") {
    els.showOtherCams.click();
  } else if (key === "r" || key === "R") {
    if (state.lookThrough) exitCameraView(false);
    fitCameras();
  } else if (key === "Escape") {
    if (state.lookThrough) exitCameraView(true);
  }
});

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  if (state.lookThrough && state.selected >= 0) {
    applyCameraView(state.cameras[state.selected]);
  }
});

/* -------------------------------------------------------------------------
 * Scene loading
 * ---------------------------------------------------------------------- */
async function loadScene(name) {
  const token = ++state.loadToken;
  setLoading(true, `Loading ${name}…`);
  disposeScene();
  try {
    const data = await fetchJson(`data/${name}/scene.json`);
    if (token !== state.loadToken) return;
    buildScene(data, name);
    els.sceneSelect.value = name;
    setLoading(false);
  } catch (err) {
    console.error(err);
    setLoading(true, `Failed to load ${name}. Run python tools/build_viewer.py first.`);
    toast(String(err.message || err), true);
  }
}

async function init() {
  setLoading(true, "Loading viewer data…");
  try {
    const index = await fetchJson("data/index.json");
    state.index = index;
    if (!index.scenes || !index.scenes.length) {
      throw new Error("No scenes in data/index.json");
    }
    els.sceneSelect.innerHTML = index.scenes
      .map((s) => `<option value="${s.name}">${s.name}</option>`)
      .join("");
    els.sceneSelect.value = index.scenes[0].name;
    await loadScene(index.scenes[0].name);
    if (index.scenes.length < 2) els.sceneSelect.disabled = true;
  } catch (err) {
    console.error(err);
    setLoading(
      true,
      "Could not load viewer data. Build it with: python tools/build_viewer.py"
    );
    toast(String(err.message || err), true);
  }
}

init();

renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
});
