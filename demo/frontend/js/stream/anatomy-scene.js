/* The 3D body behind every anatomy figure: three.js and the BodyParts3D meshes in
 * /static/assets/anatomy-3d/ (built by scripts/build_anatomy_3d.py). anatomy.js
 * imports this module only when a figure is drawn, so the page, its organ list and
 * its tests never depend on WebGL or on the CDN that serves three.js.
 *
 * The scene decides nothing. It is told, per organ, which tone to show and whether
 * the organ is selected or pulsing, and it renders only when something changed. */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const BASE = '/static/assets/anatomy-3d/';
// one colour per claim, the same three the prescribing list and the stream use
const TONES = { danger: 0x8c1d18, amber: 0xb4822e, teal: 0x27645e };
const REST = 0xcfc6ba;
// parts that wrap the others are drawn see-through unless they are the ones lit
const WRAPPERS = { bone_marrow: [0xe6dcc6, 0.28], skeletal_muscle: [0xc9a39a, 0.22] };
const QUIET = 0.32;          // the opacity of an unlit organ while another one is lit
const PULSE_MS = 900;

let bodyPromise = null;

/** body.json and body.bin, read once per page and shared by every figure. */
export function loadBody() {
  if (!bodyPromise) {
    bodyPromise = (async () => {
      const manifest = await (await fetch(`${BASE}body.json`)).json();
      const buffer = await (await fetch(`${BASE}${manifest.buffer}`)).arrayBuffer();
      if (buffer.byteLength !== manifest.bytes) throw new Error('The body file is incomplete.');
      const geometries = new Map(manifest.meshes.map((m) => {
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buffer, m.positions, m.vertex_count * 3), 3));
        g.setAttribute('normal', new THREE.BufferAttribute(new Int16Array(buffer, m.normals, m.vertex_count * 3), 3, true));
        g.setIndex(new THREE.BufferAttribute(new Uint32Array(buffer, m.indices, m.index_count), 1));
        return [m.id, g];
      }));
      return { manifest, geometries };
    })().catch((e) => { bodyPromise = null; throw e; });
  }
  return bodyPromise;
}

/** Build a scene inside `stage`. hooks: onPick(organId|null), onHover(organId|null, x, y),
 *  onView() after the camera or the canvas size changed (a label pinned to an organ moves with it). */
export async function createScene(stage, hooks) {
  const { manifest, geometries } = await loadBody();
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x000000, 0);
  stage.prepend(renderer.domElement);
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x9aa1a8, 1.5));
  const key = new THREE.DirectionalLight(0xffffff, 1.6);
  key.position.set(-1.5, 3, 3);
  scene.add(key);
  const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 20);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enablePan = false;
  controls.minDistance = 0.5;
  controls.maxDistance = 5;

  const organs = new Map();
  const materials = [];
  for (const m of manifest.meshes) {
    const context = m.kind === 'context';
    const material = new THREE.MeshStandardMaterial({ color: context ? 0xd8c4b0 : REST, roughness: 0.6,
      transparent: context, opacity: context ? 0.12 : 1, depthWrite: !context, side: THREE.DoubleSide });
    materials.push(material);
    const mesh = new THREE.Mesh(geometries.get(m.id), material);
    mesh.renderOrder = context ? 2 : 1;
    scene.add(mesh);
    if (!context) {
      mesh.userData.organ = m.id;
      organs.set(m.id, { mesh, center: new THREE.Vector3(...m.center), style: {}, pulseUntil: 0 });
    }
  }

  // Front view framing the head to the thighs; the turn buttons only change the angle.
  const target = new THREE.Vector3(0, 1.12, 0);
  function look(degrees) {
    const angle = degrees * Math.PI / 180;
    const distance = 1.3 / Math.tan((camera.fov / 2) * Math.PI / 180) / 2 + 0.25;
    controls.target.copy(target);
    camera.position.set(Math.sin(angle) * distance, target.y + 0.05, Math.cos(angle) * distance);
    controls.update();
    render();
  }

  let frame = 0;
  function render() {
    if (frame) return;
    frame = requestAnimationFrame((now) => {
      frame = 0;
      let pulsing = false;
      for (const organ of organs.values()) {
        const left = organ.pulseUntil - now;
        const glow = organ.style.selected ? 0.22 : 0;
        const pulse = left > 0 ? 0.45 * Math.sin((1 - left / PULSE_MS) * Math.PI) : 0;
        organ.mesh.material.emissive.setHex(organ.style.tone ? TONES[organ.style.tone] : 0x666666)
          .multiplyScalar(glow + pulse);
        pulsing = pulsing || left > 0;
      }
      renderer.render(scene, camera);
      if (pulsing) render();
    });
  }
  controls.addEventListener('change', () => { render(); if (hooks.onView) hooks.onView(); });

  function resize() {
    const { clientWidth: w, clientHeight: h } = stage;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    render();
    if (hooks.onView) hooks.onView();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(stage);

  // a click that is not a drag picks the nearest organ under the pointer, or nothing
  const ray = new THREE.Raycaster();
  const pick = (event) => {
    const box = renderer.domElement.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2((event.clientX - box.left) / box.width * 2 - 1,
      1 - (event.clientY - box.top) / box.height * 2), camera);
    const hit = ray.intersectObjects([...organs.values()].map((o) => o.mesh)).find((h) => h.object.material.opacity > 0.3);
    return hit ? hit.object.userData.organ : null;
  };
  let down = null;
  renderer.domElement.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
  renderer.domElement.addEventListener('pointerup', (e) => {
    if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 5) hooks.onPick(pick(e));
    down = null;
  });
  renderer.domElement.addEventListener('pointermove', (e) => {
    if (e.buttons) return;
    const box = stage.getBoundingClientRect();
    hooks.onHover(pick(e), e.clientX - box.left, e.clientY - box.top);
  });
  renderer.domElement.addEventListener('pointerleave', () => hooks.onHover(null));

  look(0);
  return {
    missing: manifest.missing,
    credit: manifest.source.credit,
    notes: Object.fromEntries(manifest.meshes.map((m) => [m.id, m.note])),
    look,
    /** styles: organ id -> { tone: 'danger'|'amber'|'teal'|null, selected, pulse }. */
    paint(styles) {
      const lit = Object.values(styles).some((s) => s.tone || s.selected);
      for (const [id, organ] of organs) {
        const style = styles[id] || {};
        const [rest, thin] = WRAPPERS[id] || [REST, 1];
        const on = Boolean(style.tone || style.selected);
        // a lit wrapper stays see-through, so the organs inside it remain readable
        const opacity = on ? (thin < 1 ? 0.55 : 1) : lit ? Math.min(thin, QUIET) : thin;
        const material = organ.mesh.material;
        if (material.transparent !== (opacity < 1)) material.needsUpdate = true;   // blending changed
        Object.assign(material, { transparent: opacity < 1, opacity, depthWrite: opacity >= 1 });
        material.color.setHex(style.tone ? TONES[style.tone] : rest);
        if (style.pulse) organ.pulseUntil = performance.now() + PULSE_MS;
        organ.style = style;
      }
      render();
    },
    /** Where an organ sits on the canvas, for the label that names it. */
    place(id) {
      const organ = organs.get(id);
      if (!organ) return null;
      const p = organ.center.clone().project(camera);
      if (Math.abs(p.x) > 1 || Math.abs(p.y) > 1 || p.z > 1) return null;   // off the canvas: no label
      return { x: (p.x + 1) / 2 * stage.clientWidth, y: (1 - p.y) / 2 * stage.clientHeight };
    },
    /** A still picture of the current view (the printed report). */
    snapshot() { renderer.render(scene, camera); return renderer.domElement.toDataURL('image/png'); },
    destroy() {
      cancelAnimationFrame(frame);
      observer.disconnect();
      controls.dispose();
      materials.forEach((material) => material.dispose());
      renderer.dispose();
      renderer.domElement.remove();
    },
  };
}
