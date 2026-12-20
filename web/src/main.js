// skeleton26 — страница просмотра (CC0 1.0 или MIT). Сетки костей — BodyParts3D, CC BY 4.0.

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js';
import { Skeleton } from './kinematics.js';
import { buildChain, solveIK } from './ik.js';
import { Collisions } from './collision.js';
import { exportBVH } from './bvh.js';
import { POSES } from './poses.js';
import { SoftTissues, SYSTEMS, SOURCES } from './soft.js';
import { Picker } from './pick.js';

const REGIONS = [
  ['cranium', 'Cranium', 'череп'],
  ['columna vertebralis', 'Columna vertebralis', 'позвоночник'],
  ['thorax', 'Thorax', 'грудная клетка'],
  ['membrum superius', 'Membrum superius', 'верхняя конечность'],
  ['membrum inferius', 'Membrum inferius', 'нижняя конечность'],
];
const BONE_COLOR = new THREE.Color(0xe9e1cf);
const SELECTED_EMISSIVE = new THREE.Color(0x7a4200);
const HOVER_EMISSIVE = new THREE.Color(0x2a2a2a);
const COLLISION_COLOR = new THREE.Color(0xd8433a);
const AXIS_COLORS = [0xd8433a, 0x2f9e44, 0x1f6fd1];

// ---------------------------------------------------------------------------- данные

function decodeBase64(text) {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index++) bytes[index] = binary.charCodeAt(index);
  return bytes.buffer;
}

function decodeData() {
  const embedded = window.SKELETON26_DATA;
  return {
    data: embedded.skeleton, buffer: decodeBase64(embedded.mesh),
    soft: embedded.soft, softBuffer: embedded.softMesh ? decodeBase64(embedded.softMesh) : null,
    za: embedded.za, zaBuffer: embedded.zaMesh ? decodeBase64(embedded.zaMesh) : null,
  };
}

function el(tag, attributes = {}, children = []) {
  const element = document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) {
    if (key === 'class') element.className = value;
    else if (key === 'text') element.textContent = value;
    else if (key.startsWith('on')) element.addEventListener(key.slice(2), value);
    else element.setAttribute(key, value);
  }
  for (const child of [].concat(children)) if (child) element.append(child);
  return element;
}

function download(name, content, type) {
  const blob = content instanceof Blob ? content : new Blob([content], { type });
  const link = el('a', { href: URL.createObjectURL(blob), download: name });
  document.body.append(link);
  link.click();
  setTimeout(() => { URL.revokeObjectURL(link.href); link.remove(); }, 1000);
}

// ---------------------------------------------------------------------------- приложение

const app = {
  language: 'latin',
  selected: null,
  hovered: null,
  explode: 0,
  opacity: 1,
  ikMode: false,
  collisionsOn: false,
  colliding: new Set(),
  systems: { ossa: true, cartilago: false, ligamentum: false, musculus: false },
  sources: { bp3d: true, za: true },
  fast: false,
  showStats: false,
  stats: { last: 0, lastNumber: -10, frames: [], cpu: 0, calls: 0, triangles: 0 },
  frameNumber: 0,
  regions: { cranium: true, 'columna vertebralis': true, thorax: true, 'membrum superius': true, 'membrum inferius': true },
  refreshers: [],
  dirty: true,
};

function boneName(bone) {
  return app.language === 'latin' ? bone.latin : bone.english;
}

// кость или мягкая структура по id (у мягких — «s.…»)
function item(id) {
  if (!id) return null;
  return id.startsWith('s.') ? app.soft.byId.get(id) : app.skeleton.byId.get(id);
}

// сетка кости или (для мягкой ткани) отдельная сетка структуры поверх объединённой
function meshOf(id) {
  return id.startsWith('s.') ? app.soft.overlay(id) : app.skeleton.meshes.get(id);
}

function softVisible(structure) {
  return app.systems[structure.system] && app.regions[structure.region] && app.sources[structure.layer] && app.explode === 0;
}

function start() {
  const { data, buffer, soft, softBuffer, za, zaBuffer } = decodeData();
  const skeleton = new Skeleton(data, buffer);
  app.skeleton = skeleton;
  app.soft = new SoftTissues(skeleton, [{ layer: 'bp3d', data: soft, buffer: softBuffer }, { layer: 'za', data: za, buffer: zaBuffer }]);
  app.hasZa = app.soft.structures.some((structure) => structure.layer === 'za');
  app.boneByPick = new Map(skeleton.bones.map((bone, index) => [index + 1, bone.id]));
  app.pickOfBone = new Map(skeleton.bones.map((bone, index) => [bone.id, index + 1]));
  skeleton.root.userData = { copyright: 'Bone meshes: BodyParts3D, © The Database Center for Life Science, CC BY 4.0. Joints: skeleton26, CC0.' };

  const viewport = document.getElementById('viewport');
  app.fast = recall('fast', false);
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  viewport.append(renderer.domElement);
  app.renderer = renderer;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x1d2126);
  app.scene = scene;
  const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 50);
  camera.position.set(0.0, 1.0, 3.6);
  app.camera = camera;
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0.88, 0);
  controls.enableDamping = true;
  controls.dampingFactor = 0.12;
  controls.addEventListener('change', () => { app.dirty = true; });
  app.orbit = controls;

  scene.add(new THREE.HemisphereLight(0xf3f0ea, 0x40444a, 1.6));
  const keyLight = new THREE.DirectionalLight(0xffffff, 2.0);
  keyLight.position.set(1.5, 3, 2.5);
  scene.add(keyLight);
  const fillLight = new THREE.DirectionalLight(0xdfe8ff, 0.8);
  fillLight.position.set(-2, 1.5, -2);
  scene.add(fillLight);
  const grid = new THREE.GridHelper(4, 40, 0x4a525c, 0x30363d);
  scene.add(grid);

  for (const [id, mesh] of skeleton.meshes) {
    mesh.material = new THREE.MeshStandardMaterial({ color: BONE_COLOR.clone(), roughness: 0.62, metalness: 0.0 });
  }
  scene.add(skeleton.root);
  scene.add(app.soft.group);

  // центры для разнесённого вида: по группам (череп — одна группа)
  app.explodeGroup = new Map();
  const groups = new Map();
  for (const bone of skeleton.bones) {
    const group = bone.region === 'cranium' ? 'cranium' : `${bone.side}|${bone.group}`;
    app.explodeGroup.set(bone.id, group);
    if (!groups.has(group)) groups.set(group, []);
    groups.get(group).push(bone.id);
  }
  app.groups = groups;
  app.centroidLocal = new Map(skeleton.bones.map((bone) => [bone.id,
    new THREE.Vector3(...bone.centroid).sub(new THREE.Vector3(...bone.pivot))]));

  app.axisHelpers = new THREE.Group();
  scene.add(app.axisHelpers);
  app.grid = grid;
  app.picker = new Picker(renderer, scene, camera);

  buildUI();
  skeleton.update();
  app.collisions = new Collisions(skeleton);
  bindPointer();
  window.addEventListener('resize', resize);
  resize();
  applyQuery();
  warnSoftwareRendering();
  animate();
  window.skeleton26 = { app, skeleton, soft: app.soft, setPose, select, applyChange, POSES, buildChain, solveIK, Vector3: THREE.Vector3 };
}

// мелкие настройки зрителя (браузер может их не сохранить — тогда по умолчанию)
function remember(key, value) {
  try { localStorage.setItem(`skeleton26.${key}`, JSON.stringify(value)); } catch (error) { /* нет хранилища */ }
}

function recall(key, fallback) {
  try { const value = localStorage.getItem(`skeleton26.${key}`); return value === null ? fallback : JSON.parse(value); } catch (error) { return fallback; }
}

function resize() {
  const viewport = document.getElementById('viewport');
  const width = viewport.clientWidth;
  const height = viewport.clientHeight;
  app.renderer.setPixelRatio(app.fast ? Math.min(window.devicePixelRatio, 1) * 0.75 : Math.min(window.devicePixelRatio, 2));
  app.renderer.setSize(width, height);
  app.camera.aspect = width / height;
  app.camera.updateProjectionMatrix();
  app.dirty = true;
}

function animate() {
  requestAnimationFrame(animate);
  app.frameNumber += 1;
  app.orbit.update();
  if (app.pendingHover) {		// наведение мыши — не чаще одного раза за кадр
    const event = app.pendingHover;
    app.pendingHover = null;
    app.hover(event);
  }
  if (app.dirty) {
    const begin = performance.now();
    app.renderer.render(app.scene, app.camera);
    app.dirty = false;
    if (app.showStats) {
      // при непрерывном вращении промежуток между кадрами — настоящее время кадра
      // кадр считается, если и предыдущий кадр рисовался (вращение без пауз), какой бы долгий он ни был
      const stats = app.stats;
      if (app.frameNumber - stats.lastNumber === 1) stats.frames.push(begin - stats.last);
      if (stats.frames.length > 30) stats.frames.shift();
      stats.cpu = performance.now() - begin;
      stats.last = begin;
      stats.lastNumber = app.frameNumber;
      stats.calls = app.renderer.info.render.calls;
      stats.triangles = app.renderer.info.render.triangles;
      showStats();
    }
  }
}

function showStats() {
  const line = document.getElementById('stats');
  if (!line) return;
  line.style.display = app.showStats ? 'block' : 'none';
  if (!app.showStats) return;
  const stats = app.stats;
  const frame = stats.frames.length ? stats.frames.reduce((sum, value) => sum + value, 0) / stats.frames.length : 0;
  line.textContent = `кадр ${frame ? frame.toFixed(1) : '—'} мс${frame ? ` (${(1000 / frame).toFixed(0)} к/с)` : ''} при вращении · ` +
    `подготовка ${stats.cpu.toFixed(1)} мс · вызовов ${stats.calls} · треугольников ${(stats.triangles / 1000).toFixed(0)} тыс. · ` +
    `пикселей ×${app.renderer.getPixelRatio().toFixed(2)} · ${gpuName()}`;
}

// браузер рисует без видеокарты (SwiftShader, llvmpipe …): каждый кадр считается на процессоре,
// страница будет медленной при любых сетках — сказать об этом сразу
function warnSoftwareRendering() {
  if (!/swiftshader|llvmpipe|softpipe|software|basic render/i.test(gpuName())) return;
  const close = el('button', { text: 'Закрыть', onclick: () => notice.remove() });
  const notice = el('div', { id: 'notice' }, [
    el('b', { text: 'Браузер рисует без видеокарты' }),
    el('div', { text: `Отрисовка идёт на процессоре (${gpuName()}), поэтому модель вращается медленно.` }),
    el('div', { text: 'Включите в настройках браузера «Использовать аппаратное ускорение (при наличии)» ' +
      '(адрес chrome://settings/system) и перезапустите браузер. Причину, по которой видеокарта не используется, ' +
      'Chrome показывает по адресу chrome://gpu, раздел «Problems Detected».' }),
    close,
  ]);
  document.getElementById('viewport').append(notice);
}

// чем рисует браузер: видеокарта (ANGLE …) или программная отрисовка (SwiftShader)
function gpuName() {
  if (app.gpu === undefined) {
    app.gpu = 'видеокарта не названа';
    try {
      const gl = app.renderer.getContext();
      const extension = gl.getExtension('WEBGL_debug_renderer_info');
      if (extension) app.gpu = gl.getParameter(extension.UNMASKED_RENDERER_WEBGL);
    } catch (error) { /* браузер не сообщает */ }
  }
  return app.gpu;
}

// ---------------------------------------------------------------------------- поза и вид

function applyChange({ refresh = true } = {}) {
  const skeleton = app.skeleton;
  skeleton.update();
  app.soft.invalidate();
  applyExplode();
  updateVisibility();
  if (app.collisionsOn) {
    const result = app.collisions.check();
    app.colliding = result.colliding;
    showCollisions(result.pairs);
  } else {
    app.colliding = new Set();
  }
  paint();
  drawAxes();
  if (refresh) for (const refresher of app.refreshers) refresher();
  app.dirty = true;
}

function applyExplode() {
  const skeleton = app.skeleton;
  const world = new Map();
  for (const bone of skeleton.bones) {
    const node = skeleton.nodes.get(bone.id);
    world.set(bone.id, app.centroidLocal.get(bone.id).clone().applyMatrix4(node.matrixWorld));
  }
  const inverse = new THREE.Quaternion();
  for (const [group, ids] of app.groups) {
    const center = new THREE.Vector3();
    for (const id of ids) center.add(world.get(id));
    center.divideScalar(ids.length);
    for (const id of ids) {
      const mesh = skeleton.meshes.get(id);
      if (app.explode === 0 || ids.length === 1) { mesh.position.set(0, 0, 0); continue; }
      const offset = world.get(id).clone().sub(center).multiplyScalar(app.explode * 1.2);
      skeleton.nodes.get(id).getWorldQuaternion(inverse);
      mesh.position.copy(offset.applyQuaternion(inverse.invert()));
    }
  }
}

function updateVisibility() {
  for (const bone of app.skeleton.bones) {
    app.skeleton.meshes.get(bone.id).visible = app.systems.ossa && app.regions[bone.region];
  }
  for (const group of app.soft.groups) {
    group.mesh.visible = app.systems[group.system] && app.regions[group.region] && app.sources[group.layer] && app.explode === 0;
  }
  // поверх объединённых сеток — только выбранная и подсвеченная мягкие структуры
  const marked = [app.selected, app.hovered].filter((id) => id && id.startsWith('s.') && softVisible(app.soft.byId.get(id)));
  app.soft.keepOverlays(marked);
  for (const id of marked) app.soft.overlay(id).visible = true;
}

function setTransparent(material, transparent) {
  if (material.transparent !== transparent) material.needsUpdate = true;
  material.transparent = transparent;
  material.opacity = transparent ? app.opacity : 1;
  material.depthWrite = !transparent;
}

function paint() {
  updateVisibility();
  for (const [id, mesh] of [...app.skeleton.meshes, ...app.soft.overlays]) {
    const material = mesh.material;
    const base = id.startsWith('s.') ? app.soft.baseColor(id) : BONE_COLOR;
    material.color.copy(app.colliding.has(id) ? COLLISION_COLOR : base);
    material.emissive.copy(id === app.selected ? SELECTED_EMISSIVE : id === app.hovered ? HOVER_EMISSIVE : new THREE.Color(0));
    setTransparent(material, app.opacity < 1 && id !== app.selected);
  }
  for (const group of app.soft.groups) setTransparent(group.mesh.material, app.opacity < 1);
}

function drawAxes() {
  const group = app.axisHelpers;
  group.clear();
  if (!app.selected || app.selected.startsWith('s.') || !document.getElementById('show-axes').checked) return;
  const skeleton = app.skeleton;
  const bone = skeleton.byId.get(app.selected);
  const node = skeleton.nodes.get(bone.id);
  const pivot = new THREE.Vector3().setFromMatrixPosition(node.matrixWorld);
  const parentRotation = new THREE.Quaternion();
  (bone.parent ? skeleton.nodes.get(bone.parent) : skeleton.root).getWorldQuaternion(parentRotation);
  const size = Math.min(0.07, Math.max(0.015, skeleton.meshes.get(bone.id).geometry.boundingSphere.radius * 1.4));
  const marker = new THREE.Mesh(new THREE.SphereGeometry(size * 0.05, 16, 12),
    new THREE.MeshBasicMaterial({ color: 0xffd23f, depthTest: false }));
  marker.position.copy(pivot);
  marker.renderOrder = 10;
  group.add(marker);
  bone.joint.dofs.forEach((dof, index) => {
    const axis = new THREE.Vector3(...dof.axis).applyQuaternion(parentRotation);
    const arrow = new THREE.ArrowHelper(axis, pivot, size, AXIS_COLORS[index % 3], size * 0.2, size * 0.1);
    arrow.traverse((part) => { if (part.material) { part.material.depthTest = false; part.renderOrder = 10; } });
    group.add(arrow);
  });
}

function setPose(pose) {
  app.skeleton.restore({ options: app.skeleton.options, ...pose });
  document.getElementById('opt-all').checked = app.skeleton.options.allCoordinates;
  document.getElementById('opt-rhythm').checked = app.skeleton.options.rhythm;
  applyChange();
}

function select(id, { focus = false } = {}) {
  app.selected = id;
  const chosen = item(id);
  if (chosen && chosen.system && !app.systems[chosen.system]) {		// показать скрытую систему
    app.systems[chosen.system] = true;
    const box = document.getElementById(`sys-${chosen.system}`);
    if (box) box.checked = true;
  }
  updateInfo();
  for (const item of document.querySelectorAll('.tree .bone')) item.classList.toggle('active', item.dataset.id === id);
  const active = document.querySelector(`.tree .bone[data-id="${id}"]`);
  if (active) {
    let parent = active.parentElement;
    while (parent && parent.tagName) {
      if (parent.tagName === 'DETAILS') parent.open = true;
      parent = parent.parentElement;
    }
    active.scrollIntoView({ block: 'nearest' });
  }
  if (focus && id) focusOn(id);
  applyChange({ refresh: false });
}

function focusOn(id) {
  const mesh = meshOf(id);
  let sphere;
  if (id.startsWith('s.')) {
    mesh.computeBoundingSphere();
    sphere = mesh.boundingSphere.clone();
  } else {
    sphere = mesh.geometry.boundingSphere.clone().applyMatrix4(mesh.matrixWorld);
  }
  const direction = app.camera.position.clone().sub(app.orbit.target).normalize();
  const distance = Math.max(0.3, sphere.radius * 5.5);
  app.orbit.target.copy(sphere.center);
  app.camera.position.copy(sphere.center).addScaledVector(direction, distance);
  app.dirty = true;
}

// ---------------------------------------------------------------------------- интерфейс

function slider({ label, min, max, step = 1, get, set, unit = '°', note }) {
  const input = el('input', { type: 'range', min, max, step });
  const output = el('span', { class: 'value' });
  const row = el('div', { class: 'slider' }, [
    el('div', { class: 'slider-label' }, [el('span', { text: label }), output]),
    input,
    note ? el('div', { class: 'note', text: note }) : null,
  ]);
  const refresh = () => {
    const value = get();
    input.value = value;
    output.textContent = `${unit === 'mm' ? (value * 1000).toFixed(1) : Number(value).toFixed(step < 1 ? 2 : 0)}${unit === 'mm' ? ' mm' : unit}`;
  };
  input.addEventListener('input', () => { set(Number(input.value)); applyChange(); });
  input.addEventListener('dblclick', () => { set(0); applyChange(); });
  refresh();
  app.refreshers.push(refresh);
  row.refresh = refresh;
  return row;
}

function controlSlider(controlId, label) {
  const skeleton = app.skeleton;
  const control = skeleton.controlById.get(controlId);
  const step = control.max - control.min <= 3 ? 0.05 : 1;
  return slider({
    label: label || control.label, min: control.min, max: control.max, step, unit: step < 1 ? '' : '°',
    get: () => skeleton.state.controls.get(controlId) || 0,
    set: (value) => skeleton.setControl(controlId, value),
  });
}

function dofSlider(boneId, dofId, label) {
  const skeleton = app.skeleton;
  const bone = skeleton.byId.get(boneId);
  const dof = bone.joint.dofs.find((item) => item.id === dofId);
  return slider({
    label: label || dof.label, min: dof.min, max: dof.max, step: dof.kind === 'translate' ? 0.0005 : 1,
    unit: dof.kind === 'translate' ? 'mm' : '°',
    get: () => skeleton.value(bone, dof),
    set: (value) => skeleton.setDof(boneId, dofId, value),
  });
}

function buildUI() {
  const skeleton = app.skeleton;
  const left = document.getElementById('left');
  const right = document.getElementById('right');

  // --- дерево костей и поиск
  const search = el('input', { type: 'search', placeholder: 'поиск: os, costa, femur…', class: 'search' });
  const tree = el('div', { class: 'tree' });
  const fillTree = () => {
    tree.innerHTML = '';
    const query = search.value.trim().toLowerCase();
    for (const [region, latin, russian] of REGIONS) {
      const regionBones = skeleton.bones.filter((bone) => bone.region === region &&
        (!query || bone.latin.toLowerCase().includes(query) || bone.english.toLowerCase().includes(query)));
      if (!regionBones.length) continue;
      const regionNode = el('details', query ? { open: '' } : {}, [el('summary', {}, [
        el('b', { text: latin }), el('span', { class: 'muted', text: ` ${russian} · ${regionBones.length}` })])]);
      const groupNames = [...new Set(regionBones.map((bone) => bone.group))];
      for (const group of groupNames) {
        const groupBones = regionBones.filter((bone) => bone.group === group)
          .sort((one, other) => boneName(one).localeCompare(boneName(other)));
        const groupNode = el('details', query ? { open: '' } : {}, [el('summary', { text: `${group} · ${groupBones.length}` })]);
        for (const bone of groupBones) {
          groupNode.append(el('div', {
            class: `bone${bone.id === app.selected ? ' active' : ''}`, 'data-id': bone.id, text: boneName(bone),
            onclick: () => select(bone.id, { focus: true }),
          }));
        }
        regionNode.append(groupNode);
      }
      tree.append(regionNode);
    }
    // мягкие ткани: система → область → структуры
    for (const [system, latin, russian] of SYSTEMS.slice(1)) {
      const systemItems = app.soft.structures.filter((structure) => structure.system === system &&
        (!query || structure.latin.toLowerCase().includes(query) || structure.english.toLowerCase().includes(query)));
      if (!systemItems.length) continue;
      const systemNode = el('details', query ? { open: '' } : {}, [el('summary', {}, [
        el('b', { text: latin }), el('span', { class: 'muted', text: ` ${russian} · ${systemItems.length}` })])]);
      for (const [region, regionLatin] of REGIONS) {
        const regionItems = systemItems.filter((structure) => structure.region === region)
          .sort((one, other) => boneName(one).localeCompare(boneName(other)));
        if (!regionItems.length) continue;
        const regionNode = el('details', query ? { open: '' } : {}, [el('summary', { text: `${regionLatin} · ${regionItems.length}` })]);
        for (const structure of regionItems) {
          const row = el('div', {
            class: `bone soft-${system}${structure.uid === app.selected ? ' active' : ''}`, 'data-id': structure.uid,
            text: boneName(structure), onclick: () => select(structure.uid, { focus: true }),
          });
          if (structure.layer === 'za') {
            row.title = SOURCES.za.credit;
            row.append(el('span', { class: 'source-mark', text: ' Z' }));
          }
          regionNode.append(row);
        }
        systemNode.append(regionNode);
      }
      tree.append(systemNode);
    }
  };
  search.addEventListener('input', fillTree);
  app.fillTree = fillTree;

  // --- слои: системы и области
  const layers = el('div', { class: 'layers' });
  for (const [system, latin, russian] of SYSTEMS) {
    const box = el('input', { type: 'checkbox', id: `sys-${system}` });
    box.checked = app.systems[system];
    box.addEventListener('change', () => { app.systems[system] = box.checked; applyChange({ refresh: false }); });
    layers.append(el('label', {}, [box, ` ${latin}`, el('span', { class: 'muted', text: ` ${russian}` })]));
  }
  if (app.hasZa) {
    layers.append(el('div', { class: 'note', text: 'Источник мягких тканей:' }));
    for (const [source, info] of Object.entries(SOURCES)) {
      const box = el('input', { type: 'checkbox', id: `src-${source}` });
      box.checked = app.sources[source];
      box.addEventListener('change', () => { app.sources[source] = box.checked; applyChange({ refresh: false }); });
      layers.append(el('label', { title: info.credit }, [box, ` ${info.label}`, el('span', { class: 'muted', text: ` ${info.license}` })]));
    }
  }
  layers.append(el('div', { class: 'note', text: 'Области:' }));
  for (const [region, latin] of REGIONS) {
    const box = el('input', { type: 'checkbox', checked: '' });
    box.addEventListener('change', () => { app.regions[region] = box.checked; applyChange({ refresh: false }); });
    layers.append(el('label', {}, [box, ` ${latin}`]));
  }
  const view = el('div', { class: 'section' }, [
    slider({ label: 'Прозрачность остальных костей', min: 0.1, max: 1, step: 0.05, unit: '',
      get: () => app.opacity, set: (value) => { app.opacity = value; } }),
    slider({ label: 'Разнесённый вид (только кости)', min: 0, max: 1, step: 0.02, unit: '',
      get: () => app.explode, set: (value) => { app.explode = value; } }),
  ]);
  const viewButtons = el('div', { class: 'buttons' }, [
    ['Спереди', [0, 0.95, 3.6]], ['Сбоку', [3.6, 0.95, 0]], ['Сзади', [0, 0.95, -3.6]], ['Сверху', [0, 4.2, 0.01]],
  ].map(([label, position]) => el('button', { text: label, onclick: () => {
    app.orbit.target.set(0, 0.88, 0);
    app.camera.position.set(...position);
    app.dirty = true;
  } })));

  left.append(
    el('div', { class: 'brand' }, [el('b', { text: 'skeleton26' }), el('span', { class: 'muted', text: ' · sceleton humanum' })]),
    search, tree,
    el('h3', { text: 'Systemata et regiones (слои)' }), layers,
    el('h3', { text: 'Visus (вид)' }), viewButtons, view,
  );
  fillTree();

  // --- правая панель
  const info = el('div', { id: 'info', class: 'section' });
  right.append(el('h3', { text: 'Os electum (выбранная кость)' }), info);

  const motus = el('div', { class: 'section' });
  const group = (title, rows, open = false) => el('details', open ? { open: '' } : {}, [el('summary', { text: title }), ...rows]);
  const spine = [];
  for (const region of ['caput', 'columna_cervicalis', 'columna_thoracica', 'columna_lumbalis']) {
    for (const dofName of ['flexio', 'inclinatio', 'rotatio']) spine.push(controlSlider(`${region}.${dofName}`));
  }
  motus.append(group('Columna vertebralis et caput', spine, true));
  motus.append(group('Thorax et mandibula', [controlSlider('thorax.respiratio'),
    dofSlider('mandible', 'depressio', 'mandibula: depressio'), dofSlider('mandible', 'laterotrusio', 'mandibula: motus lateralis')]));
  for (const side of ['right', 'left']) {
    const word = side === 'right' ? 'dextrum' : 'sinistrum';
    motus.append(group(`Membrum superius ${word}`, [
      dofSlider(`${side}_humerus`, 'flexio', 'humerus: flexio / extensio'),
      dofSlider(`${side}_humerus`, 'abductio', 'humerus: abductio / adductio'),
      dofSlider(`${side}_humerus`, 'rotatio', 'humerus: rotatio interna / externa'),
      dofSlider(`${side}_ulna`, 'flexio', 'cubitus: flexio / extensio'),
      dofSlider(`${side}_radius`, 'pronatio', 'antebrachium: pronatio (0 — supinatio)'),
      controlSlider(`${side}.carpus.flexio`, 'carpus: flexio / extensio'),
      controlSlider(`${side}.carpus.abductio`, 'carpus: abductio radialis / ulnaris'),
      controlSlider(`${side}.palma.cavum`, 'palma: cavum'),
    ]));
  }
  for (const side of ['right', 'left']) {
    const word = side === 'right' ? 'dextrum' : 'sinistrum';
    motus.append(group(`Membrum inferius ${word}`, [
      dofSlider(`${side}_femur`, 'flexio', 'coxa: flexio / extensio'),
      dofSlider(`${side}_femur`, 'abductio', 'coxa: abductio / adductio'),
      dofSlider(`${side}_femur`, 'rotatio', 'coxa: rotatio interna / externa'),
      dofSlider(`${side}_tibia`, 'flexio', 'genu: flexio / extensio'),
      dofSlider(`${side}_tibia`, 'rotatio', 'genu: rotatio (genu flexum)'),
      dofSlider(`${side}_talus`, 'dorsiflexio', 'articulatio talocruralis: dorsiflexio / plantarflexio'),
      controlSlider(`${side}.pes.inversio`, 'pes: inversio / eversio'),
      controlSlider(`${side}.pes.arcus`, 'pes: arcus'),
    ]));
  }
  right.append(el('h3', { text: 'Motus (движения)' }), motus);

  // --- позы
  const poseSelect = el('select', {}, POSES.map((pose) => el('option', { value: pose.id, text: pose.label })));
  const fileInput = el('input', { type: 'file', accept: '.json,application/json', style: 'display:none' });
  fileInput.addEventListener('change', async () => {
    const file = fileInput.files[0];
    if (!file) return;
    try {
      const pose = JSON.parse(await file.text());
      if (pose.format !== 'skeleton26-pose') throw new Error('не поза skeleton26');
      setPose(pose);
      status(`Поза загружена: ${file.name}`);
    } catch (error) {
      status(`Не удалось загрузить позу: ${error.message}`);
    }
    fileInput.value = '';
  });
  const poses = el('div', { class: 'section' }, [
    el('div', { class: 'row' }, [poseSelect, el('button', { text: 'Применить', onclick: () => {
      const pose = POSES.find((item) => item.id === poseSelect.value).build();
      setPose(pose);
    } })]),
    el('div', { class: 'buttons' }, [
      el('button', { text: 'Зеркально', onclick: () => { app.skeleton.mirror(); applyChange(); } }),
      el('button', { text: 'Сброс', onclick: () => setPose({}) }),
      el('button', { text: 'Сохранить позу', onclick: () =>
        download('skeleton26_pose.json', JSON.stringify(app.skeleton.snapshot(), null, 1), 'application/json') }),
      el('button', { text: 'Загрузить позу', onclick: () => fileInput.click() }),
    ]),
    fileInput,
  ]);
  right.append(el('h3', { text: 'Positurae (позы)' }), poses);

  // --- режимы
  const option = (id, label, checked, onchange, title) => {
    const box = el('input', { type: 'checkbox', id });
    box.checked = checked;
    box.addEventListener('change', () => onchange(box.checked));
    return el('label', { class: 'option', title: title || '' }, [box, ` ${label}`]);
  };
  const options = el('div', { class: 'section options' }, [
    option('opt-ik', 'Перетаскивать кости (обратная кинематика)', false, (value) => { app.ikMode = value; },
      'Тяните кость мышью: суставы до плеча или бедра подстроятся в своих пределах'),
    option('opt-all', 'Все координаты (связи отключены)', false, (value) => { app.skeleton.setAllCoordinates(value); updateInfo(); applyChange(); },
      'Каждую кость запястья, предплюсны и позвоночника можно двигать отдельно'),
    option('opt-rhythm', 'Ритм лопатки (2:1)', true, (value) => { app.skeleton.options.rhythm = value; applyChange(); }),
    option('opt-collide', 'Показывать пересечения костей', false, (value) => { app.collisionsOn = value; applyChange(); }),
    option('show-axes', 'Оси сустава выбранной кости', true, () => applyChange({ refresh: false })),
    option('opt-english', 'English names', false, (value) => { app.language = value ? 'english' : 'latin'; app.fillTree(); updateInfo(); }),
    option('opt-fast', 'Экономная отрисовка (меньше пикселей)', app.fast, (value) => { app.fast = value; remember('fast', value); resize(); },
      'Рисовать в пониженном разрешении: быстрее на слабой видеокарте, края грубее'),
    option('opt-stats', 'Показывать время кадра', false, (value) => { app.showStats = value; showStats(); },
      'Время кадра при вращении, вызовы отрисовки и треугольники — для сравнения на разных компьютерах'),
  ]);
  right.append(el('h3', { text: 'Optiones (режимы)' }), options);

  // --- вывод
  const exports = el('div', { class: 'buttons' }, [
    el('button', { text: 'Снимок PNG', onclick: () => {
      app.renderer.render(app.scene, app.camera);
      app.renderer.domElement.toBlob((blob) => download('skeleton26.png', blob));
    } }),
    el('button', { text: 'Поза в glTF (.glb)', onclick: () => {
      // мягкие ткани — по одной сетке на структуру, с названием и источником
      const visibleSoft = app.soft.structures.filter(softVisible).map((structure) => app.soft.meshOf(structure));
      const release = () => visibleSoft.forEach((mesh) => { mesh.geometry.dispose(); mesh.material.dispose(); });
      new GLTFExporter().parse([app.skeleton.root, ...visibleSoft], (result) => {
        release();
        download('skeleton26_pose.glb', new Blob([result], { type: 'model/gltf-binary' }));
      }, (error) => { release(); status(`glTF: ${error.message}`); }, { binary: true });
    } }),
    el('button', { text: 'Поза в BVH', onclick: () => download('skeleton26_pose.bvh', exportBVH(app.skeleton), 'text/plain') }),
  ]);
  right.append(el('h3', { text: 'Exportatio (вывод)' }), exports,
    el('p', { class: 'muted small', text: 'Сетки костей и слой мягких тканей BodyParts3D: © The Database Center for Life Science, CC BY 4.0. ' +
      (app.hasZa ? 'Слой мягких тканей Z-Anatomy (отмечен «Z»): Z-Anatomy, CC BY-SA 4.0; при распространении этих сеток — та же лицензия. ' : '') +
      'Суставы и программа: skeleton26, CC0. Three.js — MIT.' }));
  updateInfo();
}

function updateInfo() {
  const info = document.getElementById('info');
  if (!info) return;
  info.innerHTML = '';
  app.refreshers = app.refreshers.filter((refresher) => !refresher.info);
  const skeleton = app.skeleton;
  if (!app.selected) {
    info.append(el('p', { class: 'muted', text: 'Щёлкните кость на рисунке или в списке слева.' }));
    return;
  }
  if (app.selected.startsWith('s.')) {
    const structure = app.soft.byId.get(app.selected);
    const systemLabel = SYSTEMS.find(([id]) => id === structure.system);
    const softLink = (id) => el('a', { href: '#', text: boneName(skeleton.byId.get(id)), onclick: (event) => { event.preventDefault(); select(id, { focus: true }); } });
    info.append(
      el('div', { class: 'bone-title', text: boneName(structure) }),
      el('div', { class: 'muted', text: app.language === 'latin' ? structure.english : structure.latin }),
      el('div', { class: 'meta', text: `${systemLabel[1]} · ${structure.region}` + (structure.fma ? ` · ${structure.fma}` : '') }),
      el('div', { class: 'meta', text: structure.release === 'hra'
        ? 'Сетка: Human Reference Atlas (Visible Human Male), перенесена на кости skeleton26, CC BY 4.0'
        : `Сетка: ${SOURCES[structure.layer].label}${structure.release === '3.0' ? ' 3.0 (перенесена на скелет 4.0)' : ''}, ${SOURCES[structure.layer].license}` }),
    );
    const list = el('div', { class: 'small' }, ['Привязана к костям: ']);
    structure.attached.forEach((id, index) => { if (index) list.append(', '); list.append(softLink(id)); });
    info.append(list, el('div', { class: 'note', text: 'Ближайшие кости, за которыми следует сетка при движении; это не начало и прикрепление мышцы.' }),
      el('div', { class: 'buttons' }, [
        el('button', { text: 'Показать', onclick: () => focusOn(structure.uid) }),
        el('button', { text: 'Снять выбор', onclick: () => select(null) }),
      ]));
    return;
  }
  const bone = skeleton.byId.get(app.selected);
  const other = app.language === 'latin' ? bone.english : bone.latin;
  const parent = bone.parent ? skeleton.byId.get(bone.parent) : null;
  const children = skeleton.bones.filter((item) => item.parent === bone.id);
  const link = (item) => el('a', { href: '#', text: boneName(item), onclick: (event) => { event.preventDefault(); select(item.id, { focus: true }); } });
  info.append(
    el('div', { class: 'bone-title', text: boneName(bone) }),
    el('div', { class: 'muted', text: other }),
    el('div', { class: 'meta', text: `${bone.region} · ${bone.group}${bone.bone !== bone.latin ? ` · pars: ${bone.bone}` : ''} · ${bone.fma}` }),
    el('div', { class: 'joint', text: bone.joint.latin }),
  );
  if (parent) info.append(el('div', { class: 'small' }, ['cum: ', link(parent)]));
  if (children.length) {
    const list = el('div', { class: 'small' }, ['distaliter: ']);
    children.forEach((child, index) => { if (index) list.append(', '); list.append(link(child)); });
    info.append(list);
  }
  const seenControls = new Set();
  const rows = [];
  for (const dof of bone.joint.dofs) {
    if (dof.follow) {
      const target = skeleton.byId.get(dof.follow.bone);
      rows.push(el('div', { class: 'note', text: `${dof.label}: следует за «${target.joint.latin}» (× ${dof.follow.share})` }));
    } else if (dof.control && !skeleton.options.allCoordinates) {
      if (!seenControls.has(dof.control)) {
        seenControls.add(dof.control);
        const row = controlSlider(dof.control);
        rows.push(row);
        rows.push(el('div', { class: 'note', text: `связь: доля этой кости ${dof.share}; «Все координаты» — двигать отдельно` }));
      }
    } else {
      rows.push(dofSlider(bone.id, dof.id));
    }
  }
  if (!bone.joint.dofs.length) rows.push(el('div', { class: 'note', text: 'Неподвижна относительно соседней кости.' }));
  for (const row of rows) {
    if (row.refresh) row.refresh.info = true;		// slider() уже добавил обновление в список
    info.append(row);
  }
  info.append(el('div', { class: 'buttons' }, [
    el('button', { text: 'Показать', onclick: () => focusOn(bone.id) }),
    el('button', { text: 'Снять выбор', onclick: () => select(null) }),
  ]));
}

function status(text) {
  document.getElementById('status').textContent = text;
}

function showCollisions(pairs) {
  if (!app.collisionsOn) return;
  if (!pairs.length) { status('Пересечений нет.'); return; }
  const names = pairs.slice(0, 4).map(([one, other, depth]) =>
    `${boneName(item(one))} — ${boneName(item(other))} (${(depth * 1000).toFixed(0)} мм)`);
  status(`Пересечения: ${pairs.length}. ${names.join('; ')}${pairs.length > 4 ? '…' : ''}`);
}

// ---------------------------------------------------------------------------- мышь

function bindPointer() {
  const canvas = app.renderer.domElement;
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const tooltip = document.getElementById('tooltip');
  let down = null;
  let drag = null;
  const setRay = (event) => {
    const rect = canvas.getBoundingClientRect();
    pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(pointer, app.camera);
  };
  // id кости или мягкой структуры под курсором (буфер номеров, pick.js)
  const pickId = (event) => {
    const bones = app.skeleton.bones.filter((bone) => app.skeleton.meshes.get(bone.id).visible)
      .map((bone) => [bone.id, app.skeleton.meshes.get(bone.id), app.pickOfBone.get(bone.id)]);
    const groups = app.soft.groups.filter((group) => group.mesh.visible).map((group) => group.mesh);
    const hidden = [app.grid, app.axisHelpers, ...app.soft.overlays.values()];
    const number = app.picker.pick(event.clientX, event.clientY, bones, groups, hidden);
    if (!number) return null;
    if (app.boneByPick.has(number)) return app.boneByPick.get(number);
    const structure = app.soft.byPick.get(number);
    return structure ? structure.uid : null;
  };
  // точка попадания — лучом по одной найденной сетке
  const hitPoint = (event, id) => {
    setRay(event);
    const mesh = meshOf(id);
    mesh.updateMatrixWorld();
    const hit = raycaster.intersectObject(mesh, false)[0];
    return hit ? hit.point : null;
  };
  app.hover = (event) => {
    const id = pickId(event);
    if (id !== app.hovered) {
      app.hovered = id;
      paint();
      app.dirty = true;
    }
    if (id) {
      tooltip.textContent = boneName(item(id));
      tooltip.style.left = `${event.clientX + 14}px`;
      tooltip.style.top = `${event.clientY + 10}px`;
      tooltip.style.display = 'block';
    } else {
      tooltip.style.display = 'none';
    }
  };
  canvas.addEventListener('pointerdown', (event) => {
    down = { x: event.clientX, y: event.clientY };
    if (!app.ikMode || event.button !== 0) return;
    const picked = pickId(event);
    if (!picked) return;
    const point = hitPoint(event, picked);
    if (!point) return;
    let id = picked;
    if (id.startsWith('s.')) id = app.soft.byId.get(id).attached[0];		// мягкая ткань — тянуть её кость
    const chain = buildChain(app.skeleton, id);
    if (!chain.length) { status('У этой кости нет подвижных суставов для перетаскивания.'); return; }
    app.orbit.enabled = false;
    const node = app.skeleton.nodes.get(id);
    drag = {
      id, chain,
      local: node.worldToLocal(point.clone()),
      plane: new THREE.Plane().setFromNormalAndCoplanarPoint(app.camera.getWorldDirection(new THREE.Vector3()), point),
    };
    select(id);
    status(`Перетаскивание: ${chain.length} степеней свободы, до «${chain[chain.length - 1].bone.joint.latin}».`);
  });
  canvas.addEventListener('pointermove', (event) => {
    if (drag) {
      setRay(event);
      const target = raycaster.ray.intersectPlane(drag.plane, new THREE.Vector3());
      if (target) {
        solveIK(app.skeleton, drag.chain, drag.id, drag.local, target);
        applyChange();
      }
      return;
    }
    if (event.buttons) return;
    app.pendingHover = { clientX: event.clientX, clientY: event.clientY };
  });
  canvas.addEventListener('pointerleave', () => { tooltip.style.display = 'none'; app.pendingHover = null; });
  canvas.addEventListener('pointerup', (event) => {
    if (drag) {
      drag = null;
      app.orbit.enabled = true;
      return;
    }
    if (down && Math.hypot(event.clientX - down.x, event.clientY - down.y) < 4 && event.button === 0) {
      select(pickId(event));
    }
    down = null;
  });
}

// ---------------------------------------------------------------------------- адресная строка
// ?pose=pugnus&select=left_femur&view=side&explode=0.5&collide=1 — для проверки и ссылок

function applyQuery() {
  const query = new URLSearchParams(location.search);
  if (query.get('pose')) {
    const pose = POSES.find((item) => item.id === query.get('pose'));
    if (pose) setPose(pose.build());
  }
  if (query.get('explode')) app.explode = Number(query.get('explode'));
  if (query.get('collide') === '1') { app.collisionsOn = true; document.getElementById('opt-collide').checked = true; }
  for (const system of (query.get('systems') || '').split(',').filter(Boolean)) {
    if (system in app.systems) { app.systems[system] = true; const box = document.getElementById(`sys-${system}`); if (box) box.checked = true; }
  }
  if (query.get('sources')) {		// только перечисленные источники мягких тканей: sources=za
    const wanted = query.get('sources').split(',');
    for (const source of Object.keys(app.sources)) {
      app.sources[source] = wanted.includes(source);
      const box = document.getElementById(`src-${source}`);
      if (box) box.checked = app.sources[source];
    }
  }
  if (query.get('fast') === '1') { app.fast = true; document.getElementById('opt-fast').checked = true; resize(); }
  if (query.get('stats') === '1') { app.showStats = true; document.getElementById('opt-stats').checked = true; showStats(); }
  if (query.get('english') === '1') { app.language = 'english'; document.getElementById('opt-english').checked = true; app.fillTree(); }
  const views = { front: [0, 0.95, 3.6], side: [3.6, 0.95, 0], back: [0, 0.95, -3.6], top: [0, 4.2, 0.01] };
  if (views[query.get('view')]) app.camera.position.set(...views[query.get('view')]);
  if (query.get('select')) select(query.get('select'), { focus: query.get('focus') === '1' });
  applyChange();
}

start();
