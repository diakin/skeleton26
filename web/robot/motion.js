// skeleton26: движения расширенной схемы робота (CC0 1.0 или MIT).
// Данные — window.ROBOT_MOTION (tools/robot_motion.py): звенья по кадрам, моменты, реакция опоры.
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

const DATA = window.ROBOT_MOTION;
const ROWS = [
  ['Бедро: сгибание', 'hip_pitch'], ['Бедро: отведение', 'hip_roll'], ['Бедро: поворот', 'hip_yaw'],
  ['Колено', 'knee_pitch'], ['Голеностоп', 'ankle_pitch'], ['Стопа: супинация', 'ankle_roll'], ['Пальцы стопы', 'toe_pitch'],
  ['Корпус: наклон', 'waist_pitch', true], ['Корпус: вбок', 'waist_roll', true], ['Корпус: поворот', 'waist_yaw', true],
  ['Шея: наклон', 'neck_pitch', true], ['Шея: поворот', 'neck_yaw', true],
  ['Плечо: сгибание', 'shoulder_pitch'], ['Плечо: отведение', 'shoulder_roll'], ['Плечо: поворот', 'shoulder_yaw'],
  ['Локоть', 'elbow_pitch'], ['Пронация', 'forearm_roll'], ['Кисть', 'wrist_pitch'], ['Хват', 'hand_grip'],
];
const SMALL = new Set([6, 7, 10, 11, 16, 17, 18, 21, 22]);
const ARM = new Set([12, 13, 14, 15, 24, 25]);
const IDLE = new THREE.Color('#8a8f96');
const ACTIVE = new THREE.Color('#d9542f');
const FLOOR_EFFORT = 50;  // Н·м: опорное значение, если требование к приводу не определено

const viewport = document.getElementById('viewport');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
viewport.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color('#1d2126');
const camera = new THREE.PerspectiveCamera(35, 1, 0.05, 200);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight('#dfe7ef', '#3a3328', 1.2));
const sun = new THREE.DirectionalLight('#ffffff', 1.6);
sun.position.set(2, 4, 3);
scene.add(sun);
const floor = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.MeshStandardMaterial({ color: '#2b3036', roughness: 1 }));
floor.rotation.x = -Math.PI / 2;
floor.position.y = -0.001;
scene.add(floor);
const grid = new THREE.GridHelper(40, 80, '#4a525c', '#363c44');
scene.add(grid);

const boneMaterial = new THREE.MeshStandardMaterial({ color: '#e6dfcf', roughness: 0.65 });
const ribMaterial = new THREE.MeshStandardMaterial({ color: '#e6dfcf', roughness: 0.7, transparent: true, opacity: 0.35, depthWrite: false });
const tendonMaterial = new THREE.LineBasicMaterial({ color: '#7fa6c9' });
const pulleyMaterial = new THREE.MeshStandardMaterial({ color: '#7fa6c9', roughness: 0.4 });
const groundMaterial = new THREE.MeshStandardMaterial({ color: '#4f8fd8' });

// --- кости: группа на звено, примитивы в системе звена (оси skeleton26)
const bonesRoot = new THREE.Group();
scene.add(bonesRoot);
const linkGroups = {};
const linkIndex = {};
DATA.links.forEach((name, index) => { linkIndex[name] = index; });
function capsule(start, end, radius, material) {
  const a = new THREE.Vector3(...start), b = new THREE.Vector3(...end);
  const length = a.distanceTo(b);
  const mesh = new THREE.Mesh(new THREE.CapsuleGeometry(radius, Math.max(length, 1e-4), 4, 10), material);
  mesh.position.copy(a).add(b).multiplyScalar(0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize());
  return mesh;
}
for (const name of DATA.links) {
  const group = new THREE.Group();
  for (const item of DATA.visuals[name] || []) {
    let mesh;
    if (item.type === 'capsule') mesh = capsule(item.a, item.b, item.radius, boneMaterial);
    else if (item.type === 'sphere') {
      mesh = new THREE.Mesh(new THREE.SphereGeometry(item.radius, 16, 12), boneMaterial);
      mesh.position.set(...item.center);
    } else if (item.type === 'ellipsoid') {
      mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16), name === 'torso' ? ribMaterial : boneMaterial);
      mesh.scale.set(...item.size);
      mesh.position.set(...item.center);
    } else {
      mesh = new THREE.Mesh(new THREE.BoxGeometry(...item.size), boneMaterial);
      mesh.position.set(...item.center);
    }
    group.add(mesh);
  }
  linkGroups[name] = group;
  bonesRoot.add(group);
}

// --- приводы
const actuatorRoot = new THREE.Group();
const tendonRoot = new THREE.Group();
const groundRoot = new THREE.Group();
scene.add(actuatorRoot, tendonRoot, groundRoot);
const jointIndex = {};
DATA.joints.forEach((name, index) => { jointIndex[name] = index; });
const actuators = DATA.actuators.map((item) => {
  const radius = SMALL.has(item.number) ? 0.008 : (ARM.has(item.number) ? 0.012 : 0.016);
  const material = new THREE.MeshStandardMaterial({ color: IDLE.clone(), roughness: 0.5 });
  const body = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, 1, 12), material);
  actuatorRoot.add(body);
  const count = item.points.length - 1;  // от конца корпуса до места крепления
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(count * 3), 3));
  const line = new THREE.Line(geometry, tendonMaterial);
  line.frustumCulled = false;
  tendonRoot.add(line);
  const pulleys = item.points.slice(2, -1).map(() => {
    const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.008, 10, 8), pulleyMaterial);
    tendonRoot.add(mesh);
    return mesh;
  });
  return { item, body, material, line, pulleys, joint: jointIndex[item.joint], effort: item.effort || FLOOR_EFFORT };
});
const rotaries = DATA.rotaries.map((item) => {
  const material = new THREE.MeshStandardMaterial({ color: IDLE.clone(), roughness: 0.5 });
  const mesh = new THREE.Mesh(new THREE.CylinderGeometry(item.radius, item.radius, 0.03, 18), material);
  mesh.position.set(...item.point);
  linkGroups[item.link].add(mesh);
  return { item, mesh, material, joint: jointIndex[item.joint], effort: item.effort || FLOOR_EFFORT };
});
const arrows = {
  left: new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), new THREE.Vector3(), 1, '#4f8fd8', 0.06, 0.035),
  right: new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), new THREE.Vector3(), 1, '#4f8fd8', 0.06, 0.035),
};
const copMarks = {
  left: new THREE.Mesh(new THREE.SphereGeometry(0.012, 12, 8), groundMaterial),
  right: new THREE.Mesh(new THREE.SphereGeometry(0.012, 12, 8), groundMaterial),
};
for (const side of ['left', 'right']) groundRoot.add(arrows[side], copMarks[side]);

// --- состояние
let motion = DATA.motions[0];
let time = 0;
let playing = true;
let speed = 0.5;
const select = document.getElementById('motion');
DATA.motions.forEach((item, index) => {
  const option = document.createElement('option');
  option.value = index;
  option.textContent = item.title;
  select.appendChild(option);
});
select.addEventListener('change', () => { motion = DATA.motions[+select.value]; time = 0; describe(); setView(currentView); });

const temp = { position: new THREE.Vector3(), next: new THREE.Vector3(), quaternion: new THREE.Quaternion(), other: new THREE.Quaternion() };
function sample(phase) {
  const count = motion.frames.length;
  const position = phase * count;
  const first = Math.floor(position) % count;
  const second = (first + 1) % count;
  return { first, second, share: position - Math.floor(position), wrap: second === 0 ? motion.advance : 0 };
}
function lerp(first, second, share) { return first + (second - first) * share; }

const worldPoint = new THREE.Vector3();
function pointOf(link, local, target) {
  return target.set(...local).applyMatrix4(linkGroups[link].matrixWorld);
}

function applyFrame() {
  const cycle = motion.cycle;
  const loops = Math.floor(time / cycle);
  const phase = time / cycle - loops;
  const { first, second, share, wrap } = sample(phase);
  const frameA = motion.frames[first], frameB = motion.frames[second];
  const shift = loops * motion.advance;
  for (const name of DATA.links) {
    const a = frameA.links[linkIndex[name]], b = frameB.links[linkIndex[name]];
    const group = linkGroups[name];
    temp.position.set(a[0], a[1], a[2] + shift);
    temp.next.set(b[0], b[1], b[2] + shift + wrap);
    group.position.copy(temp.position).lerp(temp.next, share);
    temp.quaternion.set(a[3], a[4], a[5], a[6]);
    temp.other.set(b[3], b[4], b[5], b[6]);
    group.quaternion.copy(temp.quaternion).slerp(temp.other, share);
    group.updateMatrixWorld(true);
  }
  const torques = DATA.joints.map((_, index) => lerp(frameA.torques[index], frameB.torques[index], share));
  // линейные приводы
  const start = new THREE.Vector3(), end = new THREE.Vector3();
  for (const actuator of actuators) {
    const points = actuator.item.points;
    pointOf(points[0][0], points[0][1], start);
    pointOf(points[1][0], points[1][1], end);
    const length = start.distanceTo(end);
    actuator.body.position.copy(start).add(end).multiplyScalar(0.5);
    actuator.body.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), end.clone().sub(start).normalize());
    actuator.body.scale.set(1, Math.max(length, 1e-4), 1);
    const array = actuator.line.geometry.attributes.position.array;
    for (let index = 1; index < points.length; index++) {
      pointOf(points[index][0], points[index][1], worldPoint);
      array.set([worldPoint.x, worldPoint.y, worldPoint.z], (index - 1) * 3);
      if (index >= 2 && index < points.length - 1) actuator.pulleys[index - 2].position.copy(worldPoint);
    }
    actuator.line.geometry.attributes.position.needsUpdate = true;
    const load = Math.max(0, actuator.item.sign * torques[actuator.joint]) / actuator.effort;
    actuator.material.color.copy(IDLE).lerp(ACTIVE, Math.min(1, load * 1.6 + (load > 0.02 ? 0.25 : 0)));
  }
  for (const rotary of rotaries) {
    const load = Math.abs(torques[rotary.joint]) / rotary.effort;
    rotary.material.color.copy(IDLE).lerp(ACTIVE, Math.min(1, load * 1.6 + (load > 0.02 ? 0.25 : 0)));
  }
  // реакция опоры
  for (const side of ['left', 'right']) {
    const a = frameA.ground[side], b = frameB.ground[side];
    const ground = a || b;
    arrows[side].visible = copMarks[side].visible = !!ground;
    if (!ground) continue;
    const weightA = a ? 1 : 0, weightB = b ? 1 : 0;
    const force = new THREE.Vector3(...(a ? a.force : b.force)).multiplyScalar(weightA ? 1 - share : 0)
      .add(new THREE.Vector3(...(b ? b.force : a.force)).multiplyScalar(weightB ? share : 0));
    const cop = new THREE.Vector3(...(a ? a.cop : b.cop)).lerp(new THREE.Vector3(...(b ? b.cop : a.cop)), share);
    cop.z += shift + (b && share > 0.5 ? wrap : 0);
    copMarks[side].position.copy(cop);
    const size = force.length();
    arrows[side].position.copy(cop);
    arrows[side].setDirection(force.clone().normalize());
    arrows[side].setLength(Math.max(size / 1400, 0.07), 0.06, 0.035);
  }
  updatePanel(torques, phase, frameA.phase);
  return phase;
}

// --- панель моментов
const table = document.getElementById('torques');
const cells = [];
table.innerHTML = '<tr><td class="name"></td><td class="num muted">лев.</td><td class="cell"></td><td class="num muted">пр.</td><td class="cell"></td></tr>';
for (const [label, joint, center] of ROWS) {
  const row = document.createElement('tr');
  const names = center ? [joint] : [`left_${joint}`, `right_${joint}`];
  if (!names.every((name) => name in jointIndex)) continue;
  row.innerHTML = `<td class="name">${label}</td>` + (center
    ? '<td class="num"></td><td colspan="3"><div class="bar"><div class="mid"></div><div class="fill"></div></div></td>'
    : '<td class="num"></td><td class="cell"><div class="bar"><div class="mid"></div><div class="fill"></div></div></td><td class="num"></td><td class="cell"><div class="bar"><div class="mid"></div><div class="fill"></div></div></td>');
  table.appendChild(row);
  const numbers = row.querySelectorAll('.num');
  const fills = row.querySelectorAll('.fill');
  names.forEach((name, index) => {
    cells.push({ index: jointIndex[name], number: numbers[index], fill: fills[index], effort: effortOf(name) });
  });
}
function effortOf(name) {
  const value = DATA.effort[jointIndex[name]];
  return value > 0 ? value : FLOOR_EFFORT;
}
function updatePanel(torques, phase, phaseText) {
  for (const cell of cells) {
    const value = torques[cell.index];
    cell.number.textContent = value.toFixed(0);
    const share = Math.max(-1, Math.min(1, value / cell.effort));
    cell.fill.style.left = share >= 0 ? '50%' : `${50 + share * 50}%`;
    cell.fill.style.width = `${Math.abs(share) * 50}%`;
    cell.fill.style.background = Math.abs(share) > 0.75 ? '#e0452a' : '#d98a3a';
  }
  document.getElementById('phaseValue').textContent = `${Math.round(phase * 100)} %`;
  document.getElementById('phase').textContent = `${motion.title} · ${Math.round(phase * 100)} % цикла · ${phaseText}`;
  if (!scrubbing) document.getElementById('scrub').value = phase;
  drawChart(phase);
}

// --- график
const chart = document.getElementById('chart');
const context = chart.getContext('2d');
const SERIES = [
  ['right_hip_pitch', '#e8a33a', 'бедро'], ['right_knee_pitch', '#6fc28b', 'колено'],
  ['right_ankle_pitch', '#d9542f', 'голеностоп'],
];
function drawChart(phase) {
  const width = chart.clientWidth, height = chart.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  if (chart.width !== Math.round(width * ratio)) { chart.width = Math.round(width * ratio); chart.height = Math.round(height * ratio); }
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  const left = 46, right = width - 46, top = 18, bottom = height - 22;
  const frames = motion.frames;
  let limit = 50;
  for (const [name] of SERIES) for (const frame of frames) limit = Math.max(limit, Math.abs(frame.torques[jointIndex[name]]));
  limit = Math.ceil(limit / 50) * 50;
  const x = (share) => left + share * (right - left);
  const y = (value) => (top + bottom) / 2 - value / limit * (bottom - top) / 2;
  context.font = '11px system-ui, Arial';
  context.strokeStyle = '#3a414a';
  context.fillStyle = '#9aa3ad';
  context.lineWidth = 1;
  for (const value of [-limit, -limit / 2, 0, limit / 2, limit]) {
    context.beginPath(); context.moveTo(left, y(value)); context.lineTo(right, y(value)); context.stroke();
    context.fillText(String(value), 6, y(value) + 4);
  }
  context.fillText('Н·м, правая нога', left, 12);
  // вес на стопах: опора правой — подложка
  context.fillStyle = '#2b3d52';
  frames.forEach((frame, index) => {
    if (frame.ground.right) context.fillRect(x(index / frames.length), bottom + 6, (right - left) / frames.length + 0.5, 5);
  });
  context.fillStyle = '#9aa3ad';
  context.fillText('опора правой', x(0.02), height - 2);
  // вертикальная реакция (вес тела)
  const weight = DATA.mass * 9.81;
  let peakWeight = 1.5;
  for (const frame of frames) {
    const total = ['left', 'right'].reduce((sum, side) => sum + (frame.ground[side] ? frame.ground[side].force[1] : 0), 0) / weight;
    peakWeight = Math.max(peakWeight, Math.ceil(total * 2) / 2);
  }
  const yWeight = (value) => bottom - value / peakWeight * (bottom - top);
  context.strokeStyle = '#4f8fd8';
  context.setLineDash([4, 3]);
  context.beginPath();
  frames.forEach((frame, index) => {
    const total = ['left', 'right'].reduce((sum, side) => sum + (frame.ground[side] ? frame.ground[side].force[1] : 0), 0) / weight;
    const px = x(index / frames.length), py = yWeight(total);
    if (index === 0) context.moveTo(px, py); else context.lineTo(px, py);
  });
  context.stroke();
  context.setLineDash([]);
  context.fillStyle = '#4f8fd8';
  context.fillText('реакция, вес тела', right - 96, 12);
  for (let value = 0.5; value <= peakWeight + 1e-6; value += peakWeight > 2 ? 1 : 0.5) {
    context.fillText(value.toFixed(1).replace('.', ','), right + 6, yWeight(value) + 4);
  }
  for (const [name, color, label] of SERIES) {
    context.strokeStyle = color;
    context.lineWidth = 1.6;
    context.beginPath();
    frames.forEach((frame, index) => {
      const px = x(index / frames.length), py = y(frame.torques[jointIndex[name]]);
      if (index === 0) context.moveTo(px, py); else context.lineTo(px, py);
    });
    context.stroke();
  }
  let legend = left + 120;
  for (const [, color, label] of SERIES) {
    context.fillStyle = color;
    context.fillRect(legend, 5, 10, 8);
    context.fillStyle = '#cfd6de';
    context.fillText(label, legend + 14, 13);
    legend += context.measureText(label).width + 30;
  }
  context.strokeStyle = '#ffffff';
  context.beginPath(); context.moveTo(x(phase), top); context.lineTo(x(phase), bottom); context.stroke();
}

// --- сводка и описание
function describe() {
  document.getElementById('motionNote').textContent = motion.note || '';
  document.getElementById('method').innerHTML = (motion.method || []).map((line) => `<p>${line}</p>`).join('');
  const check = motion.check;
  const lines = [];
  const ru = (value, digits) => value.toFixed(digits).replace('.', ',');
  lines.push(['Масса', `${ru(DATA.mass, 1)} кг`]);
  lines.push(['Цикл (двойной шаг)', `${ru(motion.cycle, 2)} с, ${ru(motion.advance, 2)} м`]);
  lines.push(['Вертикальная реакция', `${ru(check.verticalForceBW[0], 2)}–${ru(check.verticalForceBW[1], 2)} веса`]);
  lines.push(['Средняя полож. мех. мощность', `${ru(check.positivePowerMeanW, 0)} Вт`]);
  for (const [label, name] of [['Бедро', 'right_hip_pitch'], ['Колено', 'right_knee_pitch'], ['Голеностоп', 'right_ankle_pitch'],
    ['Отведение бедра', 'right_hip_roll'], ['Корпус', 'waist_pitch']]) {
    const value = check.torques[name];
    lines.push([`${label}: момент`, `${value.min.toFixed(0)}…${value.max.toFixed(0)} Н·м`]);
  }
  document.getElementById('summary').innerHTML = lines.map(([a, b]) => `<div class="stat"><span class="muted">${a}</span><span>${b}</span></div>`).join('');
}
describe();

// --- управление
document.getElementById('play').addEventListener('click', (event) => {
  playing = !playing;
  event.target.textContent = playing ? '❚❚ Пауза' : '▶ Пуск';
});
document.getElementById('step').addEventListener('click', () => {
  playing = false;
  document.getElementById('play').textContent = '▶ Пуск';
  time += motion.cycle / motion.frames.length;
});
document.getElementById('speed').addEventListener('input', (event) => {
  speed = +event.target.value;
  document.getElementById('speedValue').textContent = `${speed.toFixed(2).replace(/0$/, '').replace('.', ',')}×`;
});
let scrubbing = false;
const scrub = document.getElementById('scrub');
scrub.addEventListener('pointerdown', () => { scrubbing = true; });
scrub.addEventListener('pointerup', () => { scrubbing = false; });
scrub.addEventListener('input', () => {
  const loops = Math.floor(time / motion.cycle);
  time = (loops + Math.min(+scrub.value, 0.999)) * motion.cycle;
});
const toggles = { showActuators: actuatorRoot, showTendons: tendonRoot, showGround: groundRoot };
for (const [id, object] of Object.entries(toggles)) {
  document.getElementById(id).addEventListener('change', (event) => { object.visible = event.target.checked; });
}
document.getElementById('showRotary').addEventListener('change', (event) => {
  for (const rotary of rotaries) rotary.mesh.visible = event.target.checked;
});
document.getElementById('showBones').addEventListener('change', (event) => {
  // кости скрываются, вращательные приводы на звеньях остаются
  for (const group of Object.values(linkGroups)) {
    group.children.forEach((child) => { if (!rotaries.some((rotary) => rotary.mesh === child)) child.visible = event.target.checked; });
  }
});
const VIEWS = { side: [4.2, 0.15, 0.0], front: [0.0, 0.2, 4.4], three: [3.0, 0.6, 3.0], back: [0.0, 0.2, -4.4] };
let currentView = 'side';
function setView(name) {
  currentView = name;
  const center = linkGroups.pelvis.position;
  const offset = VIEWS[name];
  controls.target.set(0, 0.85, center.z);
  camera.position.set(offset[0], 0.85 + offset[1], center.z + offset[2]);
  controls.update();
}
document.querySelectorAll('[data-view]').forEach((button) => button.addEventListener('click', () => setView(button.dataset.view)));

function resize() {
  const width = viewport.clientWidth, height = viewport.clientHeight;
  renderer.setSize(width, height);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
resize();
applyFrame();
setView('side');

let last = performance.now();
const previous = new THREE.Vector3().copy(linkGroups.pelvis.position);
function animate(now) {
  const delta = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (playing && !scrubbing) time += delta * speed;
  applyFrame();
  const pelvis = linkGroups.pelvis.position;
  if (document.getElementById('follow').checked) {
    const move = pelvis.z - previous.z;
    controls.target.z += move;
    camera.position.z += move;
  }
  previous.copy(pelvis);
  grid.position.z = Math.round(pelvis.z);
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(animate);
}
requestAnimationFrame(animate);
window.ROBOT_VIEW = { setView, select(index) { select.value = index; select.dispatchEvent(new Event('change')); }, get time() { return time; }, set time(value) { time = value; }, pause() { playing = false; } };
