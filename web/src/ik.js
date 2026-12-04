// skeleton26 — обратная кинематика перетаскиванием (CC0 1.0 или MIT).
//
// Цепь — степени свободы предков выбранной кости (своё значение, не связанные), от кости вверх
// до плечевого или тазобедренного сустава включительно (не дальше пояса конечности и
// позвоночника), не больше 10 степеней свободы. Решение — затухающие наименьшие квадраты с
// численным якобианом: на каждом шаге каждая степень свободы чуть поворачивается, смотрится сдвиг
// точки на кости, затем все углы меняются вместе и ограничиваются пределами.

import * as THREE from 'three';

const STOP_GROUPS = new Set(['cingulum pectorale', 'cingulum pelvicum', 'vertebrae cervicales',
  'vertebrae thoracicae', 'vertebrae lumbales', 'os sacrum', 'sternum', 'costae', 'neurocranium',
  'viscerocranium', 'os coccygis', 'os hyoideum']);

const SPINE = (bone) => bone.group.startsWith('vertebrae') || bone.id === 'occipital_bone';
const HEAD = new Set(['neurocranium', 'viscerocranium']);

export function buildChain(skeleton, boneId) {
  const chain = [];
  let bone = skeleton.byId.get(boneId);
  // кости черепа неподвижны относительно затылочной: голову ведут суставы шеи
  if (bone && HEAD.has(bone.group) && bone.id !== 'mandible') bone = skeleton.byId.get('occipital_bone');
  while (bone && chain.length < 10) {
    for (const dof of [...bone.joint.dofs].reverse()) {
      if (dof.kind === 'translate' || skeleton.isCoupled(dof)) continue;
      chain.push({ bone, dof });
    }
    if (bone.group === 'brachium' || bone.group === 'femur') break;		// плечевой, тазобедренный
    const parent = bone.parent ? skeleton.byId.get(bone.parent) : null;
    if (!parent) break;
    if (SPINE(bone) ? !SPINE(parent) : STOP_GROUPS.has(parent.group)) break;
    bone = parent;
  }
  return chain.slice(0, 10);
}

export function solveIK(skeleton, chain, boneId, localPoint, target, iterations = 12) {
  if (!chain.length) return;
  const mesh = skeleton.nodes.get(boneId);
  const effector = new THREE.Vector3();
  const probe = new THREE.Vector3();
  const step = 0.5;		// градусы для численной производной
  const lambda = 0.006;	// затухание (м)
  const read = (item) => skeleton.state.dofs.get(skeleton.key(item.bone.id, item.dof.id)) || 0;
  const write = (item, value) => skeleton.setDof(item.bone.id, item.dof.id, value);
  for (let iteration = 0; iteration < iterations; iteration++) {
    skeleton.update();
    effector.copy(localPoint).applyMatrix4(mesh.matrixWorld);
    const error = target.clone().sub(effector);
    if (error.length() < 0.001) break;
    const jacobian = [];
    for (const item of chain) {
      const original = read(item);
      write(item, original + step);
      skeleton.update();
      probe.copy(localPoint).applyMatrix4(mesh.matrixWorld);
      const actual = read(item) - original;
      write(item, original);
      jacobian.push(actual !== 0 ? probe.clone().sub(effector).divideScalar(actual) : new THREE.Vector3());
    }
    // Δθ = Jᵀ (J Jᵀ + λ² I)⁻¹ e
    const matrix = new THREE.Matrix3();
    const elements = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (const column of jacobian) {
      const values = column.toArray();
      for (let row = 0; row < 3; row++) {
        for (let col = 0; col < 3; col++) elements[row * 3 + col] += values[row] * values[col];
      }
    }
    for (let diagonal = 0; diagonal < 3; diagonal++) elements[diagonal * 4] += lambda * lambda;
    matrix.set(...elements);
    const inverse = matrix.clone().invert();
    const solved = error.clone().applyMatrix3(inverse);
    chain.forEach((item, index) => {
      const delta = jacobian[index].dot(solved);
      write(item, read(item) + Math.max(-10, Math.min(10, delta)));
    });
  }
  skeleton.update();
}
