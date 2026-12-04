// skeleton26 — вывод позы в BVH (CC0 1.0 или MIT).
//
// Иерархия — дерево костей, смещения — от центра сустава родителя (сантиметры), каналы
// поворота Z X Y; у корня ещё положение. Один кадр — текущая поза.

import * as THREE from 'three';

export function exportBVH(skeleton) {
  const lines = ['HIERARCHY'];
  const motion = [];
  const children = new Map();
  for (const bone of skeleton.bones) {
    if (!bone.parent) continue;
    if (!children.has(bone.parent)) children.set(bone.parent, []);
    children.get(bone.parent).push(bone);
  }
  const format = (value) => (Math.abs(value) < 1e-9 ? '0' : value.toFixed(4));
  const euler = new THREE.Euler();
  const write = (bone, depth) => {
    const indent = '  '.repeat(depth);
    const node = skeleton.nodes.get(bone.id);
    const offset = node.position.clone().multiplyScalar(100);
    lines.push(`${indent}${bone.parent ? 'JOINT' : 'ROOT'} ${bone.id}`);
    lines.push(`${indent}{`);
    lines.push(`${indent}  OFFSET ${format(offset.x)} ${format(offset.y)} ${format(offset.z)}`);
    if (bone.parent) {
      lines.push(`${indent}  CHANNELS 3 Zrotation Xrotation Yrotation`);
    } else {
      lines.push(`${indent}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation`);
      motion.push(format(offset.x), format(offset.y), format(offset.z));
    }
    euler.setFromQuaternion(node.quaternion, 'ZXY');
    motion.push(format(THREE.MathUtils.radToDeg(euler.z)), format(THREE.MathUtils.radToDeg(euler.x)),
      format(THREE.MathUtils.radToDeg(euler.y)));
    const kids = children.get(bone.id) || [];
    if (kids.length) {
      for (const child of kids) write(child, depth + 1);
    } else {
      const tip = new THREE.Vector3(...bone.centroid).sub(new THREE.Vector3(...bone.pivot)).multiplyScalar(100);
      lines.push(`${indent}  End Site`);
      lines.push(`${indent}  {`);
      lines.push(`${indent}    OFFSET ${format(tip.x)} ${format(tip.y)} ${format(tip.z)}`);
      lines.push(`${indent}  }`);
    }
    lines.push(`${indent}}`);
  };
  write(skeleton.bones.find((bone) => !bone.parent), 0);
  lines.push('MOTION', 'Frames: 1', 'Frame Time: 0.0333333', motion.join(' '));
  return lines.join('\n') + '\n';
}
