// skeleton26 — хрящи, связки и мышцы (этап 8; CC0 1.0 или MIT; сетки — BodyParts3D, CC BY 4.0).
//
// Каждая структура — SkinnedMesh на общем скелете из узлов костей. Вершина привязана к одной или
// двум ближайшим костям (data/soft.json, meshes/soft.bin), поэтому мышцы и хрящи следуют за
// позой. Это наглядная привязка, не модель сокращения мышцы.

import * as THREE from 'three';

export const SYSTEMS = [
  ['ossa', 'Ossa', 'кости'],
  ['cartilago', 'Cartilagines', 'хрящи и диски'],
  ['ligamentum', 'Ligamenta', 'связки и мембраны'],
  ['musculus', 'Musculi', 'мышцы'],
];

const COLORS = {
  musculus: new THREE.Color(0xb24a3e),
  cartilago: new THREE.Color(0xbfd8e2),
  ligamentum: new THREE.Color(0xd8cc9c),
};

export class SoftTissues {
  constructor(skeleton, data, buffer) {
    this.data = data;
    this.structures = data.structures;
    this.group = new THREE.Group();
    this.meshes = new Map();
    this.byId = new Map();
    const bones = skeleton.bones.map((bone) => skeleton.nodes.get(bone.id));
    const boneIndex = new Map(skeleton.bones.map((bone, index) => [bone.id, index]));
    skeleton.update();		// нулевая поза: обратные матрицы привязки
    this.threeSkeleton = new THREE.Skeleton(bones);
    const unit = data.unit;
    for (const structure of this.structures) {
      structure.uid = `s.${structure.id}`;
      const mesh = structure.mesh;
      const raw = new Int16Array(buffer, mesh.vertexOffset, mesh.vertexCount * 3);
      const positions = new Float32Array(raw.length);
      for (let index = 0; index < mesh.vertexCount; index++) {
        positions[index * 3] = structure.center[0] + raw[index * 3] * unit;
        positions[index * 3 + 1] = structure.center[1] + raw[index * 3 + 1] * unit;
        positions[index * 3 + 2] = structure.center[2] + raw[index * 3 + 2] * unit;
      }
      const skin = new Uint8Array(buffer, mesh.skinOffset, mesh.vertexCount * 3);
      const skinIndex = new Uint16Array(mesh.vertexCount * 4);
      const skinWeight = new Float32Array(mesh.vertexCount * 4);
      const global = structure.bones.map((id) => boneIndex.get(id));
      for (let index = 0; index < mesh.vertexCount; index++) {
        const weight = skin[index * 3 + 2] / 255;
        skinIndex[index * 4] = global[skin[index * 3]];
        skinIndex[index * 4 + 1] = global[skin[index * 3 + 1]];
        skinWeight[index * 4] = weight;
        skinWeight[index * 4 + 1] = 1 - weight;
      }
      const indices = new Uint16Array(buffer, mesh.indexOffset, mesh.indexCount);
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geometry.setAttribute('skinIndex', new THREE.BufferAttribute(skinIndex, 4));
      geometry.setAttribute('skinWeight', new THREE.BufferAttribute(skinWeight, 4));
      geometry.setIndex(new THREE.BufferAttribute(new Uint16Array(indices), 1));
      geometry.computeVertexNormals();
      geometry.computeBoundingSphere();
      const material = new THREE.MeshStandardMaterial({
        color: COLORS[structure.system].clone(), roughness: structure.system === 'musculus' ? 0.55 : 0.4, metalness: 0,
      });
      const skinned = new THREE.SkinnedMesh(geometry, material);
      skinned.name = structure.uid;
      skinned.userData.boneId = structure.uid;
      skinned.frustumCulled = false;
      skinned.bind(this.threeSkeleton, new THREE.Matrix4());
      skinned.visible = false;
      this.group.add(skinned);
      this.meshes.set(structure.uid, skinned);
      this.byId.set(structure.uid, structure);
    }
  }

  baseColor(uid) {
    return COLORS[this.byId.get(uid).system];
  }

  // после смены позы: границы для выбора мышью пересчитаются при следующем выборе
  invalidate() {
    for (const mesh of this.meshes.values()) mesh.boundingSphere = null;
  }
}
