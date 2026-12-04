// skeleton26 — хрящи, связки и мышцы (этапы 8–9; CC0 1.0 или MIT).
// Сетки: слой bp3d — BodyParts3D, CC BY 4.0; слой za — Z-Anatomy, CC BY-SA 4.0.
//
// Каждая структура — SkinnedMesh на общем скелете из узлов костей. Вершина привязана к одной или
// двум ближайшим костям (data/soft.json + meshes/soft.bin, meshes/z-anatomy/structures.json +
// meshes/z-anatomy/soft.bin), поэтому мышцы и хрящи следуют за позой. Это наглядная привязка,
// не модель сокращения мышцы.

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
  tendo: new THREE.Color(0xe2dccb),		// сухожилия и апоневрозы (слой Z-Anatomy)
};

function colorOf(structure) {
  return structure.tendinous ? COLORS.tendo : COLORS[structure.system];
}

export const SOURCES = {
  bp3d: { label: 'BodyParts3D', license: 'CC BY 4.0', credit: 'BodyParts3D, © The Database Center for Life Science, CC BY 4.0' },
  za: { label: 'Z-Anatomy', license: 'CC BY-SA 4.0', credit: 'Z-Anatomy — The libre 3D atlas of anatomy, CC BY-SA 4.0 (на основе BodyParts3D, © DBCLS)' },
};

export class SoftTissues {
  // layers: [{ layer: 'bp3d' | 'za', data, buffer }]
  constructor(skeleton, layers) {
    this.structures = [];
    this.group = new THREE.Group();
    this.meshes = new Map();
    this.byId = new Map();
    const bones = skeleton.bones.map((bone) => skeleton.nodes.get(bone.id));
    const boneIndex = new Map(skeleton.bones.map((bone, index) => [bone.id, index]));
    skeleton.update();		// нулевая поза: обратные матрицы привязки
    this.threeSkeleton = new THREE.Skeleton(bones);
    for (const { layer, data, buffer } of layers) {
      if (data && buffer) this.addLayer(layer, data, buffer, boneIndex);
    }
  }

  addLayer(layer, data, buffer, boneIndex) {
    const unit = data.unit;
    for (const structure of data.structures) {
      structure.uid = `s.${structure.id}`;
      structure.layer = layer;
      this.structures.push(structure);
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
        color: colorOf(structure).clone(), roughness: structure.system === 'musculus' ? 0.55 : 0.4, metalness: 0,
      });
      const skinned = new THREE.SkinnedMesh(geometry, material);
      skinned.name = structure.uid;
      skinned.userData.boneId = structure.uid;
      skinned.userData.source = SOURCES[layer].credit;
      skinned.frustumCulled = false;
      skinned.bind(this.threeSkeleton, new THREE.Matrix4());
      skinned.visible = false;
      this.group.add(skinned);
      this.meshes.set(structure.uid, skinned);
      this.byId.set(structure.uid, structure);
    }
  }

  baseColor(uid) {
    return colorOf(this.byId.get(uid));
  }

  // после смены позы: границы для выбора мышью пересчитаются при следующем выборе
  invalidate() {
    for (const mesh of this.meshes.values()) mesh.boundingSphere = null;
  }
}
