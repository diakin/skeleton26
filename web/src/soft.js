// skeleton26 — хрящи, связки и мышцы (этапы 8–9; CC0 1.0 или MIT).
// Сетки: слой bp3d — BodyParts3D, CC BY 4.0; слой za — Z-Anatomy, CC BY-SA 4.0.
//
// Вершина привязана к одной или двум ближайшим костям (data/soft.json + meshes/soft.bin,
// meshes/z-anatomy/structures.json + meshes/z-anatomy/soft.bin), поэтому мышцы и хрящи следуют
// за позой. Это наглядная привязка, не модель сокращения мышцы.
//
// Для скорости структуры не рисуются по одной: все структуры одного слоя, системы и области
// собраны в одну сетку (SkinnedMesh на общем скелете из узлов костей), цвет — в вершинах.
// Так вместо сотен вызовов отрисовки — несколько десятков. Выделенная или подсвеченная
// структура рисуется поверх отдельной сеткой (overlay). Номер структуры для выбора мышью —
// в атрибуте pickColor (см. pick.js).

import * as THREE from 'three';

export const SYSTEMS = [
  ['ossa', 'Ossa', 'кости'],
  ['cartilago', 'Cartilagines', 'хрящи и диски'],
  ['ligamentum', 'Ligamenta', 'связки и мембраны'],
  ['musculus', 'Musculi', 'мышцы'],
];

export const SOURCES = {
  bp3d: { label: 'BodyParts3D', license: 'CC BY 4.0', credit: 'BodyParts3D, © The Database Center for Life Science, CC BY 4.0; мениски — Human Reference Atlas (HuBMAP CCF 3D Reference Object Library, Visible Human Male), CC BY 4.0' },
  za: { label: 'Z-Anatomy', license: 'CC BY-SA 4.0', credit: 'Z-Anatomy — The libre 3D atlas of anatomy, CC BY-SA 4.0 (на основе BodyParts3D, © DBCLS)' },
};

const COLORS = {
  musculus: new THREE.Color(0xb24a3e),
  cartilago: new THREE.Color(0xbfd8e2),
  ligamentum: new THREE.Color(0xd8cc9c),
  tendo: new THREE.Color(0xe2dccb),		// сухожилия и апоневрозы (слой Z-Anatomy)
};

function colorOf(structure) {
  return structure.tendinous ? COLORS.tendo : COLORS[structure.system];
}

// номер для выбора мышью -> цвет (линейный, 24 бита); 0 — пусто
export function pickColorOf(number) {
  return [(number & 255) / 255, ((number >> 8) & 255) / 255, ((number >> 16) & 255) / 255];
}

export class SoftTissues {
  // layers: [{ layer: 'bp3d' | 'za', data, buffer }]; firstPickNumber — номер первой структуры
  constructor(skeleton, layers, firstPickNumber = 1000) {
    this.structures = [];
    this.group = new THREE.Group();
    this.groups = [];			// объединённые сетки: { key, layer, system, region, mesh }
    this.byId = new Map();
    this.byPick = new Map();
    this.boneIndex = new Map(skeleton.bones.map((bone, index) => [bone.id, index]));
    skeleton.update();		// нулевая поза: обратные матрицы привязки
    this.threeSkeleton = new THREE.Skeleton(skeleton.bones.map((bone) => skeleton.nodes.get(bone.id)));
    this.overlays = new Map();	// uid -> SkinnedMesh одной структуры
    let pickNumber = firstPickNumber;
    const byKey = new Map();
    for (const { layer, data, buffer } of layers) {
      if (!data || !buffer) continue;
      for (const structure of data.structures) {
        structure.uid = `s.${structure.id}`;
        structure.layer = layer;
        structure.unit = data.unit;
        structure.buffer = buffer;
        structure.pick = pickNumber++;
        this.structures.push(structure);
        this.byId.set(structure.uid, structure);
        this.byPick.set(structure.pick, structure);
        const key = `${layer}|${structure.system}|${structure.region}`;
        if (!byKey.has(key)) byKey.set(key, []);
        byKey.get(key).push(structure);
      }
    }
    for (const [key, members] of byKey) this.buildGroup(key, members);
  }

  // вершины одной структуры: позиции, нормали, привязка
  geometryOf(structure) {
    const mesh = structure.mesh;
    const buffer = structure.buffer;
    const unit = structure.unit;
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
    const global = structure.bones.map((id) => this.boneIndex.get(id));
    for (let index = 0; index < mesh.vertexCount; index++) {
      const weight = skin[index * 3 + 2] / 255;
      skinIndex[index * 4] = global[skin[index * 3]];
      skinIndex[index * 4 + 1] = global[skin[index * 3 + 1]];
      skinWeight[index * 4] = weight;
      skinWeight[index * 4 + 1] = 1 - weight;
    }
    const indices = new Uint16Array(new Uint16Array(buffer, mesh.indexOffset, mesh.indexCount));
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('skinIndex', new THREE.BufferAttribute(skinIndex, 4));
    geometry.setAttribute('skinWeight', new THREE.BufferAttribute(skinWeight, 4));
    geometry.setIndex(new THREE.BufferAttribute(indices, 1));
    geometry.computeVertexNormals();
    return geometry;
  }

  buildGroup(key, members) {
    let vertexTotal = 0;
    let indexTotal = 0;
    for (const structure of members) {
      vertexTotal += structure.mesh.vertexCount;
      indexTotal += structure.mesh.indexCount;
    }
    const positions = new Float32Array(vertexTotal * 3);
    const normals = new Float32Array(vertexTotal * 3);
    const skinIndex = new Uint16Array(vertexTotal * 4);
    const skinWeight = new Float32Array(vertexTotal * 4);
    const colors = new Float32Array(vertexTotal * 3);
    const pickColors = new Float32Array(vertexTotal * 3);
    const indices = new Uint32Array(indexTotal);
    let vertexStart = 0;
    let indexStart = 0;
    for (const structure of members) {
      const geometry = this.geometryOf(structure);
      const count = structure.mesh.vertexCount;
      positions.set(geometry.attributes.position.array, vertexStart * 3);
      normals.set(geometry.attributes.normal.array, vertexStart * 3);
      skinIndex.set(geometry.attributes.skinIndex.array, vertexStart * 4);
      skinWeight.set(geometry.attributes.skinWeight.array, vertexStart * 4);
      const color = colorOf(structure);
      const pick = pickColorOf(structure.pick);
      for (let index = 0; index < count; index++) {
        const offset = (vertexStart + index) * 3;
        colors[offset] = color.r; colors[offset + 1] = color.g; colors[offset + 2] = color.b;
        pickColors[offset] = pick[0]; pickColors[offset + 1] = pick[1]; pickColors[offset + 2] = pick[2];
      }
      const source = geometry.index.array;
      for (let index = 0; index < source.length; index++) indices[indexStart + index] = source[index] + vertexStart;
      geometry.dispose();
      vertexStart += count;
      indexStart += source.length;
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
    geometry.setAttribute('skinIndex', new THREE.BufferAttribute(skinIndex, 4));
    geometry.setAttribute('skinWeight', new THREE.BufferAttribute(skinWeight, 4));
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geometry.userData.displayColor = geometry.attributes.color;
    geometry.userData.pickColor = new THREE.BufferAttribute(pickColors, 3);
    geometry.setIndex(new THREE.BufferAttribute(indices, 1));
    const [layer, system, region] = key.split('|');
    const material = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: system === 'musculus' ? 0.55 : 0.4, metalness: 0 });
    const mesh = new THREE.SkinnedMesh(geometry, material);
    mesh.name = `soft.${key}`;
    mesh.frustumCulled = false;
    mesh.bind(this.threeSkeleton, new THREE.Matrix4());
    mesh.visible = false;
    this.group.add(mesh);
    this.groups.push({ key, layer, system, region, mesh });
  }

  // отдельная сетка одной структуры (выделение, подсветка, рамка для показа, вывод в glTF)
  meshOf(structure) {
    const geometry = this.geometryOf(structure);
    geometry.computeBoundingSphere();
    const material = new THREE.MeshStandardMaterial({
      color: colorOf(structure).clone(), roughness: structure.system === 'musculus' ? 0.55 : 0.4, metalness: 0,
    });
    const mesh = new THREE.SkinnedMesh(geometry, material);
    mesh.name = structure.uid;
    mesh.userData.boneId = structure.uid;
    mesh.userData.source = SOURCES[structure.layer].credit;
    mesh.frustumCulled = false;
    mesh.bind(this.threeSkeleton, new THREE.Matrix4());
    return mesh;
  }

  // сетка поверх объединённой: выбранная и подсвеченная структуры
  overlay(uid) {
    if (!this.overlays.has(uid)) {
      const mesh = this.meshOf(this.byId.get(uid));
      mesh.material.polygonOffset = true;		// поверх той же поверхности в объединённой сетке
      mesh.material.polygonOffsetFactor = -1;
      mesh.material.polygonOffsetUnits = -4;
      mesh.visible = false;
      this.group.add(mesh);
      this.overlays.set(uid, mesh);
    }
    return this.overlays.get(uid);
  }

  // оставить только сетки поверх для перечисленных структур
  keepOverlays(uids) {
    for (const [uid, mesh] of this.overlays) {
      if (uids.includes(uid)) continue;
      this.group.remove(mesh);
      mesh.geometry.dispose();
      mesh.material.dispose();
      this.overlays.delete(uid);
    }
  }

  baseColor(uid) {
    return colorOf(this.byId.get(uid));
  }

  // после смены позы: рамка выделенной структуры пересчитается при следующем показе
  invalidate() {
    for (const mesh of this.overlays.values()) mesh.boundingSphere = null;
  }
}
