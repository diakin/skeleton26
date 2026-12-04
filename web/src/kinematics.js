// skeleton26 — кинематика скелета (CC0 1.0 или MIT).
//
// Каждая кость — узел THREE.Group в центре своего сустава; в нулевой позе повороты нулевые,
// поэтому оси степеней свободы (в осях модели) — это оси в системе родителя. Поворот узла —
// произведение поворотов его степеней свободы по порядку.
//
// Значение степени свободы:
//   * связанная (control) — доля значения органа управления (share; у позвоночника для
//     отрицательных значений shareNegative), в режиме «все координаты» — своё значение;
//   * следующая (follow) — доля значения другой степени свободы (надколенник за коленом);
//   * иначе — своё значение. Всё ограничено пределами min…max.
// Ритм лопатки (по умолчанию включён): значения плечевого сустава — углы плеча относительно
// грудины; при подъёме руки выше 30° треть подъёма даёт лопатка (40 % — подъём ключицы,
// 60 % — поворот лопатки вверх), а плечевой сустав получает остальное.

import * as THREE from 'three';

const DEG = Math.PI / 180;

export class Skeleton {
  constructor(data, meshBuffer) {
    this.data = data;
    this.bones = data.bones;
    this.byId = new Map(this.bones.map((bone) => [bone.id, bone]));
    this.controls = data.controls;
    this.controlById = new Map(this.controls.map((control) => [control.id, control]));
    this.root = new THREE.Group();
    this.nodes = new Map();
    this.meshes = new Map();
    this.state = { dofs: new Map(), controls: new Map() };
    this.options = { allCoordinates: false, rhythm: true };
    this.restPosition = new Map();
    this.buildNodes(meshBuffer);
    this.reset();
  }

  key(boneId, dofId) {
    return `${boneId}.${dofId}`;
  }

  buildNodes(meshBuffer) {
    const unit = this.data.meshUnit;
    for (const bone of this.bones) {
      const node = new THREE.Group();
      node.name = bone.id;
      const parent = bone.parent ? this.byId.get(bone.parent) : null;
      const offset = parent
        ? bone.pivot.map((value, axis) => value - parent.pivot[axis])
        : bone.pivot;
      node.position.set(offset[0], offset[1], offset[2]);
      this.restPosition.set(bone.id, node.position.clone());
      const geometries = [];
      for (const part of bone.mesh) {
        const raw = new Int16Array(meshBuffer, part.vertexOffset, part.vertexCount * 3);
        const positions = new Float32Array(raw.length);
        for (let index = 0; index < raw.length; index++) positions[index] = raw[index] * unit;
        const indices = new Uint16Array(meshBuffer, part.indexOffset, part.indexCount);
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        geometry.setIndex(new THREE.BufferAttribute(new Uint16Array(indices), 1));
        geometry.computeVertexNormals();
        geometries.push(geometry);
      }
      const geometry = geometries.length === 1 ? geometries[0] : mergeGeometries(geometries);
      geometry.computeBoundingSphere();
      const mesh = new THREE.Mesh(geometry);
      mesh.name = bone.id;
      mesh.userData.boneId = bone.id;
      node.add(mesh);
      this.nodes.set(bone.id, node);
      this.meshes.set(bone.id, mesh);
      (parent ? this.nodes.get(parent.id) : this.root).add(node);
    }
  }

  reset() {
    this.state.dofs.clear();
    this.state.controls.clear();
    for (const bone of this.bones) {
      for (const dof of bone.joint.dofs) this.state.dofs.set(this.key(bone.id, dof.id), 0);
    }
    for (const control of this.controls) this.state.controls.set(control.id, 0);
  }

  // Своё значение степени свободы (с учётом режима «все координаты»)
  isCoupled(dof) {
    return Boolean(dof.follow) || (Boolean(dof.control) && !this.options.allCoordinates);
  }

  limits(bone, dof) {
    let low = dof.min;
    let high = dof.max;
    // поворот голени возможен только в согнутом колене
    if (bone.group === 'crus' && dof.id === 'rotatio') {
      const flexion = this.value(bone, bone.joint.dofs[0]);
      const scale = Math.min(1, Math.max(0, flexion / 90));
      low *= scale;
      high *= scale;
    }
    return [low, high];
  }

  value(bone, dof) {
    let value;
    if (dof.follow) {
      const target = this.byId.get(dof.follow.bone);
      const targetDof = target.joint.dofs.find((item) => item.id === dof.follow.dof);
      value = dof.follow.share * this.value(target, targetDof);
    } else if (dof.control && !this.options.allCoordinates) {
      const controlValue = this.state.controls.get(dof.control) || 0;
      const share = controlValue < 0 && dof.shareNegative !== undefined ? dof.shareNegative : dof.share;
      value = share * controlValue;
    } else {
      value = this.state.dofs.get(this.key(bone.id, dof.id)) || 0;
    }
    const [low, high] = this.limits(bone, dof);
    return Math.min(high, Math.max(low, value));
  }

  setDof(boneId, dofId, value) {
    const bone = this.byId.get(boneId);
    const dof = bone.joint.dofs.find((item) => item.id === dofId);
    const [low, high] = this.limits(bone, dof);
    this.state.dofs.set(this.key(boneId, dofId), Math.min(high, Math.max(low, value)));
  }

  setControl(controlId, value) {
    const control = this.controlById.get(controlId);
    this.state.controls.set(controlId, Math.min(control.max, Math.max(control.min, value)));
  }

  // Переход в режим «все координаты» и обратно сохраняет позу
  setAllCoordinates(enabled) {
    if (enabled === this.options.allCoordinates) return;
    if (enabled) {
      for (const bone of this.bones) {
        for (const dof of bone.joint.dofs) {
          if (dof.control) this.state.dofs.set(this.key(bone.id, dof.id), this.value(bone, dof));
        }
      }
    }
    this.options.allCoordinates = enabled;
  }

  dofRotation(bone, dof, angle) {
    const axis = new THREE.Vector3(dof.axis[0], dof.axis[1], dof.axis[2]);
    return new THREE.Quaternion().setFromAxisAngle(axis, angle * DEG);
  }

  localRotation(bone, extra) {
    const rotation = new THREE.Quaternion();
    for (const dof of bone.joint.dofs) {
      if (dof.kind === 'translate') continue;
      let angle = this.value(bone, dof);
      if (extra && extra[dof.id]) angle += extra[dof.id];
      rotation.multiply(this.dofRotation(bone, dof, angle));
    }
    return rotation;
  }

  update() {
    const rhythm = new Map();		// id лопатки/ключицы -> добавки углов
    if (this.options.rhythm) {
      for (const side of ['left', 'right']) {
        const humerus = this.byId.get(`${side}_humerus`);
        const desired = this.localRotation(humerus);
        const down = new THREE.Vector3(0, -1, 0);
        const arm = down.clone().applyQuaternion(desired);
        const elevation = Math.acos(Math.min(1, Math.max(-1, arm.dot(down)))) / DEG;
        const scapular = Math.max(0, elevation - 30) / 3;
        rhythm.set(`${side}_clavicle`, { elevatio: 0.4 * scapular });
        rhythm.set(`${side}_scapula`, { rotatio_superior: 0.6 * scapular });
        rhythm.set(`${side}_humerus`, { desired });
      }
    }
    for (const bone of this.bones) {
      const node = this.nodes.get(bone.id);
      const extra = rhythm.get(bone.id);
      if (extra && extra.desired) {
        // плечевой сустав: плечо относительно грудины = желаемый поворот
        const scapula = this.byId.get(bone.parent);
        const clavicle = this.byId.get(scapula.parent);
        const girdle = this.localRotation(clavicle, rhythm.get(clavicle.id))
          .multiply(this.localRotation(scapula, rhythm.get(scapula.id)));
        node.quaternion.copy(girdle.invert().multiply(extra.desired));
      } else {
        node.quaternion.copy(this.localRotation(bone, extra));
      }
      const rest = this.restPosition.get(bone.id);
      node.position.copy(rest);
      for (const dof of bone.joint.dofs) {
        if (dof.kind !== 'translate') continue;
        const amount = this.value(bone, dof);
        node.position.addScaledVector(new THREE.Vector3(dof.axis[0], dof.axis[1], dof.axis[2]), amount);
      }
    }
    this.root.updateMatrixWorld(true);
  }

  // Все управляемые значения позы (для сохранения)
  snapshot() {
    return {
      format: 'skeleton26-pose',
      version: 1,
      options: { ...this.options },
      controls: Object.fromEntries(this.state.controls),
      dofs: Object.fromEntries([...this.state.dofs].filter(([, value]) => value !== 0)),
    };
  }

  restore(pose) {
    this.reset();
    if (pose.options) {
      this.options.allCoordinates = Boolean(pose.options.allCoordinates);
      this.options.rhythm = pose.options.rhythm !== false;
    }
    for (const [id, value] of Object.entries(pose.controls || {})) {
      if (this.controlById.has(id)) this.setControl(id, value);
    }
    for (const [key, value] of Object.entries(pose.dofs || {})) {
      const split = key.lastIndexOf('.');
      const bone = this.byId.get(key.slice(0, split));
      if (bone && bone.joint.dofs.some((dof) => dof.id === key.slice(split + 1))) {
        this.setDof(bone.id, key.slice(split + 1), value);
      }
    }
  }

  // Зеркальная поза: левое <-> правое; у непарных наклон и поворот меняют знак
  mirror() {
    const pose = this.snapshot();
    const swap = (text) => text.replace(/left|right/g, (word) => (word === 'left' ? 'right' : 'left'));
    const flip = (id) => /\.(inclinatio|rotatio|laterotrusio)$/.test(id);
    const mirrored = { ...pose, controls: {}, dofs: {} };
    for (const [id, value] of Object.entries(pose.controls)) {
      const sided = /left|right/.test(id);
      mirrored.controls[sided ? swap(id) : id] = !sided && flip(id) ? -value : value;
    }
    for (const [key, value] of Object.entries(pose.dofs)) {
      const sided = /left|right/.test(key);
      mirrored.dofs[sided ? swap(key) : key] = !sided && flip(key) ? -value : value;
    }
    this.restore(mirrored);
  }
}

function mergeGeometries(geometries) {
  let vertexCount = 0;
  let indexCount = 0;
  for (const geometry of geometries) {
    vertexCount += geometry.attributes.position.count;
    indexCount += geometry.index.count;
  }
  const positions = new Float32Array(vertexCount * 3);
  const normals = new Float32Array(vertexCount * 3);
  const indices = new Uint32Array(indexCount);
  let vertexBase = 0;
  let indexBase = 0;
  for (const geometry of geometries) {
    positions.set(geometry.attributes.position.array, vertexBase * 3);
    normals.set(geometry.attributes.normal.array, vertexBase * 3);
    const source = geometry.index.array;
    for (let index = 0; index < source.length; index++) indices[indexBase + index] = source[index] + vertexBase;
    vertexBase += geometry.attributes.position.count;
    indexBase += source.length;
  }
  const merged = new THREE.BufferGeometry();
  merged.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  merged.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  merged.setIndex(new THREE.BufferAttribute(indices, 1));
  return merged;
}
