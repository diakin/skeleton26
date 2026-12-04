// skeleton26 — поиск пересечений костей по вписанным сферам (CC0 1.0 или MIT).
//
// У каждой кости — цепочка сфер внутри неё (data/skeleton.json, «spheres»). Пересечение пары
// костей — наибольшее взаимное проникновение их сфер. В нулевой позе часть костей касается
// (суставы), поэтому проникновение в нулевой позе запоминается и считается нормой; кости
// пересекаются, если проникновение больше нормы на 2 мм. Соседи по суставу (родитель и
// ребёнок) не проверяются: их взаимное положение ограничено пределами сустава.

import * as THREE from 'three';

const TOLERANCE = 0.002;

export class Collisions {
  constructor(skeleton) {
    this.skeleton = skeleton;
    this.items = skeleton.bones.map((bone) => ({
      id: bone.id,
      parent: bone.parent,
      spheres: bone.spheres.map((sphere) => ({ center: new THREE.Vector3(sphere[0], sphere[1], sphere[2]), radius: sphere[3] })),
      world: bone.spheres.map(() => new THREE.Vector3()),
      bound: new THREE.Sphere(),
    }));
    this.baseline = new Map();
    this.computeWorld();
    for (const [pair, depth] of this.penetrations()) this.baseline.set(pair, depth);
  }

  computeWorld() {
    for (const item of this.items) {
      const matrix = this.skeleton.nodes.get(item.id).matrixWorld;
      let maxRadius = 0;
      item.spheres.forEach((sphere, index) => {
        item.world[index].copy(sphere.center).applyMatrix4(matrix);
        maxRadius = Math.max(maxRadius, sphere.radius);
      });
      if (item.world.length) {
        item.bound.setFromPoints(item.world);
        item.bound.radius += maxRadius;
      }
    }
  }

  *penetrations() {
    const items = this.items;
    for (let first = 0; first < items.length; first++) {
      const one = items[first];
      if (!one.world.length) continue;
      for (let second = first + 1; second < items.length; second++) {
        const other = items[second];
        if (!other.world.length || one.parent === other.id || other.parent === one.id) continue;
        if (!one.bound.intersectsSphere(other.bound)) continue;
        let deepest = 0;
        for (let index = 0; index < one.world.length; index++) {
          for (let otherIndex = 0; otherIndex < other.world.length; otherIndex++) {
            const depth = one.spheres[index].radius + other.spheres[otherIndex].radius
              - one.world[index].distanceTo(other.world[otherIndex]);
            if (depth > deepest) deepest = depth;
          }
        }
        if (deepest > 0) yield [`${one.id}|${other.id}`, deepest];
      }
    }
  }

  // Кости, которые пересекаются сильнее, чем в нулевой позе
  check() {
    this.computeWorld();
    const colliding = new Set();
    const pairs = [];
    for (const [pair, depth] of this.penetrations()) {
      if (depth > (this.baseline.get(pair) || 0) + TOLERANCE) {
        const [one, other] = pair.split('|');
        colliding.add(one);
        colliding.add(other);
        pairs.push([one, other, depth - (this.baseline.get(pair) || 0)]);
      }
    }
    return { colliding, pairs };
  }
}
