// skeleton26 — выбор мышью через буфер номеров (CC0 1.0 или MIT).
//
// Вместо проверки луча по всем треугольникам на процессоре (для сеток с привязкой к костям —
// с пересчётом каждой вершины) сцена один раз рисуется в квадрат 1×1 пиксель под курсором:
// каждая кость и каждая мягкая структура — своим цветом-номером. Номер читается из пикселя.
// Кости — номера 1…206, мягкие структуры — с 1000 (soft.js, атрибут pickColor).

import * as THREE from 'three';
import { pickColorOf } from './soft.js';

export class Picker {
  constructor(renderer, scene, camera) {
    this.renderer = renderer;
    this.scene = scene;
    this.camera = camera;
    this.target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.UnsignedByteType, format: THREE.RGBAFormat });
    this.pixel = new Uint8Array(4);
    this.softMaterial = new THREE.MeshBasicMaterial({ vertexColors: true, toneMapped: false });
    this.boneMaterials = new Map();
  }

  // bones: [[id, mesh, номер]], softGroups: [mesh], hidden: объекты, которые не участвуют
  pick(clientX, clientY, bones, softGroups, hidden) {
    const canvas = this.renderer.domElement;
    const rect = canvas.getBoundingClientRect();
    const x = Math.floor(clientX - rect.left);
    const y = Math.floor(clientY - rect.top);
    if (x < 0 || y < 0 || x >= rect.width || y >= rect.height) return 0;
    const saved = [];
    for (const [id, mesh, number] of bones) {
      if (!this.boneMaterials.has(id)) {
        const [red, green, blue] = pickColorOf(number);
        const material = new THREE.MeshBasicMaterial({ toneMapped: false });
        material.color.setRGB(red, green, blue, THREE.LinearSRGBColorSpace);
        this.boneMaterials.set(id, material);
      }
      saved.push([mesh, mesh.material]);
      mesh.material = this.boneMaterials.get(id);
    }
    for (const mesh of softGroups) {
      saved.push([mesh, mesh.material]);
      mesh.material = this.softMaterial;
      mesh.geometry.attributes.color = mesh.geometry.userData.pickColor;
    }
    const visibility = hidden.map((object) => [object, object.visible]);
    for (const object of hidden) object.visible = false;
    const background = this.scene.background;
    this.scene.background = null;
    const clearColor = this.renderer.getClearColor(new THREE.Color());
    const clearAlpha = this.renderer.getClearAlpha();
    this.renderer.setClearColor(0x000000, 0);
    this.camera.setViewOffset(rect.width, rect.height, x, y, 1, 1);
    const previousTarget = this.renderer.getRenderTarget();
    this.renderer.setRenderTarget(this.target);
    this.renderer.clear();
    this.renderer.render(this.scene, this.camera);
    this.renderer.readRenderTargetPixels(this.target, 0, 0, 1, 1, this.pixel);
    this.renderer.setRenderTarget(previousTarget);
    this.camera.clearViewOffset();
    this.renderer.setClearColor(clearColor, clearAlpha);
    this.scene.background = background;
    for (const [object, visible] of visibility) object.visible = visible;
    for (const mesh of softGroups) mesh.geometry.attributes.color = mesh.geometry.userData.displayColor;
    for (const [mesh, material] of saved) mesh.material = material;
    return this.pixel[0] + (this.pixel[1] << 8) + (this.pixel[2] << 16);
  }
}
