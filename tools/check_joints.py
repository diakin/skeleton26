#!/usr/bin/env python3
"""
skeleton26, этап 2: рисунок центров и осей суставов.

Использование:
    python3 tools/check_joints.py [<рисунок.png>]

Читает data/skeleton.json и meshes/skeleton.bin. Рисует скелет (светлый), центры суставов
(красные — со степенями свободы, серые — неподвижные) и ось первой степени свободы (синяя
линия 4 см). Виды: спереди, слева, кисть и стопа крупно.
"""
import json
import os
import sys

import numpy

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..')


def load():
    skeleton = json.load(open(os.path.join(REPO, 'data', 'skeleton.json')))
    binary = open(os.path.join(REPO, skeleton['meshFile']), 'rb').read()
    unit = skeleton['meshUnit']
    meshes = {}
    for bone in skeleton['bones']:
        parts = []
        for part in bone['mesh']:
            vertices = numpy.frombuffer(binary, '<i2', part['vertexCount'] * 3, part['vertexOffset']).reshape(-1, 3)
            faces = numpy.frombuffer(binary, '<u2', part['indexCount'], part['indexOffset']).reshape(-1, 3)
            parts.append((vertices * unit + numpy.array(bone['pivot']), faces.astype(numpy.int64)))
        meshes[bone['id']] = parts
    return skeleton, meshes


def draw(axes, skeleton, meshes, right, up, title, select=None, limits=None):
    forward = numpy.cross(up, right)
    triangles = []
    for bone in skeleton['bones']:
        if select and not select(bone):
            continue
        for vertices, faces in meshes[bone['id']]:
            triangles.append(vertices[faces])
    triangles = numpy.vstack(triangles)
    screen = numpy.stack([triangles @ right, triangles @ up], axis=-1)
    depth = (triangles @ forward).mean(axis=1)
    normals = numpy.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= numpy.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    shade = 0.55 + 0.45 * numpy.abs(normals @ unit_vector(-forward + up * 0.4))
    order = numpy.argsort(-depth)
    colors = numpy.clip(numpy.outer(shade[order], [0.92, 0.9, 0.86]), 0, 1)
    axes.add_collection(PolyCollection(screen[order], facecolors=colors, edgecolors='none', antialiaseds=False))
    lines, moving, fixed = [], [], []
    for bone in skeleton['bones']:
        if select and not select(bone):
            continue
        pivot = numpy.array(bone['pivot'])
        point = (pivot @ right, pivot @ up)
        if bone['joint']['dofs']:
            moving.append(point)
            axis = numpy.array(bone['joint']['dofs'][0]['axis'])
            if bone['joint']['dofs'][0].get('kind') != 'translate':
                tip = pivot + axis * 0.04
                lines.append([point, (tip @ right, tip @ up)])
        else:
            fixed.append(point)
    axes.add_collection(LineCollection(lines, colors='#1f5fbf', linewidths=1.0))
    if fixed:
        axes.scatter(*zip(*fixed), s=4, c='#888888', zorder=3)
    if moving:
        axes.scatter(*zip(*moving), s=7, c='#d62728', zorder=4)
    if limits:
        axes.set_xlim(*limits[0])
        axes.set_ylim(*limits[1])
    else:
        axes.set_xlim(screen[..., 0].min() - 0.02, screen[..., 0].max() + 0.02)
        axes.set_ylim(screen[..., 1].min() - 0.02, screen[..., 1].max() + 0.02)
    axes.set_aspect('equal')
    axes.set_title(title, fontsize=9)
    axes.axis('off')


def unit_vector(vector):
    return vector / numpy.linalg.norm(vector)


def main():
    output = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, 'docs', 'stage2_joints.png')
    skeleton, meshes = load()
    left, up, forward = numpy.eye(3)
    figure = plt.figure(figsize=(16, 10), dpi=110)
    grid = figure.add_gridspec(2, 4)
    draw(figure.add_subplot(grid[:, 0]), skeleton, meshes, left, up, 'anterior')
    draw(figure.add_subplot(grid[:, 1]), skeleton, meshes, forward, up, 'lateralis sinistra')
    hand = lambda bone: bone['side'] == 'left' and bone['region'] == 'membrum superius' and \
        bone['group'] in ('ossa carpi', 'ossa metacarpi', 'ossa digitorum manus')
    handBones = [bone for bone in skeleton['bones'] if hand(bone)]
    low = min(bone['centroid'][1] for bone in handBones if bone['group'] != 'antebrachium') - 0.03
    draw(figure.add_subplot(grid[0, 2]), skeleton, meshes, left, up, 'manus sinistra, anterior (palma)',
         hand, None)
    draw(figure.add_subplot(grid[1, 2]), skeleton, meshes, -forward, up, 'manus sinistra, lateralis',
         hand, None)
    foot = lambda bone: bone['side'] == 'left' and bone['group'] in (
        'ossa tarsi', 'ossa metatarsi', 'ossa digitorum pedis', 'ossa sesamoidea pedis')
    draw(figure.add_subplot(grid[0, 3]), skeleton, meshes, forward, up, 'pes sinister, medialis',
         foot, None)
    draw(figure.add_subplot(grid[1, 3]), skeleton, meshes, left, -forward, 'pes sinister, superior (dorsum)',
         foot, None)
    figure.suptitle('skeleton26, этап 2: центры суставов (красные — подвижные, серые — неподвижные), '
                    'синие — ось первой степени свободы', fontsize=10)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(output)
    print('picture', output)


if __name__ == '__main__':
    main()
