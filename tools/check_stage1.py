#!/usr/bin/env python3
"""
skeleton26, этап 1: рисунок всего скелета и сверка размеров.

Использование:
    python3 tools/check_stage1.py <каталог BodyParts3D> [<рисунок.png>]

Читает data/bones.json и сетки isa_BP3D_4.0_obj_99/*.obj. Рисует скелет спереди, сбоку
и сзади (цвет — область), печатает рост и длины длинных костей и рост по формулам
восстановления роста (Bass 1995, мужчины; источник формул —
https://pressbooks.gvsu.edu/introhumanosteology/?p=298).

Оси BodyParts3D (по габаритам сеток): x — влево от человека, y — назад (лицо в сторону −y),
z — вверх, миллиметры.
"""
import json
import os
import sys

import numpy

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

HERE = os.path.dirname(os.path.abspath(__file__))
REGION_COLORS = {
    'cranium': (0.93, 0.86, 0.70),
    'columna vertebralis': (0.80, 0.62, 0.45),
    'thorax': (0.70, 0.78, 0.86),
    'membrum superius': (0.72, 0.86, 0.66),
    'membrum inferius': (0.88, 0.72, 0.76),
}
# Формулы роста (см) по максимальной длине кости (см), мужчины, Bass 1995
STATURE = {
    'Femur': {'White': (2.32, 65.53), 'Mongoloid': (2.15, 72.57)},
    'Tibia': {'White': (2.42, 81.93), 'Mongoloid': (2.39, 81.45)},
    'Fibula': {'White': (2.60, 75.50), 'Mongoloid': (2.40, 80.56)},
    'Humerus': {'White': (2.89, 78.10), 'Mongoloid': (2.68, 83.19)},
    'Radius': {'White': (3.79, 79.42), 'Mongoloid': (3.54, 82.00)},
}


def read_obj(path):
    vertices, faces = [], []
    with open(path) as source:
        for line in source:
            if line.startswith('v '):
                vertices.append([float(value) for value in line.split()[1:4]])
            elif line.startswith('f '):
                indices = [int(item.split('/')[0]) - 1 for item in line.split()[1:]]
                for index in range(1, len(indices) - 1):
                    faces.append([indices[0], indices[index], indices[index + 1]])
    return numpy.array(vertices), numpy.array(faces, dtype=numpy.int64)


def max_length(vertices):
    """Наибольшая длина вдоль главной оси сетки (как остеометрическая максимальная длина)."""
    centered = vertices - vertices.mean(axis=0)
    axis = numpy.linalg.svd(centered, full_matrices=False)[2][0]
    projection = centered @ axis
    return projection.max() - projection.min()


def draw_view(axes, triangles, colors, right, up, title):
    forward = numpy.cross(up, right)		# от зрителя в сцену
    screen = numpy.stack([triangles @ right, triangles @ up], axis=-1)
    depth = (triangles @ forward).mean(axis=1)
    normals = numpy.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= numpy.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    light = -forward * 0.8 + up * 0.5 + right * 0.3
    light /= numpy.linalg.norm(light)
    shade = 0.35 + 0.65 * numpy.abs(normals @ light)
    order = numpy.argsort(-depth)		# дальние первыми
    facecolors = numpy.clip(colors[order] * shade[order, None], 0, 1)
    axes.add_collection(PolyCollection(screen[order], facecolors=facecolors, edgecolors='none',
                                       antialiaseds=False))
    axes.set_xlim(screen[..., 0].min() - 20, screen[..., 0].max() + 20)
    axes.set_ylim(screen[..., 1].min() - 20, screen[..., 1].max() + 20)
    axes.set_aspect('equal')
    axes.set_title(title, fontsize=10)
    axes.axis('off')


def main():
    root = sys.argv[1]
    output = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', 'docs', 'stage1_skeleton.png')
    data = json.load(open(os.path.join(HERE, '..', 'data', 'bones.json')))
    objDir = os.path.join(root, 'isa_BP3D_4.0_obj_99')

    allTriangles, allColors, lengths = [], [], {}
    low, high = numpy.full(3, 1e9), numpy.full(3, -1e9)
    for bone in data['bones']:
        boneVertices = []
        for element in bone['meshes']:
            vertices, faces = read_obj(os.path.join(objDir, element + '.obj'))
            allTriangles.append(vertices[faces])
            allColors.append(numpy.tile(REGION_COLORS[bone['region']], (len(faces), 1)))
            boneVertices.append(vertices)
        vertices = numpy.vstack(boneVertices)
        low, high = numpy.minimum(low, vertices.min(axis=0)), numpy.maximum(high, vertices.max(axis=0))
        lengths[bone['latin']] = max_length(vertices)
    triangles = numpy.vstack(allTriangles)
    colors = numpy.vstack(allColors)

    height = high[2] - low[2]
    print(f'bones {len(set(bone["bone"] for bone in data["bones"]))}, triangles {len(triangles)}')
    print(f'height (top of skull to bottom of heel) {height:.0f} mm; width {high[0] - low[0]:.0f}; depth {high[1] - low[1]:.0f}')
    print('long bones, max length mm (right / left), share of height, stature by Bass 1995 (White / Mongoloid)')
    for name in STATURE:
        right = lengths[f'{name} dexter' if name in ('Humerus', 'Radius') else f'{name} dextrum' if name == 'Femur' else f'{name} dextra']
        left = lengths[f'{name} sinister' if name in ('Humerus', 'Radius') else f'{name} sinistrum' if name == 'Femur' else f'{name} sinistra']
        mean = (right + left) / 2
        estimates = ' / '.join(f'{slope * mean / 10 + intercept:.0f}' for slope, intercept in STATURE[name].values())
        print(f'  {name:8s} {right:6.1f} / {left:6.1f}  {mean / height:.3f}  {estimates} cm')

    figure, views = plt.subplots(1, 3, figsize=(15, 9), dpi=110)
    xAxis, yAxis, zAxis = numpy.eye(3)
    draw_view(views[0], triangles, colors, xAxis, zAxis, 'anterior (спереди)')
    draw_view(views[1], triangles, colors, yAxis, zAxis, 'lateralis sinistra (слева)')
    draw_view(views[2], triangles, colors, -xAxis, zAxis, 'posterior (сзади)')
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in REGION_COLORS.values()]
    figure.legend(handles, list(REGION_COLORS), loc='lower center', ncol=5, fontsize=9, frameon=False)
    figure.suptitle(f'skeleton26, этап 1: BodyParts3D 4.0 — {len(set(bone["bone"] for bone in data["bones"]))} костей, '
                    f'{len(triangles)} треугольников, рост {height:.0f} мм', fontsize=11)
    figure.tight_layout(rect=(0, 0.04, 1, 0.96))
    os.makedirs(os.path.dirname(output), exist_ok=True)
    figure.savefig(output)
    print('picture', output)


if __name__ == '__main__':
    main()
