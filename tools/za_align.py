#!/usr/bin/env python3
"""Совмещение Z-Anatomy с skeleton26.

Обе модели происходят из BodyParts3D, но Z-Anatomy переделала кости, поэтому одного подобия
мало (таз и стопа расходятся на 1–1,5 см). Делается так:
  1. Глобальное подобие (масштаб, поворот, сдвиг) по крупным костям, ICP.
  2. Каждая сетка коллекции «1: Skeletal system» относится к той кости skeleton26, к которой ближе
     большинство её вершин; для каждой кости — своё подобие по этим вершинам (ICP).
  3. Точка мягкой ткани переносится смесью преобразований ближайших костей
     (вес обратно квадрату расстояния до кости в пространстве Z-Anatomy).
Проверка — места начала и прикрепления мышц («2: Muscular insertions»): расстояние до костей
skeleton26 до и после.

Использование: python3 tools/za_align.py <Startup.blend>
Выход: data/za_transform.json (глобальное и покостные подобия, невязки)
"""
import collections
import json
import os
import sys

import numpy
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..')
sys.path.insert(0, HERE)
from zanatomy_blend import ZAnatomy  # noqa: E402

PAIRS = {'Sacrum': 'sacrum', 'Mandible': 'mandible', 'Frontal bone': 'frontal_bone', 'Occipital bone': 'occipital_bone'}
for zname, ours in (('Femur', 'femur'), ('Tibia', 'tibia'), ('Fibula', 'fibula'), ('Humerus', 'humerus'),
                    ('Radius', 'radius'), ('Ulna', 'ulna'), ('Hip bone', 'hip_bone'), ('Scapula', 'scapula'),
                    ('Clavicle', 'clavicle'), ('Talus', 'talus'), ('Calcaneus', 'calcaneus'), ('Patella', 'patella')):
    PAIRS[zname + '.l'] = 'left_' + ours
    PAIRS[zname + '.r'] = 'right_' + ours
SKIP_SUFFIX = ('.j', '.i', '.t', '.s', '.g')
NEAREST_BONES = 4


def umeyama(source, target, with_scale=True):
    """Подобие target ≈ scale · source @ rotation + shift."""
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    centered_source, centered_target = source - source_mean, target - target_mean
    covariance = centered_target.T @ centered_source / len(source)
    left, singular, right = numpy.linalg.svd(covariance)
    correction = numpy.eye(3)
    if numpy.linalg.det(left) * numpy.linalg.det(right) < 0:
        correction[2, 2] = -1
    rotation = (left @ correction @ right).T
    scale = 1.0
    if with_scale:
        variance = (centered_source ** 2).sum() / len(source)
        scale = numpy.trace(numpy.diag(singular) @ correction) / variance
    shift = target_mean - scale * source_mean @ rotation
    return scale, rotation, shift


def apply(transform, points):
    scale, rotation, shift = transform
    return scale * points @ rotation + shift


def icp(source, tree, start, iterations=30, with_scale=True):
    transform = start
    for _ in range(iterations):
        moved = apply(transform, source)
        distance, index = tree.query(moved)
        keep = distance < max(0.004, numpy.percentile(distance, 85))
        if keep.sum() < 10:
            break
        transform = umeyama(source[keep], tree.data[index[keep]], with_scale)
    return transform


def bone_points(skeleton, binary):
    result = {}
    for bone in skeleton['bones']:
        parts = []
        for part in bone['mesh']:
            local = numpy.frombuffer(binary, '<i2', part['vertexCount'] * 3, part['vertexOffset']).reshape(-1, 3)
            parts.append(local * skeleton['meshUnit'] + numpy.array(bone['pivot']))
        result[bone['id']] = numpy.vstack(parts)
    return result


class Warp:
    """Перенос точек Z-Anatomy в skeleton26 смесью покостных подобий."""

    def __init__(self, data, za_bone_points):
        self.global_transform = (data['global']['scale'], numpy.array(data['global']['rotation']),
                                 numpy.array(data['global']['shift']))
        self.bones = []
        self.transforms = []
        trees = []
        for bone_id, item in data['bones'].items():
            if bone_id not in za_bone_points:
                continue
            self.bones.append(bone_id)
            self.transforms.append((item['scale'], numpy.array(item['rotation']), numpy.array(item['shift'])))
            trees.append(cKDTree(za_bone_points[bone_id]))
        self.trees = trees
        self.centers = numpy.array([tree.data.mean(axis=0) for tree in trees])

    def __call__(self, points):
        count = len(points)
        # расстояние до каждой кости — только для ближайших по центрам кандидатов
        center_tree = cKDTree(self.centers)
        _, candidates = center_tree.query(points, k=min(24, len(self.bones)))
        distances = numpy.full((count, len(self.bones)), numpy.inf)
        for bone in numpy.unique(candidates):
            rows = numpy.where((candidates == bone).any(axis=1))[0]
            distances[rows, bone] = self.trees[bone].query(points[rows])[0]
        order = numpy.argsort(distances, axis=1)[:, :NEAREST_BONES]
        nearest = numpy.take_along_axis(distances, order, axis=1)
        weights = 1 / numpy.maximum(nearest, 0.002) ** 2
        # кость намного дальше ближайшей не участвует
        weights[nearest > nearest[:, :1] * 3 + 0.01] = 0
        weights /= weights.sum(axis=1, keepdims=True)
        result = numpy.zeros((count, 3))
        for column in range(NEAREST_BONES):
            for bone in numpy.unique(order[:, column]):
                rows = numpy.where(order[:, column] == bone)[0]
                result[rows] += weights[rows, column, None] * apply(self.transforms[bone], points[rows])
        return result


def load_za_bones(za, data, collections_data=None):
    """Точки костей Z-Anatomy, сгруппированные по костям skeleton26 (по сохранённому соответствию)."""
    grouped = collections.defaultdict(list)
    for zname, bone_id in data['objects'].items():
        evaluated = za.evaluated(zname)
        if evaluated is not None:
            grouped[bone_id].append(evaluated[0])
    return {bone_id: numpy.vstack(parts) for bone_id, parts in grouped.items()}


def main():
    za = ZAnatomy(sys.argv[1])
    collections_data = za.collections()
    skeleton = json.load(open(os.path.join(REPO, 'data', 'skeleton.json')))
    binary = open(os.path.join(REPO, skeleton['meshFile']), 'rb').read()
    ours = bone_points(skeleton, binary)
    our_ids = list(ours)
    all_points = numpy.vstack([ours[bone] for bone in our_ids])
    all_labels = numpy.concatenate([numpy.full(len(ours[bone]), index) for index, bone in enumerate(our_ids)])
    all_tree = cKDTree(all_points)

    # 1. глобальное подобие
    pairs = []
    for zname, our_id in PAIRS.items():
        evaluated = za.evaluated(zname)
        pairs.append((evaluated[0], cKDTree(ours[our_id])))
    axes = numpy.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)		# v @ axes = (x, z, -y)
    centers_source = numpy.array([points.mean(axis=0) for points, _ in pairs])
    centers_target = numpy.array([tree.data.mean(axis=0) for _, tree in pairs])
    scale, rotation, shift = umeyama(centers_source @ axes, centers_target)
    transform = (scale, axes @ rotation, shift)
    for _ in range(40):
        source_all, target_all = [], []
        for points, tree in pairs:
            distance, index = tree.query(apply(transform, points))
            keep = distance < max(0.01, numpy.percentile(distance, 90))
            source_all.append(points[keep])
            target_all.append(tree.data[index[keep]])
        transform = umeyama(numpy.vstack(source_all), numpy.vstack(target_all))
    global_transform = transform
    print(f'global scale {transform[0]:.5f}, shift {numpy.round(transform[2], 4).tolist()}')

    # 2. соответствие сеток костей и покостные подобия
    skeletal = za.members('1: Skeletal system', collections_data)
    objects = {}
    grouped = collections.defaultdict(list)
    for zname in sorted(skeletal):
        if zname.endswith(SKIP_SUFFIX):
            continue
        evaluated = za.evaluated(zname)
        if evaluated is None or len(evaluated[0]) < 20:
            continue
        moved = apply(global_transform, evaluated[0])
        distance, index = all_tree.query(moved)
        if numpy.median(distance) > 0.02:
            continue
        label = collections.Counter(all_labels[index].tolist()).most_common(1)[0][0]
        objects[zname] = our_ids[label]
        grouped[our_ids[label]].append(evaluated[0])
    bones = {}
    errors = []
    for bone_id in our_ids:
        if bone_id not in grouped:
            continue
        source = numpy.vstack(grouped[bone_id])
        tree = cKDTree(ours[bone_id])
        small = len(ours[bone_id]) < 400 or len(source) < 200
        local = icp(source, tree, global_transform, with_scale=not small)
        before = tree.query(apply(global_transform, source))[0].mean()
        after = tree.query(apply(local, source))[0].mean()
        # подгонка не должна уводить кость далеко от глобального положения
        drift = numpy.linalg.norm(apply(local, source).mean(axis=0) - apply(global_transform, source).mean(axis=0))
        if after > before or drift > 0.03:
            local, after = global_transform, before
        bones[bone_id] = {'scale': float(local[0]), 'rotation': local[1].tolist(), 'shift': local[2].tolist(),
                          'errorMm': round(float(after) * 1000, 2), 'globalErrorMm': round(float(before) * 1000, 2)}
        errors.append((bone_id, before * 1000, after * 1000))
    print(f'bones fitted {len(bones)} of {len(our_ids)}; Z-Anatomy bone meshes used {len(objects)}')
    errors.sort(key=lambda row: -row[2])
    print('worst after per-bone fit:', [(bone, round(before, 1), round(after, 1)) for bone, before, after in errors[:8]])
    print('mean error: global %.2f mm, per bone %.2f mm' % (numpy.mean([row[1] for row in errors]),
                                                           numpy.mean([row[2] for row in errors])))
    data = {'about': 'Z-Anatomy (м, x влево, y назад, z вверх) -> skeleton26 (м): p = scale * v @ rotation + shift; '
                     'точка мягкой ткани — смесь подобий ближайших костей (tools/za_align.py, класс Warp)',
            'global': {'scale': float(global_transform[0]), 'rotation': global_transform[1].tolist(),
                       'shift': global_transform[2].tolist()},
            'bones': bones, 'objects': objects}

    # 3. проверка по местам прикрепления мышц
    za_bones = load_za_bones(za, data)
    warp = Warp(data, za_bones)
    insertions = za.members('2: Muscular insertions', collections_data)
    global_distance, warp_distance = [], []
    for zname in sorted(insertions):
        evaluated = za.evaluated(zname)
        if evaluated is None:
            continue
        points = evaluated[0]
        global_distance.append(all_tree.query(apply(global_transform, points))[0])
        warp_distance.append(all_tree.query(warp(points))[0])
    global_distance = numpy.concatenate(global_distance) * 1000
    warp_distance = numpy.concatenate(warp_distance) * 1000
    print('insertions to bone surface, mm: global median %.2f p90 %.2f; warp median %.2f p90 %.2f' % (
        numpy.median(global_distance), numpy.percentile(global_distance, 90),
        numpy.median(warp_distance), numpy.percentile(warp_distance, 90)))
    data['check'] = {'insertionsMedianMm': {'global': round(float(numpy.median(global_distance)), 2),
                                            'warp': round(float(numpy.median(warp_distance)), 2)},
                     'insertionsP90Mm': {'global': round(float(numpy.percentile(global_distance, 90)), 2),
                                         'warp': round(float(numpy.percentile(warp_distance, 90)), 2)}}
    json.dump(data, open(os.path.join(REPO, 'data', 'za_transform.json'), 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
