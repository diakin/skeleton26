#!/usr/bin/env python3
"""Совмещение Z-Anatomy с skeleton26.

Обе модели происходят из BodyParts3D, но Z-Anatomy переделала кости: одно подобие оставляет
расхождение 1–1,5 см (таз, стопа), голень Z-Anatomy на 6–7 % короче. Делается так:
  1. Глобальное подобие (масштаб, поворот, сдвиг) по крупным костям, ICP.
  2. Сетки коллекции «1: Skeletal system» сопоставляются с костями skeleton26 по названию
     (target_id); рёберные хрящи I–VII — с рёберными хрящами слоя BodyParts3D (data/soft.json).
     Для каждой кости: у вытянутых — растяжение вдоль главной оси до длины кости skeleton26, затем
     подобие (ICP с соответствиями в обе стороны), см. fit_bone.
  3. Точка мягкой ткани переносится плавной смесью преобразований ближайших костей и досдвигается
     полем остаточных сдвигов у поверхности костей (класс Warp).
Проверка — места начала и прикрепления мышц («2: Muscular insertions»), в data/za_transform.json
(check): а) все точки — расстояние до костей skeleton26 (с той же величиной внутри самой Z-Anatomy);
б) точки, лежащие в Z-Anatomy на кости, — расстояние до той же поверхности skeleton26.

Использование: python3 tools/za_align.py <Startup.blend>
Выход: data/za_transform.json (глобальное и покостные преобразования, невязки, проверка)
"""
import collections
import json
import os
import re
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

ORDINAL = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth',
           'eleventh', 'twelfth']
FINGER = {'first': 'thumb', 'second': 'index_finger', 'third': 'middle_finger', 'fourth': 'ring_finger',
          'fifth': 'little_finger'}
TOE = {'first': 'big_toe', 'second': 'second_toe', 'third': 'third_toe', 'fourth': 'fourth_toe',
       'fifth': 'little_toe'}
CARPAL = {'Capitate bone': 'capitate', 'Hamate bone': 'hamate', 'Lunate bone': 'lunate', 'Pisiform bone': 'pisiform',
          'Scaphoid bone': 'scaphoid', 'Trapezium bone': 'trapezium', 'Trapezoid bone': 'trapezoid',
          'Triquetrum bone': 'triquetral'}
SIDED = {'Calcaneus': 'calcaneus', 'Clavicle': 'clavicle', 'Cuboid bone': 'cuboid_bone', 'Femur': 'femur',
         'Fibula': 'fibula', 'Hip bone': 'hip_bone', 'Humerus': 'humerus', 'Patella': 'patella', 'Radius': 'radius',
         'Scapula': 'scapula', 'Talus': 'talus', 'Tibia': 'tibia', 'Ulna': 'ulna',
         'Intermediate cuneiform bone': 'intermediate_cuneiform_bone',
         'Lateral cuneiform bone': 'lateral_cuneiform_bone', 'Medial cuneiform bone': 'medial_cuneiform_bone',
         'Parietal bone': 'parietal_bone', 'Temporal bone': 'temporal_bone', 'Maxilla': 'maxilla',
         'Lacrimal bone': 'lacrimal_bone', 'Nasal bone': 'nasal_bone', 'Palatine bone': 'palatine_bone',
         'Zygomatic bone': 'zygomatic_bone', 'Inferior nasal concha bone': 'inferior_nasal_concha'}
UNSIDED = {'Sacrum': 'sacrum', 'Coccyx': 'coccyx', 'Frontal bone': 'frontal_bone', 'Occipital bone': 'occipital_bone',
           'Sphenoid bone': 'sphenoid_bone', 'Mandible': 'mandible', 'Vomer': 'vomer', 'Hyoid bone': 'hyoid_bone',
           'Manubrium of sternum': 'manubrium', 'Body of sternum': 'body_of_sternum', 'Atlas (C1)': 'atlas',
           'Axis (C2)': 'axis'}
REGION = {'C': 'cervical', 'T': 'thoracic', 'L': 'lumbar'}
# рёберные хрящи: в skeleton26 это структуры слоя BodyParts3D (data/soft.json), а не кости
CARTILAGE_PREFIX = 'cartilage:'


def target_id(zname):
    """Название сетки кости Z-Anatomy -> кость skeleton26 (или рёберный хрящ BodyParts3D); None — нет пары.

    Не сопоставляются: зубы, пазухи, хрящи носа и гортани, слуховые косточки — их нет среди костей skeleton26.
    """
    base, side = zname, None
    if zname.endswith(('.l', '.r')):
        base, side = zname[:-2], 'left' if zname.endswith('.l') else 'right'
    if side is None:
        if base in UNSIDED:
            return UNSIDED[base]
        match = re.fullmatch(r'Vertebra ([CTL])(\d+)', base)
        if match:
            return f'{ORDINAL[int(match.group(2)) - 1]}_{REGION[match.group(1)]}_vertebra'
        if base.endswith('cells of ethmoid bone'):
            return 'ethmoid'
        return None
    if base.endswith('cells of ethmoid bone'):
        return 'ethmoid'
    if base in SIDED:
        return f'{side}_{SIDED[base]}'
    if base in CARPAL:
        return f'{side}_{CARPAL[base]}'
    if base == 'Navicular bone':
        return f'navicular_bone_of_{side}_foot'
    match = re.fullmatch(r'(\w+) rib', base)
    if match and match.group(1).lower() in ORDINAL:
        return f'{side}_{match.group(1).lower()}_rib'
    match = re.fullmatch(r'Costal cartilage of (\w+) rib', base)
    if match:
        return f'{CARTILAGE_PREFIX}{side}_{match.group(1)}_costal_cartilage'
    match = re.fullmatch(r'(\w+) (metacarpal|metatarsal) bone', base)
    if match:
        return f'{side}_{match.group(1).lower()}_{match.group(2)}_bone'
    match = re.fullmatch(r'(Proximal|Middle|Distal) phalanx of (\w+) finger of (hand|foot)', base)
    if match:
        digit = (FINGER if match.group(3) == 'hand' else TOE)[match.group(2)]
        return f'{match.group(1).lower()}_phalanx_of_{side}_{digit}'
    if base == 'Sesamoid bones of foot':
        return f'sesamoid_bone_of_{side}_foot'		# делится на медиальную и латеральную в main()
    return None


def components(verts, faces):
    """Связные части сетки: список массивов номеров вершин."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    rows, cols = [], []
    for face in faces:
        for corner in range(len(face)):
            rows.append(face[corner])
            cols.append(face[(corner + 1) % len(face)])
    graph = coo_matrix((numpy.ones(len(rows)), (rows, cols)), shape=(len(verts), len(verts)))
    count, labels = connected_components(graph, directed=False)
    return [numpy.where(labels == label)[0] for label in range(count)]


def soft_points(names):
    """Вершины структур слоя BodyParts3D (data/soft.json) в положении покоя."""
    soft = json.load(open(os.path.join(REPO, 'data', 'soft.json')))
    binary = open(os.path.join(REPO, soft['meshFile']), 'rb').read()
    result = {}
    for item in soft['structures']:
        if item['id'] in names:
            mesh = item['mesh']
            local = numpy.frombuffer(binary, '<i2', mesh['vertexCount'] * 3, mesh['vertexOffset']).reshape(-1, 3)
            result[item['id']] = local * soft['unit'] + numpy.array(item['center'])
    return result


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


def stretch_points(stretch, points):
    """Растяжение вдоль оси: (центр, единичная ось, множитель), в координатах Z-Anatomy."""
    center, axis, factor = stretch
    along = (points - center) @ axis
    return points + (factor - 1) * along[:, None] * axis


def apply(transform, points):
    """transform — (масштаб, поворот, сдвиг) или (масштаб, поворот, сдвиг, растяжение либо None):
    сначала растяжение вдоль оси кости, потом подобие."""
    if len(transform) == 4 and transform[3] is not None:
        points = stretch_points(transform[3], points)
    scale, rotation, shift = transform[:3]
    return scale * points @ rotation + shift


def icp_two_way(source, tree, start, iterations=60, with_scale=True):
    """ICP с соответствиями в обе стороны: к каждой вершине Z-Anatomy ближайшая точка кости skeleton26
    и к каждой точке кости — ближайшая вершина Z-Anatomy. Односторонний ICP на длинной тонкой кости
    может сдвинуть сетку вдоль оси почти без роста невязки; обратные пары держат концы кости."""
    transform = start
    target = tree.data
    for _ in range(iterations):
        moved = apply(transform, source)
        forward_distance, forward_index = tree.query(moved)
        backward_distance, backward_index = cKDTree(moved).query(target)
        keep_forward = forward_distance < max(0.004, numpy.percentile(forward_distance, 90))
        keep_backward = backward_distance < max(0.004, numpy.percentile(backward_distance, 90))
        if keep_forward.sum() + keep_backward.sum() < 10:
            break
        transform = umeyama(numpy.vstack([source[keep_forward], source[backward_index[keep_backward]]]),
                            numpy.vstack([target[forward_index[keep_forward]], target[keep_backward]]), with_scale)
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


BLEND = 0.008			# ширина смеси преобразований соседних костей, м
RESIDUAL_SIGMA = 0.004		# поле остаточных сдвигов: сглаживание по поверхности кости, м
RESIDUAL_FADE = 0.02		# и затухание при удалении от кости, м
ON_SURFACE = 0.0015		# проверка: точка лежит на кости Z-Anatomy


def load_targets(skeleton=None):
    """Поверхности skeleton26, к которым подгоняются кости Z-Anatomy: кости и рёберные хрящи BodyParts3D."""
    if skeleton is None:
        skeleton = json.load(open(os.path.join(REPO, 'data', 'skeleton.json')))
    binary = open(os.path.join(REPO, skeleton['meshFile']), 'rb').read()
    targets = bone_points(skeleton, binary)
    soft = json.load(open(os.path.join(REPO, 'data', 'soft.json')))
    cartilages = {item['id'] for item in soft['structures'] if item['id'].endswith('_costal_cartilage')}
    targets.update({CARTILAGE_PREFIX + key: value for key, value in soft_points(cartilages).items()})
    return targets


class Warp:
    """Перенос точек Z-Anatomy в skeleton26.

    1. Смесь покостных преобразований (растяжение вдоль оси + подобие): вес кости
       exp(-(d - d_ближайшей) / BLEND), где d — расстояние до сетки кости Z-Anatomy; берутся четыре
       ближайшие кости. Веса меняются плавно, поэтому связка между костями с разными
       преобразованиями растягивается равномерно, а не скачком.
    2. Поле остаточных сдвигов: после смеси поверхности костей двух моделей ещё расходятся на 1–4 мм
       (кости Z-Anatomy переделаны, у суставов смешиваются преобразования соседних костей). Для каждой
       вершины кости Z-Anatomy после смеси — сдвиг к ближайшей точке кости skeleton26, для каждой
       точки кости skeleton26 — от ближайшей перенесённой вершины; поле сглаживается (RESIDUAL_SIGMA)
       и затухает при удалении от кости (RESIDUAL_FADE).
    """

    def __init__(self, data, za_bone_points, targets=None):
        self.global_transform = (data['global']['scale'], numpy.array(data['global']['rotation']),
                                 numpy.array(data['global']['shift']))
        self.blend_width = data.get('blend', {}).get('width', BLEND)
        self.bones = []
        self.transforms = []
        trees = []
        for bone_id, item in data['bones'].items():
            if bone_id not in za_bone_points:
                continue
            stretch = item.get('stretch')
            transform = (item['scale'], numpy.array(item['rotation']), numpy.array(item['shift']),
                         (numpy.array(stretch['center']), numpy.array(stretch['axis']), stretch['factor'])
                         if stretch else None)
            self.bones.append(bone_id)
            self.transforms.append(transform)
            trees.append(cKDTree(za_bone_points[bone_id]))
        self.trees = trees
        self.centers = numpy.array([tree.data.mean(axis=0) for tree in trees])
        self.field = None
        residual = data.get('residual')
        if residual:
            if targets is None:
                targets = load_targets()
            self.sigma, self.fade = residual['sigma'], residual['fade']
            locations, vectors = [], []
            for bone_id, tree in zip(self.bones, trees):
                moved = self.blend(tree.data)
                target = targets[bone_id]
                _, forward = cKDTree(target).query(moved)
                _, backward = cKDTree(moved).query(target)
                locations += [moved, moved[backward]]
                vectors += [target[forward] - moved, target - moved[backward]]
            self.field = (cKDTree(numpy.vstack(locations)), numpy.vstack(vectors))

    def blend(self, points):
        count = len(points)
        # расстояние до каждой кости — только для ближайших по центрам кандидатов
        _, candidates = cKDTree(self.centers).query(points, k=min(24, len(self.bones)))
        distances = numpy.full((count, len(self.bones)), numpy.inf)
        for bone in numpy.unique(candidates):
            rows = numpy.where((candidates == bone).any(axis=1))[0]
            distances[rows, bone] = self.trees[bone].query(points[rows])[0]
        order = numpy.argsort(distances, axis=1)[:, :NEAREST_BONES]
        nearest = numpy.take_along_axis(distances, order, axis=1)
        weights = numpy.exp(-(nearest - nearest[:, :1]) / self.blend_width)
        weights[weights < 1e-4] = 0
        weights /= weights.sum(axis=1, keepdims=True)
        result = numpy.zeros((count, 3))
        for column in range(NEAREST_BONES):
            for bone in numpy.unique(order[:, column]):
                rows = numpy.where((order[:, column] == bone) & (weights[:, column] > 0))[0]
                if len(rows):
                    result[rows] += weights[rows, column, None] * apply(self.transforms[bone], points[rows])
        return result

    def __call__(self, points):
        moved = self.blend(points)
        if self.field is None:
            return moved
        tree, vectors = self.field
        distance, index = tree.query(moved, k=48)
        weights = numpy.exp(-(distance / self.sigma) ** 2 / 2)
        shift = (weights[..., None] * vectors[index]).sum(axis=1) / numpy.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        return moved + shift * numpy.exp(-(distance[:, :1] / self.fade) ** 2)


def object_parts(za, zname, target):
    """Точки сетки Z-Anatomy по целям: {цель: точки}. Сетка «Sesamoid bones of foot» делится на связные
    части, части — на медиальную и латеральную по сохранённому номеру части."""
    evaluated = za.evaluated(zname)
    if evaluated is None:
        return {}
    if isinstance(target, str):
        return {target: evaluated[0]}
    parts = components(*evaluated)
    return {key: numpy.vstack([evaluated[0][parts[number]] for number in numbers]) for key, numbers in target.items()}


def load_za_bones(za, data, collections_data=None):
    """Точки костей Z-Anatomy, сгруппированные по костям skeleton26 (по сохранённому соответствию)."""
    grouped = collections.defaultdict(list)
    for zname, target in data['objects'].items():
        for key, points in object_parts(za, zname, target).items():
            grouped[key].append(points)
    return {key: numpy.vstack(parts) for key, parts in grouped.items()}


def two_way_error(points, tree, target_tree):
    """Средняя невязка в обе стороны: от сетки Z-Anatomy до кости и от кости до сетки."""
    return (tree.query(points)[0].mean() + cKDTree(points).query(target_tree.data)[0].mean()) / 2


ELONGATED = 2.0		# кость вытянута, если главная полуось сетки больше следующей вдвое
STRETCH_LIMIT = 0.15		# растяжение вдоль оси — не больше чем на 15 %


def robust_extent(values):
    return numpy.percentile(values, 99.5) - numpy.percentile(values, 0.5)


def fit_bone(source, target, global_transform, small):
    """Преобразование одной кости: (масштаб, поворот, сдвиг, растяжение) и невязка в обе стороны.

    У вытянутых костей (длинные кости, рёбра, ключица, плюсневые, фаланги) длина в двух моделях
    различается сильнее толщины (голень Z-Anatomy на 6–7 % короче), поэтому сначала сетка Z-Anatomy
    растягивается вдоль главной оси кости до длины кости skeleton26, потом подбирается подобие (ICP с
    соответствиями в обе стороны) — из глобального положения и из положения с совмещёнными центрами,
    берётся лучшее. У мелких костей подобие без масштаба."""
    tree = cKDTree(target)
    centered_target = target - target.mean(axis=0)
    _, singular, axes = numpy.linalg.svd(centered_target, full_matrices=False)
    stretch = None
    if singular[0] > ELONGATED * singular[1]:
        axis = axes[0]
        moved = apply(global_transform, source)
        factor = robust_extent(centered_target @ axis) / robust_extent((moved - moved.mean(axis=0)) @ axis)
        if 0.01 < abs(factor - 1) < STRETCH_LIMIT:
            za_axis = global_transform[1] @ axis		# направление в координатах Z-Anatomy
            stretch = (source.mean(axis=0), za_axis / numpy.linalg.norm(za_axis), float(factor))
    stretched = stretch_points(stretch, source) if stretch else source
    moved = apply(global_transform, stretched)
    centered = (global_transform[0], global_transform[1],
                global_transform[2] + target.mean(axis=0) - moved.mean(axis=0))
    best, best_error = global_transform, two_way_error(moved, tree, tree)
    for start in (global_transform, centered):
        local = icp_two_way(stretched, tree, start, with_scale=not small)
        error = two_way_error(apply(local, stretched), tree, tree)
        if error < best_error:
            best, best_error = local, error
    return best + (stretch,), best_error


def main():
    za = ZAnatomy(sys.argv[1])
    collections_data = za.collections()
    skeleton = json.load(open(os.path.join(REPO, 'data', 'skeleton.json')))
    binary = open(os.path.join(REPO, skeleton['meshFile']), 'rb').read()
    ours = bone_points(skeleton, binary)
    our_ids = list(ours)
    all_points = numpy.vstack([ours[bone] for bone in our_ids])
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

    # 2. соответствие сеток костей по названию и покостные подобия
    targets = load_targets(skeleton)
    skeletal = za.members('1: Skeletal system', collections_data)
    objects = {}
    unmatched = []
    grouped = collections.defaultdict(list)
    for zname in sorted(skeletal):
        if zname.endswith(SKIP_SUFFIX):
            continue
        evaluated = za.evaluated(zname)
        if evaluated is None or len(evaluated[0]) < 20:
            continue
        target = target_id(zname)
        if target is None or (target not in targets and not target.startswith('sesamoid_bone_of_')):
            unmatched.append(zname)
            continue
        if target.startswith('sesamoid_bone_of_'):
            # две сесамовидные кости в одной сетке: каждая связная часть — к ближайшей из двух
            # (стопа Z-Anatomy до покостной подгонки сдвинута, поэтому не по близости, а по порядку от
            # средней линии: медиальная ближе к ней)
            parts = components(*evaluated)
            if len(parts) != 2:
                raise SystemExit(f'{zname}: expected 2 parts, got {len(parts)}')
            offsets = [abs(apply(global_transform, evaluated[0][part]).mean(axis=0)[0]) for part in parts]
            medial = int(numpy.argmin(offsets))
            objects[zname] = {target + '_medial': [medial], target + '_lateral': [1 - medial]}
        else:
            objects[zname] = target
        for key, points in object_parts(za, zname, objects[zname]).items():
            grouped[key].append(points)
    print('Z-Anatomy bone meshes without a pair:', unmatched)
    bones = {}
    errors = []
    for bone_id in targets:
        if bone_id not in grouped:
            continue
        source = numpy.vstack(grouped[bone_id])
        target = targets[bone_id]
        small = len(target) < 400 or len(source) < 200
        tree = cKDTree(target)
        before = two_way_error(apply(global_transform, source), tree, tree)
        local, after = fit_bone(source, target, global_transform, small)
        bones[bone_id] = {'scale': float(local[0]), 'rotation': local[1].tolist(), 'shift': local[2].tolist(),
                          'errorMm': round(float(after) * 1000, 2), 'globalErrorMm': round(float(before) * 1000, 2)}
        if local[3] is not None:
            bones[bone_id]['stretch'] = {'center': local[3][0].tolist(), 'axis': local[3][1].tolist(),
                                         'factor': round(local[3][2], 5)}
        errors.append((bone_id, before * 1000, after * 1000))
    print(f'bones fitted {len(bones)} (of them costal cartilages '
          f'{sum(key.startswith(CARTILAGE_PREFIX) for key in bones)}); Z-Anatomy bone meshes used {len(objects)}')
    print('our bones without a Z-Anatomy pair:', [bone for bone in our_ids if bone not in bones])
    errors.sort(key=lambda row: -row[2])
    print('worst after per-bone fit:', [(bone, round(float(before), 1), round(float(after), 1)) for bone, before, after in errors[:8]])
    print('mean error: global %.2f mm, per bone %.2f mm' % (numpy.mean([row[1] for row in errors]),
                                                           numpy.mean([row[2] for row in errors])))
    data = {'about': 'Z-Anatomy (м, x влево, y назад, z вверх) -> skeleton26 (м): p = scale * v @ rotation + shift; '
                     'точка мягкой ткани — смесь (подобие + поле остаточных сдвигов) ближайших костей '
                     '(tools/za_align.py, класс Warp); ключ «cartilage:…» — рёберный хрящ BodyParts3D из data/soft.json',
            'global': {'scale': float(global_transform[0]), 'rotation': global_transform[1].tolist(),
                       'shift': global_transform[2].tolist()},
            'blend': {'width': BLEND},
            'residual': {'sigma': RESIDUAL_SIGMA, 'fade': RESIDUAL_FADE},
            'bones': bones, 'objects': objects}

    # 3. проверка по местам прикрепления мышц («2: Muscular insertions»)
    za_bones = load_za_bones(za, data)
    rigid_data = {key: value for key, value in data.items() if key != 'residual'}
    warps = (('global', lambda points: apply(global_transform, points)),
             ('perBone', Warp(rigid_data, za_bones)),
             ('perBoneResidual', Warp(data, za_bones, targets)))
    insertions = [za.evaluated(zname) for zname in sorted(za.members('2: Muscular insertions', collections_data))]
    insertions = [evaluated[0] for evaluated in insertions if evaluated is not None]
    # а) все точки — расстояние до костей skeleton26. Часть мест прикрепления и в самой Z-Anatomy лежит
    #    не на кости (рёберные хрящи, мембраны, апоневрозы), поэтому эта мерка не опускается ниже той
    #    же величины внутри Z-Anatomy
    za_paired = numpy.vstack([points for key, points in za_bones.items() if not key.startswith(CARTILAGE_PREFIX)])
    floor = numpy.concatenate([cKDTree(za_paired).query(points)[0] for points in insertions]) * 1000
    check = {'allPointsToBones': {'zAnatomyItself': summary(floor)}}
    for label, warp in warps:
        check['allPointsToBones'][label] = summary(
            numpy.concatenate([all_tree.query(warp(points))[0] for points in insertions]) * 1000)
    # б) точки, которые в Z-Anatomy лежат на кости или рёберном хряще (ближе 1,5 мм к сетке с парой), —
    #    расстояние до костей и рёберных хрящей skeleton26 после переноса
    za_surface = cKDTree(numpy.vstack(list(za_bones.values())))
    on_surface = numpy.vstack([points[za_surface.query(points)[0] < ON_SURFACE] for points in insertions])
    target_tree = cKDTree(numpy.vstack(list(targets.values())))
    check['onBonePoints'] = {'count': int(len(on_surface)), 'of': int(sum(len(points) for points in insertions))}
    for label, warp in warps:
        check['onBonePoints'][label] = summary(target_tree.query(warp(on_surface))[0] * 1000)
    for name, values in check.items():
        print(name, json.dumps(values))
    data['check'] = check
    json.dump(data, open(os.path.join(REPO, 'data', 'za_transform.json'), 'w'), indent=1, ensure_ascii=False)


def summary(distances_mm):
    return {'medianMm': round(float(numpy.median(distances_mm)), 2),
            'p90Mm': round(float(numpy.percentile(distances_mm, 90)), 2),
            'p99Mm': round(float(numpy.percentile(distances_mm, 99)), 2),
            'over3MmPercent': round(float((distances_mm > 3).mean() * 100), 1),
            'over6MmPercent': round(float((distances_mm > 6).mean() * 100), 1)}


if __name__ == '__main__':
    main()
