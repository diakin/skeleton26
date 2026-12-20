#!/usr/bin/env python3
"""
skeleton26: перенос структур BodyParts3D 3.0, которых нет в 4.0, на скелет BodyParts3D 4.0.

В выпуске 4.0 (2013) скелет туловища изменён и многие части сдвинуты, а часть мышц выпуска 3.0
(2011) в него не вошла: широчайшая мышца спины, мышцы брюшной стенки, квадратная мышца поясницы,
многораздельная, жевательная, височная, мимические и др. Обе версии — одна база BodyParts3D под
CC BY 4.0 (README_e.html выпуска 3.0 и 4.0). Здесь сетки 3.0 переносятся в координаты 4.0.

Использование:
    python3 tools/bp3d30_align.py <каталог BodyParts3D 4.0> <каталог BodyParts3D 3.0>

Каталог 4.0 — как у build_soft.py (isa_BP3D_4.0_obj_99/, isa_element_parts.txt). Каталог 3.0 —
содержимое BodyParts3D_3.0_obj_99.zip и parts_list_e.txt
(https://dbarchive.biosciencedbc.jp/data/bodyparts3d/20110915/).

Как переносится:
  1. Опоры — структуры, которые есть в обеих версиях: кости skeleton26 (data/bones.json), рёберные
     хрящи I–VII и мышцы с тем же понятием FMA. Для каждой — подобие (масштаб, поворот, сдвиг) ICP с
     соответствиями в обе стороны из положения с совмещёнными центрами; у мелких — без масштаба.
     Мышцы нужны как опоры потому, что брюшная стенка далеко от костей: по одним костям наружная косая
     мышца переносится с невязкой 5 мм, хуже, чем без переноса (3 мм).
  2. Точка мягкой ткани — плавная смесь преобразований четырёх ближайших опор (вес
     exp(-(d - d_ближайшей) / BLEND), d — расстояние до опоры 3.0) и досдвиг полем остаточных сдвигов
     у поверхности опор.
Проверка — отложенные мышцы (каждая третья общая мышца по списку): перенос строится без них, сетка
3.0 после переноса сравнивается с сеткой 4.0 того же понятия (средняя невязка в обе стороны). Для
сравнения — та же невязка после лучшего жёсткого совмещения самой мышцы (ICP): это нижняя граница,
расхождение формы мышцы между версиями.

Выход: data/bp3d30_transform.json (преобразования опор, невязки, проверка). build_soft.py со вторым
аргументом (каталог 3.0) берёт из 3.0 недостающие структуры (функция supplement).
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

BLEND = 0.008			# ширина смеси преобразований соседних костей, м
NEAREST_BONES = 4
RESIDUAL_SIGMA = 0.004		# поле остаточных сдвигов: сглаживание, м
RESIDUAL_FADE = 0.02		# и затухание при удалении от кости, м
SMALL_BONE = 0.03		# кость меньше 3 см по наибольшему размеру — подобие без масштаба
OBJ_DIR_30 = 'BodyParts3D_3.0_obj_99'
OBJ_DIR_40 = 'isa_BP3D_4.0_obj_99'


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
    return numpy.array(vertices, dtype=numpy.float64) / 1000.0, numpy.array(faces, dtype=numpy.int64)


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


def two_way_error(points, target_tree):
    return (target_tree.query(points)[0].mean() + cKDTree(points).query(target_tree.data)[0].mean()) / 2


def icp_two_way(source, tree, start, with_scale, iterations=60):
    """ICP с парами в обе стороны: к вершине 3.0 — ближайшая точка 4.0 и к точке 4.0 — ближайшая
    вершина 3.0 (односторонний ICP сдвигает длинную кость вдоль оси почти без роста невязки)."""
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


def fit_bone(source, target):
    tree = cKDTree(target)
    start = (1.0, numpy.eye(3), target.mean(axis=0) - source.mean(axis=0))
    small = (target.max(axis=0) - target.min(axis=0)).max() < SMALL_BONE
    best, best_error = start, two_way_error(apply(start, source), tree)
    local = icp_two_way(source, tree, start, with_scale=not small)
    error = two_way_error(apply(local, source), tree)
    if error < best_error:
        best, best_error = local, error
    return best, best_error


def elements_40(root):
    elements = collections.defaultdict(list)
    names = {}
    with open(os.path.join(root, 'isa_element_parts.txt')) as source:
        next(source)
        for line in source:
            concept, name, element = line.rstrip('\n').split('\t')
            elements[concept].append(element)
            names[concept] = name
    return elements, names


def names_30(root):
    with open(os.path.join(root, 'parts_list_e.txt')) as source:
        next(source)
        return dict(line.rstrip('\n').split('\t')[:2] for line in source if '\t' in line)


def mesh_40(root, elements):
    parts = [read_obj(os.path.join(root, OBJ_DIR_40, element + '.obj'))[0] for element in elements]
    return numpy.vstack(parts)


MUSCLE_WORD = re.compile(r'(muscle|dorsi|major|minor|abdominis|deltoid|biceps|triceps|gluteus|vastus|oblique|'
                         r'serratus|trapezius|pectoralis|teres|rhomboid|soleus|gastrocnemius|longus|brevis|magnus|'
                         r'femoris|brachii|platysma|diaphragm|psoas|iliacus|sartorius|gracilis|pectineus|'
                         r'supinator|anconeus|piriformis|obturator|gemellus|popliteus|plantaris|scalene|'
                         r'splenius|semispinalis|longissimus|iliocostalis|rotatores|levator|sternocleidomastoid|'
                         r'interossei|interosseous|lumbrical|hyoid|digastric|stylohyoid|mylohyoid|genio|'
                         r'intercostal|tibialis|peroneus|fibularis|extensor|flexor|abductor|adductor|opponens|'
                         r'pronator|brachialis|brachioradialis|coracobrachialis|subscapularis|spinatus|'
                         r'quadratus|tensor|\bcapitis\b|\bcolli\b|\bcervicis\b|\bthoracis\b|\blumborum\b)')
HEART = re.compile(r'(papillary|cardiac|coronary|ventricle|atrium|nsn|colliculus|brachium|gyrus)')


def anchor_pairs(root40, root30):
    """{понятие FMA: (точки 3.0, точки 4.0)} — опоры: кости skeleton26, рёберные хрящи I–VII и мышцы,
    у которых в 3.0 есть сетка того же понятия FMA (мышцы — не больше четырёх сеток 4.0)."""
    elements, _ = elements_40(root40)
    pairs = bone_pairs(root40, root30, elements)
    for fma, english in names_30(root30).items():
        path = os.path.join(root30, OBJ_DIR_30, fma + '.obj')
        if fma in pairs or fma not in elements or len(elements[fma]) > 4 or not os.path.exists(path):
            continue
        if MUSCLE_WORD.search(english) and not HEART.search(english):
            pairs[fma] = (read_obj(path)[0], mesh_40(root40, elements[fma]))
    return pairs


def bone_pairs(root40, root30, elements):
    """{понятие FMA: (точки 3.0, точки 4.0)} — кости skeleton26 и рёберные хрящи I–VII 4.0."""
    pairs = {}
    entries = json.load(open(os.path.join(REPO, 'data', 'bones.json')))['bones']
    targets = [(entry['fma'], entry['meshes']) for entry in entries]
    _, names40 = elements_40(root40)
    targets += [(concept, elements[concept]) for concept, name in names40.items()
                if concept in elements and re.match(r'^(left|right) (first|second|third|fourth|fifth|sixth|seventh) '
                                                     r'costal cartilage$', name)]
    for fma, meshes in targets:
        path = os.path.join(root30, OBJ_DIR_30, fma + '.obj')
        if os.path.exists(path):
            pairs[fma] = (read_obj(path)[0], mesh_40(root40, meshes))
    return pairs


class Warp:
    """Перенос точек 3.0 в координаты 4.0: смесь покостных подобий и поле остаточных сдвигов."""

    def __init__(self, transforms, pairs):
        self.keys = sorted(transforms)
        self.transforms = [transforms[key] for key in self.keys]
        self.trees = [cKDTree(pairs[key][0]) for key in self.keys]
        self.centers = numpy.array([tree.data.mean(axis=0) for tree in self.trees])
        locations, vectors = [], []
        for key, tree in zip(self.keys, self.trees):
            moved = self.blend(tree.data)
            target = pairs[key][1]
            _, forward = cKDTree(target).query(moved)
            _, backward = cKDTree(moved).query(target)
            locations += [moved, moved[backward]]
            vectors += [target[forward] - moved, target - moved[backward]]
        self.field = (cKDTree(numpy.vstack(locations)), numpy.vstack(vectors))

    def blend(self, points):
        count = len(points)
        _, candidates = cKDTree(self.centers).query(points, k=min(24, len(self.keys)))
        distances = numpy.full((count, len(self.keys)), numpy.inf)
        for bone in numpy.unique(candidates):
            rows = numpy.where((candidates == bone).any(axis=1))[0]
            distances[rows, bone] = self.trees[bone].query(points[rows])[0]
        order = numpy.argsort(distances, axis=1)[:, :NEAREST_BONES]
        nearest = numpy.take_along_axis(distances, order, axis=1)
        weights = numpy.exp(-(nearest - nearest[:, :1]) / BLEND)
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
        tree, vectors = self.field
        distance, index = tree.query(moved, k=48)
        weights = numpy.exp(-(distance / RESIDUAL_SIGMA) ** 2 / 2)
        shift = (weights[..., None] * vectors[index]).sum(axis=1) / numpy.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        return moved + shift * numpy.exp(-(distance[:, :1] / RESIDUAL_FADE) ** 2)


def load_warp(root40, root30):
    data = json.load(open(os.path.join(REPO, 'data', 'bp3d30_transform.json')))
    pairs = anchor_pairs(root40, root30)
    transforms = {key: (item['scale'], numpy.array(item['rotation']), numpy.array(item['shift']))
                  for key, item in data['anchors'].items() if key in pairs}
    return Warp(transforms, pairs)


# Структуры 3.0, которых нет в 4.0 (понятие FMA и название не встречаются в 4.0), — только опорно-
# двигательный аппарат. Выбор — по названию понятия; что дублирует сетки 4.0 (головки и брюшки мышц,
# которые в 4.0 есть целиком), отбрасывается по геометрии в supplement().
SUPPLEMENT_PATTERN = re.compile(
    r'(muscle|muscles|dorsi|oblique|abdominis|lumborum|multifidus|spinalis|temporalis|pterygoid|masseter|'
    r'buccinator|zygomaticus|risorius|mentalis|procerus|nasalis|frontalis|occipitalis|temporoparietalis|'
    r'corrugator|depressor|levator|orbicularis|digastric|epicranius|inguinal ligament|interossei|'
    r'intertransversarius|interspinales|extensor|flexor|longus colli|intervertebral disk|costal cartilage|'
    r'nasal cartilages)')
NOT_MUSCULOSKELETAL = re.compile(r'(papillary|cardiac|coronary|ventricle|nsn|gyrus|gyri|capsule|plexus)')
HOLD_OUT_EVERY = 3
# группы 3.0, которые в 4.0 есть по отдельности (по сторонам или как одна мышца)
COVERED_SETS = {'set of interspinales thoracis': 'interspinalis thoracis',
                'set of lateral lumbar intertransversarius muscles': 'lateral lumbar intertransversarius',
                'set of medial lumbar intertransversarius muscles': 'medial lumbar intertransversarius'}


def covered_by_40(english, names40):
    """Название целого из 4.0, которое уже содержит эту структуру 3.0, или None.

    Головки, брюшки и части мышц 3.0, у которых в 4.0 есть вся мышца той же стороны (головки
    локтевого разгибателя запястья и поверхностного сгибателя пальцев, глубокая головка короткого
    сгибателя большого пальца, брюшки двубрюшной мышцы); группы из COVERED_SETS. Проверено по геометрии:
    у таких структур после переноса 44–95 % вершин лежит ближе 3 мм к этой мышце 4.0.
    Геометрией одной это не решить: мимические мышцы под платизмой и внутренняя косая под наружной
    тоже лежат вплотную к сетке 4.0, но их в 4.0 нет."""
    match = re.match(r'^[a-z\- ]+? (part|head|belly) of (.+)$', english)
    if match and match.group(2) in names40:
        return match.group(2)
    if english in COVERED_SETS and COVERED_SETS[english] in names40:
        return COVERED_SETS[english]
    return None


def supplement(root40, root30):
    """Структуры 3.0 для слоя: [{'fma', 'english', 'vertices' (м, координаты 4.0), 'faces', 'coveredBy'}].

    Отбираются понятия 3.0, которых нет в 4.0 (ни понятия FMA, ни названия), по SUPPLEMENT_PATTERN.
    У структур, которые в 4.0 уже есть целиком (covered_by_40), сетка не возвращается."""
    elements, names40 = elements_40(root40)
    known_names = set(names40.values())
    element_names = {names40[concept] for concept in elements}
    names = names_30(root30)
    warp = load_warp(root40, root30)
    result = []
    for name_file in sorted(os.listdir(os.path.join(root30, OBJ_DIR_30))):
        fma = name_file[:-4]
        english = names.get(fma, '')
        if fma in elements or english in known_names:
            continue
        if not SUPPLEMENT_PATTERN.search(english) or NOT_MUSCULOSKELETAL.search(english):
            continue
        item = {'fma': fma, 'english': english, 'coveredBy': covered_by_40(english, element_names)}
        if item['coveredBy'] is None:
            vertices, faces = read_obj(os.path.join(root30, OBJ_DIR_30, name_file))
            item['vertices'], item['faces'] = warp(vertices), faces
        result.append(item)
    return result


def components(count, faces):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    rows = numpy.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    cols = numpy.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    graph = coo_matrix((numpy.ones(len(rows)), (rows, cols)), shape=(count, count))
    total, labels = connected_components(graph, directed=False)
    return [numpy.where(labels == label)[0] for label in range(total)]


def main():
    root40, root30 = sys.argv[1], sys.argv[2]
    pairs = anchor_pairs(root40, root30)
    elements, _ = elements_40(root40)
    names = names_30(root30)
    bones = set(bone_pairs(root40, root30, elements))
    transforms, report = {}, {}
    for key, (source, target) in sorted(pairs.items()):
        transform, error = fit_bone(source, target)
        transforms[key] = transform
        report[key] = {'name': names.get(key, ''), 'kind': 'bone' if key in bones else 'muscle',
                       'scale': round(float(transform[0]), 6), 'rotation': numpy.round(transform[1], 8).tolist(),
                       'shift': numpy.round(transform[2], 7).tolist(),
                       'errorBefore_mm': round(two_way_error(source, cKDTree(target)) * 1000, 2),
                       'error_mm': round(error * 1000, 2)}
    # проверка на отложенных мышцах: перенос без них
    muscles = sorted(key for key in pairs if key not in bones)
    held = set(muscles[::HOLD_OUT_EVERY])
    reduced = Warp({key: value for key, value in transforms.items() if key not in held},
                   {key: value for key, value in pairs.items() if key not in held})
    check = {}
    for key in sorted(held):
        source, target = pairs[key]
        tree = cKDTree(target)
        rigid = icp_two_way(source, tree, (1.0, numpy.eye(3), target.mean(axis=0) - source.mean(axis=0)), False)
        check[names[key]] = {'before_mm': round(two_way_error(source, tree) * 1000, 2),
                             'after_mm': round(two_way_error(reduced(source), tree) * 1000, 2),
                             'rigidBest_mm': round(two_way_error(apply(rigid, source), tree) * 1000, 2)}
    # кости: невязка после полного переноса
    warp = Warp(transforms, pairs)
    for key in bones:
        source, target = pairs[key]
        report[key]['errorWarp_mm'] = round(two_way_error(warp(source), cKDTree(target)) * 1000, 2)

    def stats(values):
        values = numpy.array(values)
        return {'median': round(float(numpy.median(values)), 2), 'p90': round(float(numpy.percentile(values, 90)), 2),
                'max': round(float(values.max()), 2)}
    summary = {'anchors': {'bones': len(bones), 'muscles': len(muscles)},
               'boneErrorWarp_mm': stats([report[key]['errorWarp_mm'] for key in bones]),
               'heldOutMuscles': len(check),
               'heldOutBefore_mm': stats([item['before_mm'] for item in check.values()]),
               'heldOutAfter_mm': stats([item['after_mm'] for item in check.values()]),
               'heldOutRigidBest_mm': stats([item['rigidBest_mm'] for item in check.values()])}
    out = {'about': 'BodyParts3D 3.0 -> 4.0, исходные координаты BodyParts3D в метрах: p = scale * v @ rotation + '
                    'shift по опорам (кости, рёберные хрящи, общие мышцы), смесь и поле остаточных сдвигов '
                    '(tools/bp3d30_align.py). Ключи — понятия FMA.',
           'blend': BLEND, 'residual': {'sigma': RESIDUAL_SIGMA, 'fade': RESIDUAL_FADE},
           'summary': summary, 'anchors': report, 'check': check}
    with open(os.path.join(REPO, 'data', 'bp3d30_transform.json'), 'w') as target_file:
        json.dump(out, target_file, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
