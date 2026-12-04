#!/usr/bin/env python3
"""
skeleton26, этапы 2–3: сегменты, центры и оси суставов, пределы движений; упаковка сеток.

Использование:
    python3 tools/build_skeleton.py <каталог BodyParts3D>

Вход: data/bones.json (этап 1) и сетки isa_BP3D_4.0_obj_99/*.obj.
Выход:
    data/skeleton.json   — кости в порядке дерева: родитель, центр сустава, степени свободы
                           (оси, пределы), связи; CC0
    meshes/skeleton.bin  — сетки костей относительно центра своего сустава; CC BY 4.0
                           (производное BodyParts3D)

Оси модели (метры): X — влево от человека, Y — вверх, Z — вперёд; пол — Y = 0; X = 0 и Z = 0 —
середина между центрами тазобедренных суставов.
Из BodyParts3D (мм; x влево, y назад, z вверх): X = x, Y = z − z_min, Z = −y, затем сдвиг по X и Z.

В нулевой позе (анатомическая поза BodyParts3D) все повороты нулевые, оси степеней свободы
заданы в осях модели. Каждая кость — отдельное твёрдое тело; кости, неподвижные относительно
родителя (швы черепа, крестцово-подвздошный сустав, межзапястные и т. п.), имеют сустав без
степеней свободы.
"""
import json
import math
import os
import struct
import sys

import numpy
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..')
COCCYX_LEVEL_MM = 816.0		# шов крестца и копчика (минимум ширины сетки, этап 2)
MESH_UNIT = 0.000025		# 0,025 мм на единицу int16: ±819 мм от центра сустава

LEFT = numpy.array([1.0, 0, 0])
UP = numpy.array([0, 1.0, 0])
FORWARD = numpy.array([0, 0, 1.0])


def unit(vector):
    vector = numpy.asarray(vector, dtype=float)
    return vector / (numpy.linalg.norm(vector) + 1e-12)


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


def slug(text):
    return ''.join(char if char.isalnum() else '_' for char in text.lower()).strip('_').replace('__', '_')


# ----------------------------------------------------------------------------- кости

class Bone:
    def __init__(self, entry):
        self.entry = entry
        self.id = slug(entry['english'])
        self.parts = []		# (вершины модели, грани)
        self.parent = None
        self.pivot = None
        self.joint = None

    @property
    def english(self):
        return self.entry['english']

    @property
    def side(self):
        return self.entry['side']

    def vertices(self):
        return numpy.vstack([part[0] for part in self.parts])

    def centroid(self):
        return self.vertices().mean(axis=0)


def load_bones(root):
    entries = json.load(open(os.path.join(REPO, 'data', 'bones.json')))['bones']
    objDir = os.path.join(root, 'isa_BP3D_4.0_obj_99')
    raw = {}
    zMin = 1e9
    for entry in entries:
        for element in entry['meshes']:
            vertices, faces = read_obj(os.path.join(objDir, element + '.obj'))
            raw[element] = (vertices, faces)
            zMin = min(zMin, vertices[:, 2].min())
    bones = []
    for entry in entries:
        bone = Bone(entry)
        for element in entry['meshes']:
            vertices, faces = raw[element]
            model = numpy.stack([vertices[:, 0], vertices[:, 2] - zMin, -vertices[:, 1]], axis=1) / 1000.0
            bone.parts.append((model, faces))
        bones.append(bone)
    # копчик: треугольники сетки крестца ниже шва
    sacrum = next(bone for bone in bones if bone.english == 'sacrum')
    vertices, faces = sacrum.parts[0]
    level = (COCCYX_LEVEL_MM - zMin) / 1000.0
    lowFace = vertices[faces][:, :, 1].mean(axis=1) < level
    coccyxEntry = dict(sacrum.entry, english='coccyx', latin='Os coccygis', bone='Os coccygis',
                       fma='FMA20229', group='os coccygis', meshes=sacrum.entry['meshes'])
    coccyx = Bone(coccyxEntry)
    coccyx.parts = [compact(vertices, faces[lowFace])]
    sacrum.parts = [compact(vertices, faces[~lowFace])]
    bones.insert(bones.index(sacrum) + 1, coccyx)
    return bones, zMin


def compact(vertices, faces):
    used = numpy.unique(faces)
    remap = numpy.full(len(vertices), -1)
    remap[used] = numpy.arange(len(used))
    return vertices[used], remap[faces]


# ----------------------------------------------------------------------------- геометрия суставов

def contact(child, parent, band=0.003):
    """Зона контакта: точки обеих костей не дальше (наименьшее расстояние + band)."""
    childPoints, parentPoints = child.vertices(), parent.vertices()
    distanceChild, _ = cKDTree(parentPoints).query(childPoints)
    distanceParent, _ = cKDTree(childPoints).query(parentPoints)
    nearest = min(distanceChild.min(), distanceParent.min())
    selectedChild = childPoints[distanceChild <= nearest + band]
    selectedParent = parentPoints[distanceParent <= nearest + band]
    return selectedChild, selectedParent, nearest


def contact_center(child, parent, band=0.003):
    selectedChild, selectedParent, nearest = contact(child, parent, band)
    return numpy.vstack([selectedChild, selectedParent]).mean(axis=0), nearest


def fit_sphere(points):
    """Сфера по точкам методом наименьших квадратов: (центр, радиус)."""
    matrix = numpy.hstack([2 * points, numpy.ones((len(points), 1))])
    rhs = (points ** 2).sum(axis=1)
    solution = numpy.linalg.lstsq(matrix, rhs, rcond=None)[0]
    center = solution[:3]
    radius = math.sqrt(solution[3] + center @ center)
    return center, radius


def extreme(points, direction, fraction=0.0):
    """Точка, крайняя по направлению (среднее из крайней доли точек)."""
    projection = points @ direction
    if fraction <= 0:
        return points[projection.argmax()]
    count = max(1, int(len(points) * fraction))
    return points[numpy.argsort(-projection)[:count]].mean(axis=0)


def principal_axis(points):
    centered = points - points.mean(axis=0)
    return numpy.linalg.svd(centered, full_matrices=False)[2][0]


def closest_on_line(point, origin, direction):
    return origin + direction * ((point - origin) @ direction)


def medial(side):
    """Направление к средней линии: у правой стороны (X < 0) — +X."""
    return LEFT if side == 'right' else -LEFT


def lateral(side):
    return -medial(side)


def toward(length, target):
    """Ось поворота, при положительном угле которой отрезок length движется к target."""
    return unit(numpy.cross(length, target))


def oriented(axis, reference):
    axis = unit(axis)
    return axis if axis @ reference >= 0 else -axis


# ----------------------------------------------------------------------------- дерево

ORD = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth',
       'eleventh', 'twelfth']
FINGERS = ['thumb', 'index finger', 'middle finger', 'ring finger', 'little finger']
TOES = ['big toe', 'second toe', 'third toe', 'fourth toe', 'little toe']
CRANIAL_FIXED = ['frontal bone', 'sphenoid bone', 'ethmoid', 'vomer', 'parietal bone', 'temporal bone', 'maxilla',
                 'nasal bone', 'lacrimal bone', 'zygomatic bone', 'palatine bone', 'inferior nasal concha']


def vertebra(kind, number):
    if kind == 'cervical' and number == 1:
        return 'atlas'
    if kind == 'cervical' and number == 2:
        return 'axis'
    return f'{ORD[number - 1]} {kind} vertebra'


def sided(side, name):
    return f'{side} {name}'


def build_tree(byName):
    """Родитель каждой кости (английские названия)."""
    parent = {'coccyx': 'sacrum', 'fifth lumbar vertebra': 'sacrum'}
    for number in range(4, 0, -1):
        parent[vertebra('lumbar', number)] = vertebra('lumbar', number + 1)
    parent[vertebra('thoracic', 12)] = vertebra('lumbar', 1)
    for number in range(11, 0, -1):
        parent[vertebra('thoracic', number)] = vertebra('thoracic', number + 1)
    parent[vertebra('cervical', 7)] = vertebra('thoracic', 1)
    for number in range(6, 0, -1):
        parent[vertebra('cervical', number)] = vertebra('cervical', number + 1)
    parent['occipital bone'] = 'atlas'
    parent['mandible'] = 'occipital bone'
    parent['hyoid bone'] = 'third cervical vertebra'
    for name in CRANIAL_FIXED:
        for candidate in (name, 'left ' + name, 'right ' + name):
            if candidate in byName:
                parent[candidate] = 'occipital bone'
    parent['manubrium'] = 'fourth thoracic vertebra'
    parent['body of sternum'] = 'manubrium'
    parent['xiphoid process'] = 'body of sternum'
    for side in ('left', 'right'):
        for number in range(1, 13):
            parent[f'{side} {ORD[number - 1]} rib'] = vertebra('thoracic', number)
        parent[sided(side, 'hip bone')] = 'sacrum'
        parent[sided(side, 'clavicle')] = 'manubrium'
        parent[sided(side, 'scapula')] = sided(side, 'clavicle')
        parent[sided(side, 'humerus')] = sided(side, 'scapula')
        parent[sided(side, 'ulna')] = sided(side, 'humerus')
        parent[sided(side, 'radius')] = sided(side, 'ulna')
        for carpal in ('scaphoid', 'lunate', 'triquetral'):
            parent[sided(side, carpal)] = sided(side, 'radius')
        parent[sided(side, 'pisiform')] = sided(side, 'triquetral')
        parent[sided(side, 'capitate')] = sided(side, 'lunate')
        parent[sided(side, 'hamate')] = sided(side, 'capitate')
        parent[sided(side, 'trapezoid')] = sided(side, 'capitate')
        parent[sided(side, 'trapezium')] = sided(side, 'trapezoid')
        carpusFor = ['trapezium', 'trapezoid', 'capitate', 'hamate', 'hamate']
        for number in range(1, 6):
            metacarpal = f'{side} {ORD[number - 1]} metacarpal bone'
            parent[metacarpal] = sided(side, carpusFor[number - 1])
            finger = FINGERS[number - 1]
            parent[f'proximal phalanx of {side} {finger}'] = metacarpal
            if number == 1:
                parent[f'distal phalanx of {side} {finger}'] = f'proximal phalanx of {side} {finger}'
            else:
                parent[f'middle phalanx of {side} {finger}'] = f'proximal phalanx of {side} {finger}'
                parent[f'distal phalanx of {side} {finger}'] = f'middle phalanx of {side} {finger}'
        parent[sided(side, 'femur')] = sided(side, 'hip bone')
        parent[sided(side, 'patella')] = sided(side, 'femur')
        parent[sided(side, 'tibia')] = sided(side, 'femur')
        parent[sided(side, 'fibula')] = sided(side, 'tibia')
        parent[sided(side, 'talus')] = sided(side, 'tibia')
        parent[sided(side, 'calcaneus')] = sided(side, 'talus')
        parent[f'navicular bone of {side} foot'] = sided(side, 'talus')
        parent[sided(side, 'cuboid bone')] = f'navicular bone of {side} foot'
        for cuneiform in ('medial', 'intermediate', 'lateral'):
            parent[f'{side} {cuneiform} cuneiform bone'] = f'navicular bone of {side} foot'
        tarsusFor = ['medial cuneiform bone', 'intermediate cuneiform bone', 'lateral cuneiform bone',
                     'cuboid bone', 'cuboid bone']
        for number in range(1, 6):
            metatarsal = f'{side} {ORD[number - 1]} metatarsal bone'
            parent[metatarsal] = sided(side, tarsusFor[number - 1])
            toe = TOES[number - 1]
            parent[f'proximal phalanx of {side} {toe}'] = metatarsal
            if number == 1:
                parent[f'distal phalanx of {side} {toe}'] = f'proximal phalanx of {side} {toe}'
            else:
                parent[f'middle phalanx of {side} {toe}'] = f'proximal phalanx of {side} {toe}'
                parent[f'distal phalanx of {side} {toe}'] = f'middle phalanx of {side} {toe}'
        for part in ('medial', 'lateral'):
            parent[f'sesamoid bone of {side} foot ({part})'] = f'{side} first metatarsal bone'
    return parent


# ----------------------------------------------------------------------------- пределы

# Пределы в градусах (min, max) от анатомической позы. Источники: AAOS (Greene, Heckman 1994) для
# крупных суставов; позвоночник по уровням — порядок величин по White, Panjabi 1990 (Clinical
# Biomechanics of the Spine); пальцы — AAOS и справочники по кисти и стопе. Значения по
# уровням позвоночника и малым суставам — представительные, для обучения их стоит сверить.
# Суммы по отделам подогнаны к AAOS: шея (с головой) сгибание 50, разгибание 60, наклон 45,
# поворот 80; грудной и поясничный отделы вместе — сгибание 80, разгибание 25–30, наклон 35,
# поворот 45.
SPINE_LEVEL = {		# (сгибание, разгибание, наклон в одну сторону, поворот в одну сторону)
    'occipital bone': (15, 15, 4, 1),		# атланто-затылочный
    'atlas': (5, 5, 0, 38),					# атланто-осевой (поворот)
    'cervical': (6, 7, 7, 6),				# C2–C3 … C7–T1, каждый уровень (6 уровней)
    'thoracic_upper': (2.5, 1, 1.5, 4),		# T1–T2 … T6–T7
    'thoracic_lower': (4, 1.5, 2, 2),		# T7–T8 … T12–L1
    'lumbar': (9, 3, 3, 1.5),				# L1–L2 … L5–S1 (5 уровней)
}

# Органы управления, двигающие несколько суставов (этап 3). share — доля угла органа
# управления, которая приходится на степень свободы; у позвоночника доли считаются по пределам
# уровней (все уровни доходят до предела вместе).
CONTROLS = [
    # id, подпись, min, max, [(признак кости, степень свободы, доля)]
    ('carpus.flexio', 'carpus: flexio / extensio', -70, 80, [('scaphoid', 'flexio', 0.5), ('lunate', 'flexio', 0.5),
                                                          ('triquetral', 'flexio', 0.5), ('capitate', 'flexio', 0.5)]),
    ('carpus.abductio', 'carpus: abductio radialis / ulnaris', -30, 20, [('scaphoid', 'abductio', 0.4), ('lunate', 'abductio', 0.4),
                                                                      ('triquetral', 'abductio', 0.4), ('capitate', 'abductio', 0.6)]),
    ('palma.cavum', 'palma: cavum (metacarpalia IV–V)', 0, 20, [('fourth metacarpal bone', 'flexio', 0.5),
                                                               ('fifth metacarpal bone', 'flexio', 1.0)]),
    ('pes.inversio', 'pes: inversio / eversio', -15, 35, [('calcaneus', 'inversio', 0.6), ('navicular bone', 'inversio', 0.4)]),
    ('pes.arcus', 'pes: arcus (tarsometatarsales)', -10, 10, [('first metatarsal bone', 'flexio', 1.0),
                                                             ('fourth metatarsal bone', 'flexio', 0.5),
                                                             ('fifth metatarsal bone', 'flexio', 1.0)]),
]


def spine_kind(bone):
    english = bone.english
    if english in ('occipital bone', 'atlas'):
        return english
    if 'cervical' in english or english == 'axis':
        return 'cervical'
    if 'thoracic' in english:
        number = ORD.index(english.split()[0]) + 1
        return 'thoracic_upper' if number <= 6 else 'thoracic_lower'
    return 'lumbar'


def dof(name, label, axis, low, high, **extra):
    record = {'id': name, 'label': label, 'axis': [round(float(value), 5) for value in unit(axis)],
              'min': low, 'max': high}
    record.update(extra)
    return record


# ----------------------------------------------------------------------------- суставы
#
# Знаки: положительный угол означает одно и то же движение справа и слева (сгибание, отведение,
# поворот внутрь, пронация, инверсия). Для этого ось правой стороны — зеркальное отражение оси
# левой как осевого вектора: (x, −y, −z).

def side_word(side, gender='f'):
    return {('right', 'f'): ' dextra', ('left', 'f'): ' sinistra', ('right', 'n'): ' dextrum',
            ('left', 'n'): ' sinistrum'}.get((side, gender), '')


def make_joints(bones, byName):
    joints = {}
    centers = {}

    def get(name):
        return byName[name]

    def put(child, pivot, latin, dofs, method):
        joints[child.english] = {'latin': latin, 'method': method, 'dofs': dofs}
        child.pivot = numpy.asarray(pivot, dtype=float)

    # корень — крестец: центр — середина между центрами тазобедренных суставов (считаются ниже)
    for bone in bones:
        english = bone.english
        side = bone.side
        parentName = bone.parent.english if bone.parent else None
        if bone.parent is None:
            continue
        parent = bone.parent

        # --- позвоночник
        if english in ('occipital bone', 'atlas') or english.endswith('vertebra') or english == 'axis':
            center, nearest = contact_center(bone, parent, band=0.004)
            flexion, extension, bend, turn = SPINE_LEVEL[spine_kind(bone)]
            length = unit(bone.centroid() - center)
            if english == 'occipital bone':
                latin = 'Articulatio atlantooccipitalis'
            elif english == 'atlas':
                latin = 'Articulatio atlantoaxialis mediana'
            elif english == 'fifth lumbar vertebra':
                latin = 'Articulatio lumbosacralis'
            else:
                latin = 'Symphysis intervertebralis et articulationes zygapophysiales'
            dofs = [dof('flexio', 'flexio / extensio', toward(UP, FORWARD), -extension, flexion),
                    dof('inclinatio', 'inclinatio lateralis', toward(UP, LEFT), -bend, bend),
                    dof('rotatio', 'rotatio', UP, -turn, turn)]
            put(bone, center, latin, dofs, 'contact')
            continue
        if english == 'coccyx':
            center, _ = contact_center(bone, parent, 0.002)
            put(bone, center, 'Articulatio sacrococcygea', [], 'contact')
            continue

        # --- череп
        if parentName == 'occipital bone' and english != 'mandible':
            center, _ = contact_center(bone, parent, 0.003)
            put(bone, bone.centroid(), 'Suturae cranii', [], 'centroid')
            continue
        if english == 'mandible':
            condyles = []
            for temporal in ('left temporal bone', 'right temporal bone'):
                selectedChild, selectedParent, _ = contact(bone, get(temporal), 0.003)
                condyles.append(numpy.vstack([selectedChild, selectedParent]).mean(axis=0))
            center = (condyles[0] + condyles[1]) / 2
            axis = oriented(condyles[0] - condyles[1], LEFT)
            length = unit(bone.centroid() - center)
            dofs = [dof('depressio', 'depressio (os apertum)', oriented(axis, numpy.cross(length, -UP)), 0, 30),
                    dof('laterotrusio', 'motus lateralis', UP, -6, 6)]
            put(bone, center, 'Articulatio temporomandibularis', dofs, 'contact (condyli)')
            continue
        if english == 'hyoid bone':
            put(bone, bone.centroid(), 'Os hyoideum (non articulatum)', [], 'centroid')
            continue

        # --- грудная клетка
        if english.endswith(' rib'):
            selectedChild, selectedParent, _ = contact(bone, parent, 0.004)
            vertebraPoints = numpy.vstack([selectedChild, selectedParent])
            center = vertebraPoints.mean(axis=0)
            length = unit(bone.centroid() - center)
            neck = principal_axis(selectedChild) if len(selectedChild) > 5 else lateral(side)
            elevation = numpy.cross(length, UP)
            axis = oriented(neck, elevation)
            put(bone, center, 'Articulationes costovertebrales',
                [dof('elevatio', 'elevatio / depressio (respiratio)', axis, -5, 10)], 'contact')
            continue
        if english == 'manubrium':
            put(bone, bone.centroid(), 'Sternum (cum costis coniunctum)',
                [dof('respiratio', 'motus respiratorius (translatio)', unit(FORWARD * 0.8 + UP * 0.6), 0, 0.012,
                     kind='translate')], 'centroid')
            continue
        if english in ('body of sternum', 'xiphoid process'):
            center, _ = contact_center(bone, parent, 0.002)
            put(bone, center, 'Synchondrosis sternalis', [], 'contact')
            continue

        # --- пояс верхней конечности и рука
        if english.endswith('clavicle'):
            center, _ = contact_center(bone, parent, 0.003)
            length = unit(bone.centroid() - center)
            dofs = [dof('elevatio', 'elevatio / depressio', toward(length, UP), -10, 40),
                    dof('protractio', 'protractio / retractio', toward(length, FORWARD), -25, 25),
                    dof('rotatio', 'rotatio axialis', oriented(length, lateral(side) if side == 'left' else medial(side)), -10, 40)]
            put(bone, center, 'Articulatio sternoclavicularis' + side_word(side), dofs, 'contact')
            continue
        if english.endswith('scapula'):
            center, _ = contact_center(bone, parent, 0.003)
            length = unit(bone.centroid() - center)
            dofs = [dof('rotatio_superior', 'rotatio superior / inferior', oriented(FORWARD, numpy.cross(-UP, lateral(side))), -10, 30),
                    dof('inclinatio', 'inclinatio anterior / posterior', toward(-UP, FORWARD), -10, 10),
                    dof('rotatio_interna', 'rotatio interna / externa', UP * (1 if side == 'left' else -1), -10, 10)]
            put(bone, center, 'Articulatio acromioclavicularis' + side_word(side), dofs, 'contact')
            continue
        if english.endswith('humerus'):
            selectedChild, _, _ = contact(bone, parent, 0.006)
            center, radius = fit_sphere(selectedChild)
            centers[english + ' head radius'] = radius
            length = unit(-UP)
            dofs = [dof('flexio', 'flexio / extensio', toward(length, FORWARD), -60, 180),
                    dof('abductio', 'abductio / adductio', toward(length, lateral(side)), -30, 180),
                    dof('rotatio', 'rotatio interna / externa', UP if side == 'right' else -UP, -90, 70)]
            put(bone, center, 'Articulatio humeri' + side_word(side), dofs, 'sphaera (caput humeri)')
            continue
        if english.endswith('ulna'):
            humerus = parent.vertices()
            distal = humerus[humerus[:, 1] < humerus[:, 1].min() + 0.06]
            epicondyleMedial = extreme(distal, medial(side))
            epicondyleLateral = extreme(distal, lateral(side))
            axis = unit(epicondyleLateral - epicondyleMedial)
            contactCenter, _ = contact_center(bone, parent, 0.003)
            center = closest_on_line(contactCenter, epicondyleMedial, axis)
            length = unit(bone.centroid() - center)
            dofs = [dof('flexio', 'flexio / extensio', oriented(axis, numpy.cross(length, FORWARD)), -5, 145)]
            put(bone, center, 'Articulatio cubiti' + side_word(side), dofs, 'axis epicondylorum')
            centers[english + ' epicondyles'] = (epicondyleMedial, epicondyleLateral)
            continue
        if english.endswith('radius'):
            humerus = get(sided(side, 'humerus'))
            radialHead, _ = contact_center(bone, humerus, 0.003)
            ulnaPoints, radiusPoints, _ = contact(parent, bone, 0.003)
            lowY = min(ulnaPoints[:, 1].min(), radiusPoints[:, 1].min())
            distalUlna = ulnaPoints[ulnaPoints[:, 1] < lowY + 0.04]
            ulnarHead = distalUlna.mean(axis=0) if len(distalUlna) else parent.vertices()[parent.vertices()[:, 1].argmin()]
            axis = unit(ulnarHead - radialHead)
            axis = oriented(axis, UP if side == 'right' else -UP)
            dofs = [dof('pronatio', 'pronatio / supinatio (0 — supinatio anatomica)', axis, 0, 160)]
            put(bone, radialHead, 'Articulationes radioulnares proximalis et distalis', dofs,
                'axis capitum radii et ulnae')
            centers[english + ' axis'] = (radialHead, ulnarHead)
            continue
        if english.split()[-1] in ('scaphoid', 'lunate', 'triquetral') and parentName.endswith('radius'):
            if sided(side, 'wrist') not in centers:
                points = []
                for carpal in ('scaphoid', 'lunate'):
                    selectedChild, selectedParent, _ = contact(get(sided(side, carpal)), parent, 0.003)
                    points.append(selectedChild)
                    points.append(selectedParent)
                centers[sided(side, 'wrist')] = numpy.vstack(points).mean(axis=0)
            center = centers[sided(side, 'wrist')]
            dofs = [dof('flexio', 'flexio / extensio (pars radiocarpalis)', toward(-UP, FORWARD), -35, 40),
                    dof('abductio', 'abductio radialis / ulnaris (pars radiocarpalis)', toward(-UP, lateral(side)), -15, 10)]
            put(bone, center, 'Articulatio radiocarpalis' + side_word(side), dofs, 'contact (os scaphoideum, os lunatum)')
            continue
        if english.endswith('capitate'):
            selectedChild, selectedParent, _ = contact(bone, parent, 0.003)
            center, _ = fit_sphere(selectedChild) if len(selectedChild) > 20 else (selectedChild.mean(axis=0), 0)
            if numpy.linalg.norm(center - selectedChild.mean(axis=0)) > 0.03:
                center = numpy.vstack([selectedChild, selectedParent]).mean(axis=0)
            dofs = [dof('flexio', 'flexio / extensio (pars mediocarpalis)', toward(-UP, FORWARD), -35, 40),
                    dof('abductio', 'abductio radialis / ulnaris (pars mediocarpalis)', toward(-UP, lateral(side)), -10, 20)]
            put(bone, center, 'Articulatio mediocarpalis' + side_word(side), dofs, 'sphaera (caput ossis capitati)')
            continue
        if english.split()[-1] in ('pisiform', 'hamate', 'trapezoid', 'trapezium'):
            center, _ = contact_center(bone, parent, 0.003)
            latin = 'Articulatio ossis pisiformis' if english.endswith('pisiform') else 'Articulationes intercarpales'
            put(bone, center, latin, [], 'contact')
            continue
        if english.endswith('metacarpal bone'):
            number = ORD.index(english.split()[1]) + 1
            center, _ = contact_center(bone, parent, 0.003)
            length = unit(bone.centroid() - center)
            if number == 1:
                dofs = [dof('flexio', 'flexio / extensio', toward(length, medial(side)), -20, 30),
                        dof('abductio', 'abductio palmaris / adductio', toward(length, FORWARD), -10, 45),
                        dof('rotatio', 'rotatio (oppositio)', oriented(length, -UP) * (1 if side == 'right' else -1), -5, 30)]
                latin = 'Articulatio carpometacarpalis pollicis'
            elif number in (4, 5):
                limit = 10 if number == 4 else 20
                dofs = [dof('flexio', 'flexio (cavum palmae)', toward(length, FORWARD), 0, limit)]
                latin = 'Articulatio carpometacarpalis'
            else:
                dofs = []
                latin = 'Articulatio carpometacarpalis'
            put(bone, center, latin + side_word(side), dofs, 'contact')
            continue
        if 'phalanx of' in english and ('finger' in english or 'thumb' in english):
            center, _ = contact_center(bone, parent, 0.003)
            length = unit(bone.centroid() - center)
            thumb = 'thumb' in english
            pad = medial(side) if thumb else FORWARD
            level = english.split()[0]
            if level == 'proximal':
                fingerName = english.split(' of ')[1].split(' ', 1)[1]
                if thumb:
                    dofs = [dof('flexio', 'flexio / extensio', toward(length, pad), -10, 55),
                            dof('abductio', 'abductio / adductio', toward(length, FORWARD), -5, 10)]
                else:
                    spread = {'index finger': lateral(side), 'middle finger': lateral(side),
                              'ring finger': medial(side), 'little finger': medial(side)}[fingerName]
                    dofs = [dof('flexio', 'flexio / extensio', toward(length, pad), -30, 90),
                            dof('abductio', 'abductio / adductio', toward(length, spread), -15, 20)]
                latin = 'Articulatio metacarpophalangea'
            else:
                limit = (80 if thumb else 90) if level == 'distal' else 105
                low = -10 if thumb else (-5 if level == 'distal' else 0)
                dofs = [dof('flexio', 'flexio / extensio', toward(length, pad), low, limit)]
                latin = 'Articulatio interphalangea manus'
            put(bone, center, latin, dofs, 'contact')
            continue

        # --- таз и нога
        if english.endswith('hip bone'):
            center, _ = contact_center(bone, parent, 0.003)
            put(bone, center, 'Articulatio sacroiliaca' + side_word(side), [], 'contact')
            continue
        if english.endswith('femur'):
            selectedChild, _, _ = contact(bone, parent, 0.008)
            center, radius = fit_sphere(selectedChild)
            centers[english + ' head radius'] = radius
            length = unit(-UP)
            dofs = [dof('flexio', 'flexio / extensio', toward(length, FORWARD), -30, 120),
                    dof('abductio', 'abductio / adductio', toward(length, lateral(side)), -20, 45),
                    dof('rotatio', 'rotatio interna / externa', UP if side == 'right' else -UP, -45, 40)]
            put(bone, center, 'Articulatio coxae' + side_word(side), dofs, 'sphaera (caput femoris)')
            continue
        if english.endswith('tibia'):
            femur = parent.vertices()
            distal = femur[femur[:, 1] < femur[:, 1].min() + 0.06]
            epicondyleMedial = extreme(distal, medial(side))
            epicondyleLateral = extreme(distal, lateral(side))
            axis = unit(epicondyleLateral - epicondyleMedial)
            contactCenter, _ = contact_center(bone, parent, 0.003)
            center = closest_on_line(contactCenter + UP * 0.02, epicondyleMedial, axis)
            length = unit(bone.centroid() - center)
            dofs = [dof('flexio', 'flexio / extensio', oriented(axis, numpy.cross(length, -FORWARD)), -5, 140),
                    dof('rotatio', 'rotatio interna / externa (genu flexum)', UP if side == 'right' else -UP, -15, 15)]
            put(bone, center, 'Articulatio genus' + side_word(side), dofs, 'axis epicondylorum femoris')
            centers[english + ' epicondyles'] = (epicondyleMedial, epicondyleLateral)
            continue
        if english.endswith('patella'):
            tibiaJoint = joints[sided(side, 'tibia')]
            knee = get(sided(side, 'tibia')).pivot
            axis = numpy.array(tibiaJoint['dofs'][0]['axis'])
            put(bone, knee, 'Articulatio femoropatellaris', [
                dof('flexio', 'motus cum flexione genus', axis, -3, 100)], 'axis genus')
            continue
        if english.endswith('fibula'):
            center, _ = contact_center(bone, parent, 0.003)
            put(bone, center, 'Articulatio tibiofibularis', [], 'contact')
            continue
        if english.endswith('talus'):
            tibiaPoints = parent.vertices()
            fibulaPoints = get(sided(side, 'fibula')).vertices()
            medialMalleolus = tibiaPoints[tibiaPoints[:, 1].argmin()]
            lateralMalleolus = fibulaPoints[fibulaPoints[:, 1].argmin()]
            axis = unit(lateralMalleolus - medialMalleolus)
            contactCenter, _ = contact_center(bone, parent, 0.003)
            center = closest_on_line(contactCenter, medialMalleolus, axis)
            length = FORWARD
            dofs = [dof('dorsiflexio', 'dorsiflexio / plantarflexio', oriented(axis, numpy.cross(length, UP)), -50, 20)]
            put(bone, center, 'Articulatio talocruralis', dofs, 'axis malleolorum')
            centers[english + ' malleoli'] = (medialMalleolus, lateralMalleolus)
            continue
        if english.endswith('calcaneus') or english.startswith('navicular bone'):
            # ось подтаранного сустава: 42° к горизонтали, 23° медиально от длинной оси стопы (Inman 1976)
            calcaneus = get(sided(side, 'calcaneus')).vertices()
            heel = calcaneus[calcaneus[:, 2].argmin()]
            metatarsal = get(f'{side} second metatarsal bone').vertices()
            head = metatarsal[metatarsal[:, 2].argmax()]
            footAxis = unit((head - heel) * numpy.array([1, 0, 1]))
            medialHorizontal = unit(numpy.cross(UP, footAxis)) * (1 if side == 'right' else -1)
            if medialHorizontal @ medial(side) < 0:
                medialHorizontal = -medialHorizontal
            horizontal = unit(footAxis * math.cos(math.radians(23)) + medialHorizontal * math.sin(math.radians(23)))
            subtalar = unit(horizontal * math.cos(math.radians(42)) + UP * math.sin(math.radians(42)))
            # положительный угол — инверсия (супинация): подошва поворачивается медиально
            inversion = oriented(subtalar, footAxis) * (-1 if side == 'left' else 1)
            center, _ = contact_center(bone, parent, 0.003)
            if english.endswith('calcaneus'):
                put(bone, center, 'Articulatio subtalaris', [
                    dof('inversio', 'inversio / eversio', inversion, -10, 20)], 'axis Inman')
            else:
                put(bone, center, 'Articulatio tarsi transversa (Chopart)', [
                    dof('inversio', 'inversio / eversio (pars transversa)', inversion, -5, 15)], 'axis Inman')
            centers[sided(side, 'foot axis')] = (heel, head)
            continue
        if english.endswith('cuboid bone') or 'cuneiform' in english:
            center, _ = contact_center(bone, parent, 0.003)
            put(bone, center, 'Articulationes intertarsales', [], 'contact')
            continue
        if english.endswith('metatarsal bone'):
            number = ORD.index(english.split()[1]) + 1
            center, _ = contact_center(bone, parent, 0.003)
            length = unit(bone.centroid() - center)
            dofs = []
            if number in (1, 4, 5):
                limit = {1: 10, 4: 5, 5: 10}[number]
                dofs = [dof('flexio', 'flexio plantaris (arcus)', toward(length, -UP), -limit, limit)]
            put(bone, center, 'Articulatio tarsometatarsalis (Lisfranc)', dofs, 'contact')
            continue
        if 'phalanx of' in english and 'toe' in english:
            center, _ = contact_center(bone, parent, 0.003)
            length = unit(bone.centroid() - center)
            level = english.split()[0]
            big = 'big toe' in english
            if level == 'proximal':
                dofs = [dof('flexio', 'flexio plantaris / extensio dorsalis', toward(length, -UP),
                            -70 if big else -40, 45 if big else 40),
                        dof('abductio', 'abductio / adductio', toward(length, medial(side) if big else lateral(side)), -10, 10)]
                latin = 'Articulatio metatarsophalangea'
            else:
                limit = 80 if big else (35 if level == 'middle' else 60)
                dofs = [dof('flexio', 'flexio plantaris / extensio', toward(length, -UP), 0, limit)]
                latin = 'Articulatio interphalangea pedis'
            put(bone, center, latin, dofs, 'contact')
            continue
        if english.startswith('sesamoid bone'):
            center, _ = contact_center(bone, parent, 0.003)
            put(bone, center, 'Os sesamoideum (in capite ossis metatarsi I)', [], 'contact')
            continue
        raise ValueError(f'no joint rule for {english}')
    return joints, centers


# ----------------------------------------------------------------------------- оболочки (этап 6)

def collision_spheres(bone):
    """Цепочка сфер вдоль главной оси кости, вписанных внутрь (для поиска пересечений).

    Длинная кость делится вдоль главной оси на участки длиной около её толщины; у каждого
    участка — центр точек и радиус 0,75 медианного расстояния точек до центра. Сферы лежат
    внутри кости, касание костей в суставах их почти не пересекает.
    """
    points = bone.vertices() - bone.pivot
    center = points.mean(axis=0)
    axis = principal_axis(points)
    along = (points - center) @ axis
    radial = numpy.linalg.norm((points - center) - numpy.outer(along, axis), axis=1)
    thickness = max(2 * numpy.median(radial), 0.002)
    count = int(min(12, max(1, round((along.max() - along.min()) / thickness))))
    edges = numpy.linspace(along.min(), along.max(), count + 1)
    spheres = []
    for index in range(count):
        selected = points[(along >= edges[index]) & (along <= edges[index + 1])]
        if len(selected) < 4:
            continue
        sphereCenter = selected.mean(axis=0)
        radius = 0.75 * numpy.median(numpy.linalg.norm(selected - sphereCenter, axis=1))
        spheres.append([round(float(value), 5) for value in sphereCenter] + [round(float(radius), 5)])
    return spheres


# ----------------------------------------------------------------------------- органы управления

def define_controls(records):
    """Связи степеней свободы: органы управления (controls) и следование (follow)."""
    byId = {record['id']: record for record in records}
    controls = []

    def member_dof(record, name):
        return next(item for item in record['joint']['dofs'] if item['id'] == name)

    for side in ('left', 'right'):
        sideLabel = 'dextra' if side == 'right' else 'sinistra'
        for controlId, label, low, high, members in CONTROLS:
            control = {'id': f'{side}.{controlId}', 'label': f'{label} ({sideLabel})', 'min': low, 'max': high,
                       'side': side, 'members': []}
            for marker, dofName, share in members:
                record = next(item for item in records if item['side'] == side and marker in item['english'])
                item = member_dof(record, dofName)
                item.update({'control': control['id'], 'share': share, 'min': round(share * low, 3),
                             'max': round(share * high, 3)})
                control['members'].append({'bone': record['id'], 'dof': dofName, 'share': share})
            controls.append(control)
        # надколенник следует за сгибанием колена
        patella = next(item for item in records if item['english'] == f'{side} patella')
        tibia = next(item for item in records if item['english'] == f'{side} tibia')
        member_dof(patella, 'flexio').update({'follow': {'bone': tibia['id'], 'dof': 'flexio', 'share': 0.7}})
    # позвоночник по отделам: доли по пределам уровней
    regions = [('caput', 'caput (articulationes atlantooccipitalis et atlantoaxialis)', ('occipital_bone', 'atlas')),
               ('columna_cervicalis', 'columna vertebralis cervicalis', ('cervical', 'axis')),
               ('columna_thoracica', 'columna vertebralis thoracica', ('thoracic',)),
               ('columna_lumbalis', 'columna vertebralis lumbalis', ('lumbar',))]
    for regionId, label, markers in regions:
        members = [record for record in records if record['group'].startswith('vertebrae') or record['id'] in
                   ('occipital_bone', 'atlas')]
        if regionId == 'caput':
            members = [record for record in records if record['id'] in ('occipital_bone', 'atlas')]
        elif regionId == 'columna_cervicalis':
            members = [record for record in records if record['group'] == 'vertebrae cervicales' and record['id'] != 'atlas']
        elif regionId == 'columna_thoracica':
            members = [record for record in records if record['group'] == 'vertebrae thoracicae']
        else:
            members = [record for record in records if record['group'] == 'vertebrae lumbales']
        for dofName, dofLabel in (('flexio', 'flexio / extensio'), ('inclinatio', 'inclinatio lateralis'),
                                  ('rotatio', 'rotatio')):
            total = {'min': sum(member_dof(record, dofName)['min'] for record in members),
                     'max': sum(member_dof(record, dofName)['max'] for record in members)}
            control = {'id': f'{regionId}.{dofName}', 'label': f'{label}: {dofLabel}',
                       'min': round(total['min'], 2), 'max': round(total['max'], 2), 'side': '', 'members': []}
            for record in members:
                item = member_dof(record, dofName)
                sharePositive = item['max'] / total['max'] if total['max'] else 0
                shareNegative = item['min'] / total['min'] if total['min'] else 0
                item.update({'control': control['id'], 'share': round(sharePositive, 4),
                             'shareNegative': round(shareNegative, 4)})
                control['members'].append({'bone': record['id'], 'dof': dofName, 'share': round(sharePositive, 4),
                                           'shareNegative': round(shareNegative, 4)})
            controls.append(control)
    # дыхание: рёбра (градусы на единицу) и грудина (метры на единицу)
    control = {'id': 'thorax.respiratio', 'label': 'thorax: respiratio (inspiratio / exspiratio)', 'min': -0.5,
               'max': 1.0, 'side': '', 'members': []}
    for record in records:
        if record['group'] == 'costae' or record['id'] == 'manubrium':
            item = record['joint']['dofs'][0]
            share = 0.012 if record['id'] == 'manubrium' else 10.0
            item.update({'control': control['id'], 'share': share, 'min': -0.5 * share, 'max': share})
            control['members'].append({'bone': record['id'], 'dof': item['id'], 'share': share})
    controls.append(control)
    return controls


# ----------------------------------------------------------------------------- симметрия

def symmetrize(bones, byName, joints):
    """Правая сторона — зеркало левой; у непарных костей центр на средней линии.

    Сетки BodyParts3D симметричны (длины правых и левых костей совпадают до 0,1 мм), а центры,
    найденные по зонам контакта, справа и слева расходятся на несколько миллиметров (выбор точек
    у порога полосы). Для одинакового поведения сторон центры и оси правой стороны берутся
    отражением левой: центр (−x, y, z), ось — как осевой вектор (x, −y, −z).
    """
    for bone in bones:
        if bone.side == 'right':
            twin = byName[bone.english.replace('right', 'left', 1)]
            bone.pivot = twin.pivot * numpy.array([-1.0, 1.0, 1.0])
            for item, twinItem in zip(joints[bone.english]['dofs'], joints[twin.english]['dofs']):
                if item.get('kind') == 'translate':
                    continue
                item['axis'] = [round(float(value), 5) for value in numpy.array(twinItem['axis']) * numpy.array([1.0, -1.0, -1.0])]
        elif bone.side == '' and bone.pivot is not None and bone.parent is not None:
            bone.pivot = bone.pivot * numpy.array([0.0, 1.0, 1.0])


# ----------------------------------------------------------------------------- вывод

def main():
    root = sys.argv[1]
    bones, zMin = load_bones(root)
    byName = {bone.english: bone for bone in bones}
    parentOf = build_tree(byName)
    for bone in bones:
        if bone.english == 'sacrum':
            continue
        if bone.english not in parentOf:
            raise ValueError(f'no parent for {bone.english}')
        bone.parent = byName[parentOf[bone.english]]

    # порядок дерева: родитель раньше ребёнка
    ordered, placed = [], set()
    while len(ordered) < len(bones):
        for bone in bones:
            if bone.english in placed:
                continue
            if bone.parent is None or bone.parent.english in placed:
                ordered.append(bone)
                placed.add(bone.english)

    # надколенник берёт ось коленного сустава — после большеберцовой (детей у него нет)
    ordered = [bone for bone in ordered if not bone.english.endswith('patella')] + \
              [bone for bone in ordered if bone.english.endswith('patella')]
    joints, centers = make_joints(ordered, byName)
    # начало координат по X и Z — середина между центрами тазобедренных суставов
    middle = (byName['left femur'].pivot + byName['right femur'].pivot) / 2
    shift = numpy.array([middle[0], 0.0, middle[2]])
    for bone in ordered:
        bone.parts = [(vertices - shift, faces) for vertices, faces in bone.parts]
        if bone.pivot is not None:		# у крестца центр задаётся ниже, по центрам бёдер
            bone.pivot = bone.pivot - shift
    for key, value in list(centers.items()):
        if isinstance(value, numpy.ndarray) and value.shape == (3,):
            centers[key] = value - shift
        elif isinstance(value, tuple):
            centers[key] = tuple(item - shift if isinstance(item, numpy.ndarray) and item.shape == (3,) else item for item in value)
    symmetrize(ordered, byName, joints)
    sacrum = byName['sacrum']
    hips = [byName[f'{side} femur'].pivot for side in ('left', 'right')]
    sacrum.pivot = (hips[0] + hips[1]) / 2
    joints['sacrum'] = {'latin': 'Pelvis (radix)', 'method': 'medium centrorum coxae', 'dofs': []}

    os.makedirs(os.path.join(REPO, 'meshes'), exist_ok=True)
    binary = bytearray()
    records = []
    for bone in ordered:
        entry = bone.entry
        partRecords = []
        for vertices, faces in bone.parts:
            local = numpy.round((vertices - bone.pivot) / MESH_UNIT).astype(numpy.int64)
            if numpy.abs(local).max() > 32767:
                raise ValueError(f'mesh out of int16 range: {bone.english}')
            if len(vertices) > 65535:
                raise ValueError(f'too many vertices: {bone.english}')
            while len(binary) % 4:
                binary.append(0)
            vertexOffset = len(binary)
            binary += local.astype('<i2').tobytes()
            while len(binary) % 4:
                binary.append(0)
            indexOffset = len(binary)
            binary += faces.astype('<u2').tobytes()
            partRecords.append({'vertexOffset': vertexOffset, 'vertexCount': int(len(vertices)),
                                'indexOffset': indexOffset, 'indexCount': int(faces.size)})
        joint = joints[bone.english]
        records.append({
            'id': bone.id, 'latin': entry['latin'], 'english': bone.english, 'bone': entry['bone'],
            'fma': entry['fma'], 'side': entry['side'], 'region': entry['region'], 'group': entry['group'],
            'parent': bone.parent.id if bone.parent else None,
            'pivot': [round(float(value), 5) for value in bone.pivot],
            'centroid': [round(float(value), 5) for value in bone.centroid()],
            'joint': {'latin': joint['latin'], 'method': joint['method'], 'dofs': joint['dofs']},
            'mesh': partRecords,
            'spheres': collision_spheres(bone),
        })
    with open(os.path.join(REPO, 'meshes', 'skeleton.bin'), 'wb') as target:
        target.write(binary)
    controls = define_controls(records)
    summary = {
        'controls': controls,
        'source': 'BodyParts3D 4.0 (CC BY 4.0) — сетки; суставы — skeleton26 (CC0)',
        'axes': 'X — влево от человека, Y — вверх, Z — вперёд; метры; пол Y = 0',
        'meshUnit': MESH_UNIT,
        # из BodyParts3D: X = (x − shift_x) / 1000, Y = (z − zMin) / 1000, Z = (−y) / 1000 − shift_z
        'transform': {'zMin_mm': round(float(zMin), 4), 'shift_m': [round(float(value), 6) for value in shift]},
        'meshFile': 'meshes/skeleton.bin',
        'height': round(float(max(bone.vertices()[:, 1].max() for bone in bones)), 4),
        'bones': records,
    }
    with open(os.path.join(REPO, 'data', 'skeleton.json'), 'w') as target:
        json.dump(summary, target, ensure_ascii=False, indent=1)
    dofCount = sum(len(record['joint']['dofs']) for record in records)
    print(f'{len(records)} bones, {dofCount} degrees of freedom, mesh {len(binary)} bytes')
    # сверка с OpenSim и Drillis
    height = summary['height']
    report = {}
    for side in ('left', 'right'):
        hip = byName[f'{side} femur'].pivot
        knee = byName[f'{side} tibia'].pivot
        ankle = byName[f'{side} talus'].pivot
        shoulder = byName[f'{side} humerus'].pivot
        elbow = byName[f'{side} ulna'].pivot
        wrist = centers[f'{side} wrist']
        report[side] = {
            'hip from midline': abs(hip[0]) / height,
            'shoulder from midline': abs(shoulder[0]) / height,
            'thigh (hip-knee)': numpy.linalg.norm(hip - knee) / height,
            'shank (knee-ankle)': numpy.linalg.norm(knee - ankle) / height,
            'upper arm (shoulder-elbow)': numpy.linalg.norm(shoulder - elbow) / height,
            'forearm (elbow-wrist)': numpy.linalg.norm(elbow - wrist) / height,
            'femoral head radius mm': centers[f'{side} femur head radius'] * 1000,
            'humeral head radius mm': centers[f'{side} humerus head radius'] * 1000,
        }
    print(f'height {height:.4f} m (skeleton, vertex to heel)')
    for key in report['left']:
        print(f'  {key:28s} L {report["left"][key]:.4f}  R {report["right"][key]:.4f}')
    json.dump({side: {key: round(float(value), 4) for key, value in values.items()} for side, values in report.items()},
              open('/tmp/skeleton26_report.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
