#!/usr/bin/env python3
"""
skeleton26, этап 8: хрящи, связки и мышцы из BodyParts3D.

Использование:
    python3 tools/build_soft.py <каталог BodyParts3D 4.0> [<каталог BodyParts3D 3.0> [<каталог колена HRA>]]

С каталогом 3.0 в слой добавляются структуры выпуска 3.0, которых нет в 4.0 (широчайшая мышца спины,
мышцы брюшной стенки, жевательные, мимические и др.), перенесённые на скелет 4.0 программой
tools/bp3d30_align.py (сначала запустить её: нужен data/bp3d30_transform.json). С каталогом колена
Human Reference Atlas (два файла .glb, см. tools/hra_knee.py) добавляются мениски.

Нужны data/skeleton.json и meshes/skeleton.bin (этапы 2–3). Выход:
    data/soft.json     — структуры: латинское и английское название, система, сторона, область,
                         кости привязки; CC0
    meshes/soft.bin    — упрощённые сетки и привязка вершин к костям; CC BY 4.0 (BodyParts3D)

Что берётся (листья иерархии is-a с сетками):
    musculus   — понятия «muscle organ», «zone of muscle organ» (части: pars clavicularis …),
                 «head of muscle organ» (головки: caput longum …)
    cartilago  — «cartilage organ» (межпозвонковые диски, хрящи носа и гортани) и рёберные хрящи
    ligamentum — связки и мембраны («ligament», «membrane», «retinaculum»), кроме связок глаза

Привязка: допустимые кости — те, которых структура касается (не меньше 1 % вершин ближе 5 мм,
места прикрепления). Каждая вершина — к ближайшей допустимой кости и ко второй ближайшей, вес
обратно квадрату расстояния; если вторая дальше первой больше чем втрое (и на 1 см), вершина
целиком у первой. Так мышца у бедренной кости движется с ней, у большеберцовой — с
ней, а середина смешивает оба движения. Это наглядная привязка, не модель мышцы.
"""
import collections
import json
import math
import os
import re
import sys

import numpy
from scipy.spatial import cKDTree
import fast_simplification

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..')
UNIT = 0.000025		# int16, 0,025 мм; вершины — от центра своей структуры
KEEP = {'musculus': 0.12, 'cartilago': 0.4, 'ligamentum': 0.4}
MIN_TRIANGLES = 160
CONTACT = 0.005		# кость касается структуры, если вершины ближе 5 мм

ORD = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5, 'sixth': 6, 'seventh': 7, 'eighth': 8,
       'ninth': 9, 'tenth': 10, 'eleventh': 11, 'twelfth': 12}
ROMAN = ['', 'I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII']

# ----------------------------------------------------------------------------- латынь (TA2)

MUSCLE = {		# английское (без стороны) -> латинское без «Musculus»
    'deltoid': 'deltoideus', 'digastric': 'digastricus', 'infraspinatus muscle': 'infraspinatus',
    'external oblique': 'obliquus externus abdominis', 'flexor accessorius': 'quadratus plantae',
    'inferior oblique': 'obliquus inferior bulbi', 'superior oblique': 'obliquus superior bulbi',
    'inferior rectus': 'rectus inferior bulbi', 'superior rectus': 'rectus superior bulbi',
    'lateral rectus': 'rectus lateralis bulbi', 'medial rectus': 'rectus medialis bulbi',
    'inferior pharyngeal constrictor': 'constrictor pharyngis inferior',
    'middle pharyngeal constrictor': 'constrictor pharyngis medius',
    'superior pharyngeal constrictor': 'constrictor pharyngis superior',
    'lateral crico-arytenoid': 'cricoarytenoideus lateralis', 'posterior crico-arytenoid': 'cricoarytenoideus posterior',
    'oblique arytenoid': 'arytenoideus obliquus', 'transverse arytenoid': 'arytenoideus transversus',
    'thyro-arytenoid': 'thyroarytenoideus', 'uvular muscle': 'uvulae', 'external anal sphincter': 'sphincter ani externus',
    'rhomboid major': 'rhomboideus major', 'rhomboid minor': 'rhomboideus minor',
    'lumbrical': 'lumbricalis', 'plantar interosseous': 'interosseus plantaris', 'dorsal interosseous': 'interosseus dorsalis',
    'palmar interosseous': 'interosseus palmaris',
    'internal oblique': 'obliquus internus abdominis', 'medial pterygoid': 'pterygoideus medialis',
    'lateral pterygoid': 'pterygoideus lateralis', 'multifidus': 'multifidus',
}
VENTER = {'frontalis': ('occipitofrontalis', 'venter frontalis'), 'occipitalis': ('occipitofrontalis', 'venter occipitalis')}
PLURAL = {		# группы мышц — «Musculi …»
    'external intercostal muscle': 'intercostales externi', 'internal intercostal muscle': 'intercostales interni',
    'innermost intercostal muscle': 'intercostales intimi', 'cervical rotator': 'rotatores cervicis',
    'thoracic rotator': 'rotatores thoracis', 'lumbar rotator': 'rotatores lumborum',
    'lateral lumbar intertransversarius': 'intertransversarii laterales lumborum',
    'medial lumbar intertransversarius': 'intertransversarii mediales lumborum',
    'interspinalis thoracis': 'interspinales thoracis', 'set of dorsal interossei': 'interossei dorsales',
    'set of interspinales thoracis': 'interspinales thoracis',
    'set of lateral lumbar intertransversarius muscles': 'intertransversarii laterales lumborum',
    'set of medial lumbar intertransversarius muscles': 'intertransversarii mediales lumborum',
}
NO_PREFIX = {'diaphragm': 'Diaphragma', 'platysma': 'Platysma', 'aponeurosis of epicranius': 'Aponeurosis epicranialis'}
NEUTER = {'platysma'}
PART = {'clavicular': 'pars clavicularis', 'acromial': 'pars acromialis', 'spinal': 'pars spinalis',
        'descending': 'pars descendens', 'transverse': 'pars transversa', 'ascending': 'pars ascendens',
        'sternocostal': 'pars sternocostalis', 'abdominal': 'pars abdominalis', 'iliac': 'pars iliaca',
        'pubic': 'pars pubica', 'costal': 'pars costalis', 'lumbar': 'pars lumbalis', 'sternal': 'pars sternalis',
        'superficial': 'pars superficialis', 'deep': 'pars profunda', 'straight': 'pars recta',
        'oblique': 'pars obliqua', 'superior oblique': 'pars obliqua superior', 'inferior oblique': 'pars obliqua inferior',
        'vertical intermediate': 'pars verticalis', 'orbital': 'pars orbitalis', 'palpebral': 'pars palpebralis'}
HEAD = {'long': 'caput longum', 'short': 'caput breve', 'lateral': 'caput laterale', 'medial': 'caput mediale',
        'humeral': 'caput humerale', 'ulnar': 'caput ulnare', 'radial': 'caput radiale', 'oblique': 'caput obliquum',
        'transverse': 'caput transversum', 'humero-ulnar': 'caput humeroulnare', 'deep': 'caput profundum',
        'superficial': 'caput superficiale', 'upper': 'caput superius', 'lower': 'caput inferius'}
BELLY = {'anterior': 'venter anterior', 'posterior': 'venter posterior'}
SIDE_M = {'right': 'dexter', 'left': 'sinister'}
SIDE_MP = {'right': 'dextri', 'left': 'sinistri'}
LIMB = {('hand', 'right'): 'manus dextrae', ('hand', 'left'): 'manus sinistrae',
        ('foot', 'right'): 'pedis dextri', ('foot', 'left'): 'pedis sinistri'}

CARTILAGE = {'cricoid cartilage': ('Cartilago cricoidea', 'f'), 'thyroid cartilage': ('Cartilago thyroidea', 'f'),
             'arytenoid cartilage': ('Cartilago arytenoidea', 'f'), 'corniculate cartilage': ('Cartilago corniculata', 'f'),
             'cuneiform cartilage': ('Cartilago cuneiformis', 'f'), 'lateral nasal cartilage': ('Cartilago nasi lateralis', 'f'),
             'major alar cartilage': ('Cartilago alaris major', 'f'), 'septal nasal cartilage': ('Cartilago septi nasi', 'f'),
             'medial meniscus': ('Meniscus medialis', 'm'), 'lateral meniscus': ('Meniscus lateralis', 'm')}
LIGAMENT = {'interosseous membrane of forearm': ('Membrana interossea antebrachii', 'f'),
            'interosseous membrane of leg': ('Membrana interossea cruris', 'f'),
            'flexor retinaculum of wrist': ('Retinaculum musculorum flexorum manus', 'n'),
            'long plantar ligament': ('Ligamentum plantare longum', 'n'),
            'stylohyoid ligament': ('Ligamentum stylohyoideum', 'n'), 'thyrohyoid membrane': ('Membrana thyrohyoidea', 'f'),
            'lateral thyrohyoid ligament': ('Ligamentum thyrohyoideum laterale', 'n'),
            'median thyrohyoid ligament': ('Ligamentum thyrohyoideum medianum', 'n'),
            'median cricothyroid ligament': ('Ligamentum cricothyroideum medianum', 'n'),
            'hyo-epiglottic ligament': ('Ligamentum hyoepiglotticum', 'n'),
            'thyro-epiglottic ligament': ('Ligamentum thyroepiglotticum', 'n'), 'vocal ligament': ('Ligamentum vocale', 'n'),
            'inguinal ligament': ('Ligamentum inguinale', 'n')}
SIDE_ADJ = {('right', 'f'): 'dextra', ('left', 'f'): 'sinistra', ('right', 'n'): 'dextrum', ('left', 'n'): 'sinistrum',
            ('right', 'm'): 'dexter', ('left', 'm'): 'sinister'}
VERTEBRA = {'axis': 'C2'}
for kind, letter, count in (('cervical', 'C', 7), ('thoracic', 'T', 12), ('lumbar', 'L', 5)):
    for number in range(1, count + 1):
        ordinal = [key for key, value in ORD.items() if value == number][0]
        VERTEBRA[f'{ordinal} {kind} vertebra'] = f'{letter}{number}'


def next_vertebra(label):
    letter, number = label[0], int(label[1:])
    limits = {'C': 7, 'T': 12, 'L': 5}
    if number < limits[letter]:
        return f'{letter}{number + 1}'
    return {'C': 'T1', 'T': 'L1', 'L': 'S1'}[letter]


def split_side(name):
    side = ''
    match = re.search(r'\b(left|right) ', name)
    if match:
        side = match.group(1)
        name = (name[:match.start()] + name[match.end():]).replace('  ', ' ').strip()
    return side, name


def muscle_base(base):
    if base in MUSCLE:
        return MUSCLE[base]
    words = base.replace(' muscle', '').split()
    words = [word + 'eus' if word.endswith('oid') else word for word in words]
    return ' '.join(words)


def latin_muscle(english):
    """(латынь, сторона, признак неуверенности)"""
    text = english
    part = None
    match = re.match(r'^([a-z\- ]+?) (part|head|belly) of (.+)$', text)
    if match:
        adjective, kind, text = match.groups()
        table = {'part': PART, 'head': HEAD, 'belly': BELLY}[kind]
        part = table.get(adjective)
        if part is None:
            part = f'{"pars" if kind == "part" else "caput"} {adjective}'
    side, text = split_side(text)
    if text in VENTER:
        text, part = VENTER[text]
    limb = None
    match = re.match(r'^(.+) of (hand|foot)$', text)
    if match:
        text, limb = match.groups()
    number = None
    match = re.match(r'^(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth) (.+)$', text)
    if match:
        number, text = ROMAN[ORD[match.group(1)]], match.group(2)
    if text in NO_PREFIX:
        latin = NO_PREFIX[text]
    elif text in PLURAL:
        if limb:
            return 'Musculi ' + PLURAL[text] + f' {LIMB[(limb, side)]}', side
        latin = 'Musculi ' + PLURAL[text] + (f' {SIDE_MP[side]}' if side else '')
        return latin, side
    else:
        latin = 'Musculus ' + muscle_base(text)
    if number:
        latin += f' {number}'
    if limb:
        latin += f' {LIMB[(limb, side)]}'
    elif side:
        latin += ' ' + ({'right': 'dextrum', 'left': 'sinistrum'}[side] if text in NEUTER else SIDE_M[side])
    if part:
        latin += f', {part}'
    return latin, side


def latin_cartilage(english):
    side, text = split_side(english)
    if text == 'eighth to tenth costal cartilages':
        return f'Cartilagines costales VIII–X {"sinistrae" if side == "left" else "dextrae"}', side
    match = re.match(r'^(first|second|third|fourth|fifth|sixth|seventh) costal cartilage$', text)
    if match:
        return f'Cartilago costalis {ROMAN[ORD[match.group(1)]]} {SIDE_ADJ[(side, "f")]}', side
    match = re.match(r'^intervertebral disk of (.+)$', text)
    if match and match.group(1) in VERTEBRA:
        upper = VERTEBRA[match.group(1)]
        return f'Discus intervertebralis {upper}–{next_vertebra(upper)}', side
    if text in CARTILAGE:
        latin, gender = CARTILAGE[text]
        return (f'{latin} {SIDE_ADJ[(side, gender)]}' if side else latin), side
    return None, side


def latin_ligament(english):
    side, text = split_side(english)
    if text in LIGAMENT:
        latin, gender = LIGAMENT[text]
        if side and latin.endswith(' manus'):
            return latin + (' dextrae' if side == 'right' else ' sinistrae'), side
        return (f'{latin} {SIDE_ADJ[(side, gender)]}' if side else latin), side
    return None, side


# ----------------------------------------------------------------------------- данные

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
    return numpy.array(vertices, dtype=numpy.float64), numpy.array(faces, dtype=numpy.int64)


def slug(text):
    return re.sub(r'_+', '_', ''.join(char if char.isalnum() else '_' for char in text.lower())).strip('_')


def select_structures(root, boneMeshes):
    children = collections.defaultdict(list)
    names = {}
    with open(os.path.join(root, 'isa_inclusion_relation_list.txt')) as source:
        next(source)
        for line in source:
            parent, parentName, child, childName = line.rstrip('\n').split('\t')
            children[parent].append(child)
            names[parent], names[child] = parentName, childName
    elements = collections.defaultdict(list)
    with open(os.path.join(root, 'isa_element_parts.txt')) as source:
        next(source)
        for line in source:
            concept, name, element = line.rstrip('\n').split('\t')
            elements[concept].append(element)
            names[concept] = name
    byName = {}
    for concept, name in names.items():
        byName.setdefault(name, concept)

    def leaves(topName):
        seen, stack = set(), [byName[topName]]
        while stack:
            node = stack.pop()
            if node not in seen:
                seen.add(node)
                stack.extend(children.get(node, []))
        return sorted(node for node in seen if not children.get(node) and node in elements)

    picked = []
    used = set(boneMeshes)
    for system, tops in (('musculus', ['muscle organ', 'zone of muscle organ', 'head of muscle organ']),
                         ('cartilago', ['cartilage organ', 'costal cartilage'])):
        for top in tops:
            for concept in leaves(top):
                picked.append((system, concept))
    # части и головки мышц, лежащие в базе под общими «organ zone» / «head of organ»: после «of» —
    # название мышцы (без стороны)
    muscleNames = set()
    seen, stack = set(), [byName['muscle organ']]
    while stack:
        node = stack.pop()
        if node not in seen:
            seen.add(node)
            muscleNames.add(split_side(names[node])[1])
            stack.extend(children.get(node, []))
    muscleNames.add('trapezius')		# в BodyParts3D 4.0 нет понятия самой мышцы, только её частей
    taken = {concept for system, concept in picked}
    for concept in sorted(elements):
        if concept in taken or children.get(concept):
            continue
        match = re.match(r'^([a-z\- ]+?) (part|head) of (.+)$', names[concept])
        if match and split_side(match.group(3))[1] in muscleNames:
            picked.append(('musculus', concept))
    eye = ('check ligament', 'suspensory ligament')
    for concept in sorted(elements):
        name = names[concept]
        if children.get(concept) or any(word in name for word in eye):
            continue
        if re.search(r'\b(ligament|membrane|retinaculum)\b', name):
            picked.append(('ligamentum', concept))
    structures = []
    for system, concept in picked:
        meshes = [element for element in sorted(set(elements[concept])) if element not in used]
        if not meshes:
            continue
        used.update(meshes)
        structures.append({'system': system, 'fma': concept, 'english': names[concept], 'meshes': meshes})
    return structures


DUPLICATE_DISTANCE = 0.003	# вершина хряща 3.0 повторяет хрящ 4.0, если ближе 3 мм к нему
NASAL_DUPLICATE = 0.5		# часть хрящей носа 3.0 — дубликат, если таких вершин больше половины
MIN_PART = 30			# связные части сетки меньше 30 вершин — обрывки, не берутся


def structures_30(root, root30, structures):
    """Структуры BodyParts3D 3.0, которых нет в 4.0, в исходных координатах 4.0 (мм).

    Рёберные хрящи 3.0 — одна сетка на сторону: сросшиеся хрящи VIII–X (рёберная дуга) и обрывки; берётся
    основная часть без вершин, повторяющих хрящи I–VII из 4.0 (6–8 % вершин). Хрящи носа 3.0 — одна
    сетка; берутся части, которых нет среди хрящей носа 4.0."""
    import bp3d30_align
    objDir = os.path.join(root, 'isa_BP3D_4.0_obj_99')

    def tree_of(words):
        points = [read_obj(os.path.join(objDir, element + '.obj'))[0] / 1000.0 for structure in structures
                  if any(word in structure['english'] for word in words) for element in structure['meshes']]
        return cKDTree(numpy.vstack(points))
    costalTree = tree_of(['costal cartilage'])
    nasalTree = tree_of(['nasal cartilage', 'alar cartilage'])
    result = []
    for item in bp3d30_align.supplement(root, root30):
        english = item['english']
        if item['coveredBy']:
            print(f'3.0: {english} — в 4.0 есть целиком ({item["coveredBy"]})')
            continue
        vertices, faces = item['vertices'], item['faces']
        source = [f"3.0:{item['fma']}"]
        if english.endswith('costal cartilage') or english == 'set of nasal cartilages':
            costal = english.endswith('costal cartilage')
            for part in bp3d30_align.components(len(vertices), faces):
                if len(part) < MIN_PART:
                    continue
                near = (costalTree if costal else nasalTree).query(vertices[part])[0] < DUPLICATE_DISTANCE
                if costal:
                    part = part[~near]
                elif near.mean() > NASAL_DUPLICATE:
                    print(f'3.0: {english} — часть {len(part)} вершин есть в 4.0')
                    continue
                index = numpy.full(len(vertices), -1)
                index[part] = numpy.arange(len(part))
                partFaces = index[faces[(index[faces] >= 0).all(axis=1)]]
                points = vertices[part]
                if costal:
                    name = f'{english.split()[0]} eighth to tenth costal cartilages'
                else:
                    name = f'{"left" if points[:, 0].mean() > 0 else "right"} nasal cartilage'
                print(f'3.0: {english} — часть {len(part)} вершин → {name}')
                result.append({'system': 'cartilago', 'fma': item['fma'], 'english': name, 'meshes': source,
                               'raw': (points * 1000.0, partFaces)})
            continue
        if 'disk' in english:
            system = 'cartilago'
        elif 'ligament' in english:
            system = 'ligamentum'
        else:
            system = 'musculus'
        print(f'3.0: {english} — добавлена ({len(vertices)} вершин)')
        result.append({'system': system, 'fma': item['fma'], 'english': english, 'meshes': source,
                       'raw': (vertices * 1000.0, faces)})
    return result


def with_paths(bones, parentIndex):
    """Кости и все кости на путях между ними по дереву (через общего предка)."""
    def chain(bone):
        path = []
        while bone is not None:
            path.append(bone)
            bone = parentIndex[bone]
        return path
    result = set(bones)
    for first in bones:
        for second in bones:
            if first >= second:
                continue
            up, down = chain(first), chain(second)
            common = next(node for node in up if node in set(down))
            result.update(up[:up.index(common) + 1])
            result.update(down[:down.index(common) + 1])
    return sorted(result)


class Skinner:
    """Привязка вершин мягкой ткани к костям skeleton26 в нулевой позе."""

    def __init__(self, skeleton, binary):
        bonePoints, boneLabels = [], []
        for index, bone in enumerate(skeleton['bones']):
            for part in bone['mesh']:
                local = numpy.frombuffer(binary, '<i2', part['vertexCount'] * 3, part['vertexOffset']).reshape(-1, 3)
                points = local * skeleton['meshUnit'] + numpy.array(bone['pivot'])
                bonePoints.append(points)
                boneLabels.append(numpy.full(len(points), index))
        self.bonePoints = numpy.vstack(bonePoints)
        self.boneLabels = numpy.concatenate(boneLabels)
        self.tree = cKDTree(self.bonePoints)
        self.boneTrees = [cKDTree(self.bonePoints[self.boneLabels == index]) for index in range(len(skeleton['bones']))]
        indexOf = {bone['id']: index for index, bone in enumerate(skeleton['bones'])}
        self.parentIndex = [indexOf.get(bone['parent']) for bone in skeleton['bones']]
        self.indexOf = indexOf

    def skin(self, vertices, minShare=0.01, bindTo=None):
        """(first, second, weight, used, share, main) для вершин структуры. Кость считается местом
        прикрепления, если ближе 5 мм к ней не меньше доли minShare вершин (и не меньше трёх)."""
        tree, boneLabels, boneTrees, parentIndex = self.tree, self.boneLabels, self.boneTrees, self.parentIndex
        # привязка к костям. Допустимы только кости, которых структура касается (не меньше 1 %
        # вершин ближе 5 мм — места прикрепления): иначе бока туловища привязались бы к плечу,
        # лежащему рядом в анатомической позе. Вершина — к двум ближайшим допустимым костям.
        distances, indices = tree.query(vertices, k=48, distance_upper_bound=CONTACT)
        touching = collections.Counter()
        for rowLabels, rowDistances in zip(boneLabels[numpy.minimum(indices, len(boneLabels) - 1)], distances):
            for bone in set(rowLabels[numpy.isfinite(rowDistances)].tolist()):
                touching[bone] += 1
        allowed = [bone for bone, count in touching.items() if count >= max(3, minShare * len(vertices))]
        if not allowed:
            _, nearest = tree.query(vertices, k=1)
            allowed = [collections.Counter(boneLabels[nearest].tolist()).most_common(1)[0][0]]
        # одно прикрепление (второе — через сухожилие или тракт, которых нет в базе: портняжная,
        # напрягатель широкой фасции, малая приводящая): добавить кости, ближайшие хотя бы к 8 % вершин
        if len(allowed) < 2:
            _, nearest = tree.query(vertices, k=1)
            for bone, count in collections.Counter(boneLabels[nearest].tolist()).items():
                if count >= 0.08 * len(vertices) and bone not in allowed:
                    allowed.append(bone)
        # и кости на пути между местами прикрепления по дереву скелета: портняжная мышца (таз →
        # большеберцовая) лежит над бедренной, её середина должна идти с бедром
        allowed = with_paths(allowed, parentIndex)
        if bindTo:		# заданные кости (мениски — только большеберцовая)
            allowed = [self.indexOf[bone] for bone in bindTo]
        boneDistance = numpy.stack([boneTrees[bone].query(vertices)[0] for bone in allowed], axis=1)
        order = numpy.argsort(boneDistance, axis=1)
        rows = numpy.arange(len(vertices))
        first = numpy.array(allowed)[order[:, 0]]
        firstDistance = boneDistance[rows, order[:, 0]]
        if len(allowed) > 1:
            second = numpy.array(allowed)[order[:, 1]]
            secondDistance = boneDistance[rows, order[:, 1]]
        else:
            second = first.copy()
            secondDistance = numpy.full(len(vertices), numpy.inf)
        near = numpy.isfinite(secondDistance) & (secondDistance < firstDistance * 3 + 0.01)
        weight = numpy.ones(len(vertices))
        inverseFirst = 1 / numpy.maximum(firstDistance, 1e-4) ** 2
        inverseSecond = 1 / numpy.maximum(secondDistance, 1e-4) ** 2
        weight[near] = inverseFirst[near] / (inverseFirst[near] + inverseSecond[near])
        second[~near] = first[~near]
        # кости привязки структуры
        used = sorted(set(first.tolist()) | set(second.tolist()))
        if len(used) > 255:
            raise ValueError('too many bones')
        share = collections.Counter()
        for bone, value in zip(first, weight):
            share[int(bone)] += value
        for bone, value in zip(second, 1 - weight):
            share[int(bone)] += value
        main = max(share, key=share.get)
        return first, second, weight, used, share, main


def main():
    root = sys.argv[1]
    objDir = os.path.join(root, 'isa_BP3D_4.0_obj_99')
    skeleton = json.load(open(os.path.join(REPO, 'data', 'skeleton.json')))
    binary = open(os.path.join(REPO, skeleton['meshFile']), 'rb').read()
    transform = skeleton['transform']
    shift = numpy.array(transform['shift_m'])

    # точки костей в нулевой позе (для привязки)
    skinner = Skinner(skeleton, binary)
    boneMeshes = []
    entries = json.load(open(os.path.join(REPO, 'data', 'bones.json')))['bones']
    for entry in entries:
        boneMeshes.extend(entry['meshes'])

    structures = select_structures(root, boneMeshes)
    if len(sys.argv) > 2:
        structures += structures_30(root, sys.argv[2], structures)
    if len(sys.argv) > 3:
        import hra_knee
        for item in hra_knee.menisci(root, sys.argv[3]):
            # мениски прикреплены рогами к большеберцовой кости и при сгибании идут с ней; привязка и к бедру
            # тянула бы задние части менисков вслед за мыщелками
            structures.append({'system': 'cartilago', 'fma': '', 'english': item['english'], 'meshes': [item['source']],
                               'raw': (item['vertices'] * 1000.0, item['faces']),
                               'bindTo': [item['english'].split()[0] + '_tibia']})
    out = bytearray()
    records = []
    unsure = []
    for structure in structures:
        system = structure['system']
        english = structure['english']
        if system == 'musculus':
            latin, side = latin_muscle(english)
        elif system == 'cartilago':
            latin, side = latin_cartilage(english)
        else:
            latin, side = latin_ligament(english)
        if latin is None:
            unsure.append(english)
            continue
        vertexList, faceList, base = [], [], 0
        for element in structure['meshes']:
            if 'raw' in structure:
                vertices, faces = structure['raw']
            else:
                vertices, faces = read_obj(os.path.join(objDir, element + '.obj'))
            model = numpy.stack([vertices[:, 0], vertices[:, 2] - transform['zMin_mm'], -vertices[:, 1]], axis=1) / 1000.0
            model -= shift
            target = max(MIN_TRIANGLES, int(len(faces) * KEEP[system]))
            if len(faces) > target:
                model, faces = fast_simplification.simplify(model.astype(numpy.float32), faces.astype(numpy.int32),
                                                            target_reduction=1 - target / len(faces))
                model = model.astype(numpy.float64)
            vertexList.append(model)
            faceList.append(faces + base)
            base += len(model)
        vertices = numpy.vstack(vertexList)
        faces = numpy.vstack(faceList).astype(numpy.int64)
        if len(vertices) > 65535:
            raise ValueError(f'too many vertices: {english}')
        first, second, weight, used, share, main = skinner.skin(vertices, bindTo=structure.get('bindTo'))
        localIndex = {bone: position for position, bone in enumerate(used)}
        center = vertices.mean(axis=0)
        local = numpy.round((vertices - center) / UNIT).astype(numpy.int64)
        if numpy.abs(local).max() > 32767:
            raise ValueError(f'out of range: {english}')
        while len(out) % 4:
            out.append(0)
        vertexOffset = len(out)
        out += local.astype('<i2').tobytes()
        skinOffset = len(out)
        skin = numpy.stack([[localIndex[int(bone)] for bone in first], [localIndex[int(bone)] for bone in second],
                            numpy.round(weight * 255)], axis=1).astype(numpy.uint8)
        out += skin.tobytes()
        while len(out) % 4:
            out.append(0)
        indexOffset = len(out)
        out += faces.astype('<u2').tobytes()
        mainBone = skeleton['bones'][main]
        records.append({
            'id': slug(english), 'latin': latin, 'english': english, 'fma': structure['fma'], 'system': system,
            'side': side, 'region': mainBone['region'],
            'center': [round(float(value), 5) for value in center],
            'bones': [skeleton['bones'][bone]['id'] for bone in used],
            'attached': [skeleton['bones'][bone]['id'] for bone, value in share.most_common(4) if value > 0.08 * len(vertices)],
            'mesh': {'vertexOffset': vertexOffset, 'vertexCount': int(len(vertices)), 'skinOffset': skinOffset,
                     'indexOffset': indexOffset, 'indexCount': int(faces.size)},
            'source': structure['meshes'],
        })
    with open(os.path.join(REPO, 'meshes', 'soft.bin'), 'wb') as target:
        target.write(out)
    origin = 'BodyParts3D 4.0 (CC BY 4.0) — сетки; привязка и названия — skeleton26 (CC0)'
    if len(sys.argv) > 2:
        origin = ('BodyParts3D 4.0 и 3.0 (CC BY 4.0) — сетки; привязка и названия — skeleton26 (CC0); структуры 3.0 '
                  'перенесены на скелет 4.0 (tools/bp3d30_align.py), у них source — «3.0:FMA…»')
    if len(sys.argv) > 3:
        origin += ('; мениски — Human Reference Atlas, колено Visible Human Male (CC BY 4.0), перенесены на кости '
                   'skeleton26 (tools/hra_knee.py), у них source — «HRA:…»')
    summary = {'source': origin,
               'unit': UNIT, 'meshFile': 'meshes/soft.bin', 'structures': records}
    with open(os.path.join(REPO, 'data', 'soft.json'), 'w') as target:
        json.dump(summary, target, ensure_ascii=False, indent=1)
    counts = collections.Counter(record['system'] for record in records)
    triangles = collections.Counter()
    for record in records:
        triangles[record['system']] += record['mesh']['indexCount'] // 3
    print(f'{len(records)} structures {dict(counts)}, triangles {dict(triangles)}, bin {len(out) / 1e6:.1f} MB')
    if unsure:
        print('no Latin name, skipped:', unsure)


if __name__ == '__main__':
    main()
