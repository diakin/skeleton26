#!/usr/bin/env python3
"""
skeleton26, этап 1: импорт костей из BodyParts3D 4.0.

Использование:
    python3 tools/import_bp3d.py <каталог BodyParts3D> [<каталог вывода data/>]

Каталог BodyParts3D должен содержать списки isa_inclusion_relation_list.txt,
isa_element_parts.txt и распакованный архив isa_BP3D_4.0_obj_99/ (сетки OBJ). Всё это
лежит на https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html (CC BY 4.0).

Кости — листья понятия FMA «bone organ» (FMA5018) в иерархии is-a плюс три части грудины
(в BodyParts3D грудина не лист «bone organ», а три понятия: рукоятка, тело, мечевидный
отросток). Для каждой кости: номер FMA, английское название FMA, латинское название
(Terminologia Anatomica 2), сторона, область, группа, сетки (номера FJ), число вершин и
треугольников, габарит в мм.

Особые случаи BodyParts3D 4.0:
- у подъязычной кости две одинаковые сетки (FJ2772 и FJ3201) — берётся одна;
- сесамовидные кости стопы — одно понятие на сторону с двумя сетками; делятся на медиальную
  (ближе к средней линии) и латеральную;
- три части грудины — отдельные записи с общим полем bone = «Sternum».
Слуховых косточек и копчика в BodyParts3D 4.0 нет.

Вывод: data/bones.json и data/bones.csv.
"""
import hashlib
import collections
import csv
import json
import os
import sys

BONE_ORGAN = 'FMA5018'
STERNUM_PARTS = [('FMA7486', 'manubrium'), ('FMA7487', 'body of sternum'), ('FMA7488', 'xiphoid process')]

ROMAN = ['', 'I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII']
ORDINALS = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5, 'sixth': 6, 'seventh': 7,
            'eighth': 8, 'ninth': 9, 'tenth': 10, 'eleventh': 11, 'twelfth': 12}

# Латинские названия TA2. Род нужен для согласования «dexter/sinister»: m, f, n.
SINGLE = {
    'atlas': ('Atlas', 'columna vertebralis', 'vertebrae cervicales'),
    'axis': ('Axis', 'columna vertebralis', 'vertebrae cervicales'),
    'sacrum': ('Os sacrum', 'columna vertebralis', 'os sacrum'),
    'frontal bone': ('Os frontale', 'cranium', 'neurocranium'),
    'occipital bone': ('Os occipitale', 'cranium', 'neurocranium'),
    'sphenoid bone': ('Os sphenoidale', 'cranium', 'neurocranium'),
    'ethmoid': ('Os ethmoidale', 'cranium', 'neurocranium'),
    'vomer': ('Vomer', 'cranium', 'viscerocranium'),
    'mandible': ('Mandibula', 'cranium', 'viscerocranium'),
    'hyoid bone': ('Os hyoideum', 'cranium', 'os hyoideum'),
    'manubrium': ('Manubrium sterni', 'thorax', 'sternum'),
    'body of sternum': ('Corpus sterni', 'thorax', 'sternum'),
    'xiphoid process': ('Processus xiphoideus', 'thorax', 'sternum'),
}

# Парные кости: английское (без стороны) -> (латынь, род, область, группа)
PAIRED = {
    'parietal bone': ('Os parietale', 'n', 'cranium', 'neurocranium'),
    'temporal bone': ('Os temporale', 'n', 'cranium', 'neurocranium'),
    'maxilla': ('Maxilla', 'f', 'cranium', 'viscerocranium'),
    'nasal bone': ('Os nasale', 'n', 'cranium', 'viscerocranium'),
    'lacrimal bone': ('Os lacrimale', 'n', 'cranium', 'viscerocranium'),
    'zygomatic bone': ('Os zygomaticum', 'n', 'cranium', 'viscerocranium'),
    'palatine bone': ('Os palatinum', 'n', 'cranium', 'viscerocranium'),
    'inferior nasal concha': ('Concha nasalis inferior', 'f', 'cranium', 'viscerocranium'),
    'clavicle': ('Clavicula', 'f', 'membrum superius', 'cingulum pectorale'),
    'scapula': ('Scapula', 'f', 'membrum superius', 'cingulum pectorale'),
    'humerus': ('Humerus', 'm', 'membrum superius', 'brachium'),
    'radius': ('Radius', 'm', 'membrum superius', 'antebrachium'),
    'ulna': ('Ulna', 'f', 'membrum superius', 'antebrachium'),
    'scaphoid': ('Os scaphoideum', 'n', 'membrum superius', 'ossa carpi'),
    'lunate': ('Os lunatum', 'n', 'membrum superius', 'ossa carpi'),
    'triquetral': ('Os triquetrum', 'n', 'membrum superius', 'ossa carpi'),
    'pisiform': ('Os pisiforme', 'n', 'membrum superius', 'ossa carpi'),
    'trapezium': ('Os trapezium', 'n', 'membrum superius', 'ossa carpi'),
    'trapezoid': ('Os trapezoideum', 'n', 'membrum superius', 'ossa carpi'),
    'capitate': ('Os capitatum', 'n', 'membrum superius', 'ossa carpi'),
    'hamate': ('Os hamatum', 'n', 'membrum superius', 'ossa carpi'),
    'hip bone': ('Os coxae', 'n', 'membrum inferius', 'cingulum pelvicum'),
    'femur': ('Femur', 'n', 'membrum inferius', 'femur'),
    'patella': ('Patella', 'f', 'membrum inferius', 'genu'),
    'tibia': ('Tibia', 'f', 'membrum inferius', 'crus'),
    'fibula': ('Fibula', 'f', 'membrum inferius', 'crus'),
    'talus': ('Talus', 'm', 'membrum inferius', 'ossa tarsi'),
    'calcaneus': ('Calcaneus', 'm', 'membrum inferius', 'ossa tarsi'),
    'cuboid bone': ('Os cuboideum', 'n', 'membrum inferius', 'ossa tarsi'),
    'medial cuneiform bone': ('Os cuneiforme mediale', 'n', 'membrum inferius', 'ossa tarsi'),
    'intermediate cuneiform bone': ('Os cuneiforme intermedium', 'n', 'membrum inferius', 'ossa tarsi'),
    'lateral cuneiform bone': ('Os cuneiforme laterale', 'n', 'membrum inferius', 'ossa tarsi'),
}

SIDE_ADJ = {('right', 'm'): 'dexter', ('right', 'f'): 'dextra', ('right', 'n'): 'dextrum',
            ('left', 'm'): 'sinister', ('left', 'f'): 'sinistra', ('left', 'n'): 'sinistrum'}
HAND_SIDE = {'right': 'manus dextrae', 'left': 'manus sinistrae'}
FOOT_SIDE = {'right': 'pedis dextri', 'left': 'pedis sinistri'}

FINGER = {'thumb': 'pollicis', 'index finger': 'indicis', 'middle finger': 'digiti medii',
          'ring finger': 'digiti anularis', 'little finger': 'digiti minimi'}
TOE = {'big toe': 'hallucis', 'second toe': 'digiti secundi', 'third toe': 'digiti tertii',
       'fourth toe': 'digiti quarti', 'little toe': 'digiti minimi'}
PHALANX = {'proximal': 'proximalis', 'middle': 'media', 'distal': 'distalis'}


def split_side(name):
    for side in ('right', 'left'):
        if name.startswith(side + ' '):
            return side, name[len(side) + 1:]
        for marker in (' of ' + side + ' ',):
            if marker in name:
                return side, name.replace(side + ' ', '', 1)
    return '', name


def latin_name(english):
    """(латынь, сторона, область, группа) для английского названия FMA."""
    if english in SINGLE:
        latin, region, group = SINGLE[english]
        return latin, '', region, group
    words = english.split()
    # позвонки: «eighth thoracic vertebra»
    if len(words) == 3 and words[2] == 'vertebra' and words[0] in ORDINALS:
        number = ROMAN[ORDINALS[words[0]]]
        kind = {'cervical': ('Vertebra cervicalis', 'vertebrae cervicales'),
                'thoracic': ('Vertebra thoracica', 'vertebrae thoracicae'),
                'lumbar': ('Vertebra lumbalis', 'vertebrae lumbales')}[words[1]]
        return f'{kind[0]} {number}', '', 'columna vertebralis', kind[1]
    side, rest = split_side(english)
    if not side:
        raise ValueError(f'unknown bone: {english}')
    # рёбра: «eighth rib»
    if rest.endswith(' rib') and rest.split()[0] in ORDINALS:
        number = ROMAN[ORDINALS[rest.split()[0]]]
        return f'Costa {number} {SIDE_ADJ[(side, "f")]}', side, 'thorax', 'costae'
    # фаланги: «distal phalanx of thumb», «middle phalanx of fourth toe»
    if ' phalanx of ' in rest:
        level, digit = rest.split(' phalanx of ')
        if digit in FINGER:
            return (f'Phalanx {PHALANX[level]} {FINGER[digit]} {HAND_SIDE[side]}', side,
                    'membrum superius', 'ossa digitorum manus')
        return (f'Phalanx {PHALANX[level]} {TOE[digit]} {FOOT_SIDE[side]}', side,
                'membrum inferius', 'ossa digitorum pedis')
    # пястные и плюсневые: «third metacarpal bone»
    for english_kind, latin_kind, limb, group, side_words in (
            ('metacarpal bone', 'Os metacarpi', 'membrum superius', 'ossa metacarpi', HAND_SIDE),
            ('metatarsal bone', 'Os metatarsi', 'membrum inferius', 'ossa metatarsi', FOOT_SIDE)):
        if rest.endswith(' ' + english_kind):
            number = ROMAN[ORDINALS[rest.split()[0]]]
            return f'{latin_kind} {number} {side_words[side]}', side, limb, group
    if rest == 'navicular bone of foot':
        return f'Os naviculare {SIDE_ADJ[(side, "n")]}', side, 'membrum inferius', 'ossa tarsi'
    if rest == 'sesamoid bone of foot':
        return f'Os sesamoideum {FOOT_SIDE[side]}', side, 'membrum inferius', 'ossa sesamoidea pedis'
    if rest in PAIRED:
        latin, gender, region, group = PAIRED[rest]
        return f'{latin} {SIDE_ADJ[(side, gender)]}', side, region, group
    raise ValueError(f'unknown bone: {english}')


def read_obj(path):
    vertices = []
    triangles = 0
    with open(path) as source:
        for line in source:
            if line.startswith('v '):
                vertices.append(tuple(float(value) for value in line.split()[1:4]))
            elif line.startswith('f '):
                triangles += len(line.split()) - 3
    return vertices, triangles


def mesh_key(path):
    """Содержимое сетки без комментариев — для поиска одинаковых сеток."""
    with open(path, 'rb') as source:
        return hashlib.md5(b''.join(line for line in source if not line.startswith(b'#'))).hexdigest()


def mesh_info(path):
    vertices, triangles = read_obj(path)
    low = [min(vertex[axis] for vertex in vertices) for axis in range(3)]
    high = [max(vertex[axis] for vertex in vertices) for axis in range(3)]
    return len(vertices), triangles, low, high


def main():
    root = sys.argv[1]
    outDir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), '..', 'data')
    objDir = os.path.join(root, 'isa_BP3D_4.0_obj_99')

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

    descendants, stack = set(), [BONE_ORGAN]
    while stack:
        node = stack.pop()
        if node not in descendants:
            descendants.add(node)
            stack.extend(children.get(node, []))
    concepts = sorted(node for node in descendants if not children.get(node) and node in elements)
    concepts += [fma for fma, name in STERNUM_PARTS]

    bones = []

    def add_bone(fma, english, latin, side, region, group, meshes, bone=None):
        vertexCount, triangleCount, low, high = 0, 0, [1e9] * 3, [-1e9] * 3
        for element in meshes:
            count, triangles, meshLow, meshHigh = mesh_info(os.path.join(objDir, element + '.obj'))
            vertexCount += count
            triangleCount += triangles
            low = [min(low[axis], meshLow[axis]) for axis in range(3)]
            high = [max(high[axis], meshHigh[axis]) for axis in range(3)]
        bones.append({
            'fma': fma, 'english': english, 'latin': latin, 'bone': bone or latin, 'side': side,
            'region': region, 'group': group, 'meshes': meshes, 'vertices': vertexCount,
            'triangles': triangleCount,
            'bounds_mm': [[round(value, 1) for value in low], [round(value, 1) for value in high]],
        })

    for fma in concepts:
        english = names[fma]
        latin, side, region, group = latin_name(english)
        meshes, seen = [], set()
        for element in sorted(set(elements[fma])):
            key = mesh_key(os.path.join(objDir, element + '.obj'))
            if key not in seen:		# одинаковые сетки (подъязычная кость)
                seen.add(key)
                meshes.append(element)
        if group == 'ossa sesamoidea pedis' and len(meshes) == 2:
            # ближе к средней линии (меньше |x|) — медиальная
            centers = {element: sum(mesh_info(os.path.join(objDir, element + '.obj'))[2][0:1] +
                                    mesh_info(os.path.join(objDir, element + '.obj'))[3][0:1]) / 2
                       for element in meshes}
            medial, lateral = sorted(meshes, key=lambda element: abs(centers[element]))
            footSide = FOOT_SIDE[side]
            add_bone(fma, english + ' (medial)', f'Os sesamoideum mediale {footSide}', side, region, group, [medial])
            add_bone(fma, english + ' (lateral)', f'Os sesamoideum laterale {footSide}', side, region, group, [lateral])
            continue
        add_bone(fma, english, latin, side, region, group, meshes,
                 'Sternum' if group == 'sternum' else None)
    order = ['cranium', 'columna vertebralis', 'thorax', 'membrum superius', 'membrum inferius']
    bones.sort(key=lambda bone: (order.index(bone['region']), bone['group'], bone['side'], bone['latin']))

    os.makedirs(outDir, exist_ok=True)
    with open(os.path.join(outDir, 'bones.json'), 'w') as target:
        json.dump({'source': 'BodyParts3D 4.0, isa_BP3D_4.0_obj_99 (CC BY 4.0, '
                             'https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html)',
                   'units': 'mm, BodyParts3D axes', 'bones': bones}, target, ensure_ascii=False, indent=1)
    with open(os.path.join(outDir, 'bones.csv'), 'w', newline='') as target:
        writer = csv.writer(target)
        writer.writerow(['latin', 'bone', 'english', 'fma', 'side', 'region', 'group', 'meshes', 'vertices', 'triangles'])
        for bone in bones:
            writer.writerow([bone['latin'], bone['bone'], bone['english'], bone['fma'], bone['side'], bone['region'],
                             bone['group'], ' '.join(bone['meshes']), bone['vertices'], bone['triangles']])
    print(f'{len(bones)} entries, {len(set(bone["bone"] for bone in bones))} bones, '
          f'{sum(len(bone["meshes"]) for bone in bones)} meshes, {sum(bone["triangles"] for bone in bones)} triangles')
    for region in order:
        print(f'  {region}: {sum(1 for bone in bones if bone["region"] == region)}')


if __name__ == '__main__':
    main()
