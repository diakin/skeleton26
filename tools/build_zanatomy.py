#!/usr/bin/env python3
"""
skeleton26, этап 9: мышцы, связки и хрящи из Z-Anatomy, которых нет в BodyParts3D.

Использование:
    python3 tools/build_zanatomy.py <Startup.blend> <TA2.csv> [--dry]

Нужны data/skeleton.json, data/soft.json и data/za_transform.json (tools/za_align.py).
Выход:
    meshes/z-anatomy/structures.json — структуры слоя (латынь, система, сторона, кости привязки)
    meshes/z-anatomy/soft.bin        — сетки и привязка вершин к костям
Весь каталог meshes/z-anatomy/ — CC BY-SA 4.0 (сетки и латынь TA2.csv взяты из Z-Anatomy).

Что берётся: объекты коллекций «4: Muscular system» и «3: Joints» Z-Anatomy, кроме мест
прикрепления (.o*/.e*), подписей, фасций, сумок, влагалищ сухожилий и перегородок. Структура
пропускается, если она уже есть в слое BodyParts3D: 70 % её вершин ближе 3 мм к сеткам
data/soft.json. Сетки переносятся в систему skeleton26 смесью покостных подобий
(tools/za_align.py), прореживаются и привязываются к костям так же, как в этапе 8.
Латынь — из TA2.csv проекта Z-Anatomy (по английскому названию), сторона добавляется
согласованным прилагательным или словами «lateris dextri / sinistri».
"""
import collections
import json
import os
import re
import sys

import numpy
from scipy.spatial import cKDTree
import fast_simplification

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..')
sys.path.insert(0, HERE)
from zanatomy_blend import ZAnatomy  # noqa: E402
from za_align import Warp, load_za_bones  # noqa: E402
from build_soft import Skinner, slug, UNIT  # noqa: E402

TRIANGLE_BUDGET = 150000		# слой встраивается в один HTML вместе с остальными
MIN_TRIANGLES = 120
# кость — место прикрепления, если ближе 5 мм к ней 0,3 % вершин (в этапе 8 — 1 %): у сеток
# Z-Anatomy концы сухожилий узкие (прямая мышца живота у лобка), а руки в нулевой позе дальше
# от туловища. Сетки «.o/.e» Z-Anatomy для этого не годятся: часть из них лежит не на костях.
CONTACT_SHARE = 0.003
NEAR = 0.006			# вершина «у» сетки, если ближе 6 мм
INSIDE = 0.004			# часть мышцы внутри целой: 80 % вершин ближе 4 мм к одной структуре
SKIP_WORDS = re.compile(r'\b(fascia|fasciae|bursa|bursae|sheath|sheaths|septum|septa|tarsus|trochlea|frenula|'
                        r'vinculum|vincula|tela|region|fat pad|nucleus pulposus)\b', re.I)
SYNONYMS = [(r'\bcolli\b', 'cervicis'), (r'\bhead\b', 'part'), (r'\bscapular spinal\b', 'spinal'),
            (r'\babdominal oblique\b', 'oblique'), (r'\binterossei\b', 'interosseous'),
            (r'\blumbricals?\b', 'lumbrical'), (r'\bquadratus plantae\b', 'flexor accessorius'),
            (r'\bdisc\b', 'disk'), (r'\bbucinator\b', 'buccinator'), (r'\blumborum\b', 'lumbar'),
            (r'\bintertransversarii\b', 'intertransversarius'), (r'\binterspinales\b', 'interspinalis'),
            (r'\bflexor digiti minimi\b(?! brevis)', 'flexor digiti minimi brevis'), (r'\bparts\b', 'part')]
# группы, которые в BodyParts3D есть отдельными мышцами (вращатели, червеобразные и подошвенные
# межкостные стопы), — дубли
DUPLICATE_GROUPS = {'Rotatores', 'Lumbrical muscles of foot', 'Plantar interossei muscles'}
# не дубли, хотя по геометрии похожи: мышца века прилегает к мышце, поднимающей верхнее веко,
# и к глазодвигательным мышцам BodyParts3D; шилонижнечелюстная связка (к углу нижней челюсти)
# начинается рядом с шилоподъязычной (к малому рогу подъязычной кости)
NOT_DUPLICATE = {'Palpebral part of orbicularis oculi', 'Stylomandibular ligament'}
# исправления латыни TA2.csv Z-Anatomy (опечатки в капсулах и менисково-большеберцовых связках)
LATIN_FIX = {
    'Articular capsule of acromioclavicular joint': 'Capsula articularis articulationis acromioclavicularis',
    'Articular capsule of elbow joint': 'Capsula articularis articulationis cubiti',
    'Articular capsule of glenohumeral joint': 'Capsula articularis articulationis humeri',
    'Articular capsule of hip joint': 'Capsula articularis articulationis coxae',
    'Articular capsule of interphalangeal joint of great toe': 'Capsula articularis articulationis interphalangeae hallucis',
    'Articular capsule of knee joint': 'Capsula articularis articulationis genus',
    'Articular capsule of radiocarpal joint': 'Capsula articularis articulationis radiocarpalis',
    'Articular capsule of sternoclavicular joint': 'Capsula articularis articulationis sternoclavicularis',
    'Articular capsule of superior tibiofibular joint': 'Capsula articularis articulationis tibiofibularis',
    'Articular capsule of temporomandibular joint': 'Capsula articularis articulationis temporomandibularis',
    'Articular capsules of distal interphalangeal joints':
        'Capsulae articulares articulationum interphalangearum distalium manus',
    'Articular capsules of distal interphalangeal joints of foot':
        'Capsulae articulares articulationum interphalangearum distalium pedis',
    'Articular capsules of proximal interphalangeal joints':
        'Capsulae articulares articulationum interphalangearum proximalium manus',
    'Articular capsules of proximal interphalangeal joints of foot':
        'Capsulae articulares articulationum interphalangearum proximalium pedis',
    'Articular capsules of metacarpophalangeal joints': 'Capsulae articulares articulationum metacarpophalangearum',
    'Articular capsules of metatarsophalangeal joints': 'Capsulae articulares articulationum metatarsophalangearum',
    'Anterior meniscotibial ligament (Lateral meniscus)': 'Ligamentum meniscotibiale anterius menisci lateralis',
    'Anterior meniscotibial ligament (Medial meniscus)': 'Ligamentum meniscotibiale anterius menisci medialis',
    'Posterior meniscotibial ligament (Lateral meniscus)': 'Ligamentum meniscotibiale posterius menisci lateralis',
    'Posterior meniscotibial ligament (Medial meniscus)': 'Ligamentum meniscotibiale posterius menisci medialis',
}
TENDINOUS = re.compile(r'\b(tendon|aponeurosis|tract|linea|arch|ring|raphe)\b', re.I)
LATIN_NOT_MUSCLE = {'galea', 'tractus', 'linea', 'arcus', 'anulus', 'tendo', 'aponeurosis', 'pars', 'partes',
                    'caput', 'venter', 'musculus', 'musculi'}
DROP_WORDS = {'left', 'right', 'muscle', 'muscles', 'the', 'of', 'hand', 'foot', 'manus', 'pedis'}
CARTILAGE_WORDS = re.compile(r'\b(cartilage|disc|disk|meniscus|labrum)\b', re.I)
LIGAMENT_WORDS = re.compile(r'\b(ligament|ligaments|capsule|capsules|membrane|retinaculum|cord|syndesmosis)\b', re.I)
SIDE_ADJECTIVE = {
    'm': ('dexter', 'sinister'), 'f': ('dextra', 'sinistra'), 'n': ('dextrum', 'sinistrum'),
    'mp': ('dextri', 'sinistri'), 'fp': ('dextrae', 'sinistrae'), 'np': ('dextra', 'sinistra')}
GENDER = {'musculus': 'm', 'musculi': 'mp', 'ligamentum': 'n', 'ligamenta': 'np', 'capsula': 'f', 'capsulae': 'fp',
          'membrana': 'f', 'discus': 'm', 'meniscus': 'm', 'labrum': 'n', 'cartilago': 'f', 'retinaculum': 'n',
          'tendo': 'm', 'aponeurosis': 'f', 'chorda': 'f', 'arcus': 'm', 'corpus': 'n', 'venter': 'm', 'caput': 'n',
          'pars': 'f', 'partes': 'fp', 'galea': 'f', 'tractus': 'm', 'capsulae': 'fp', 'zona': 'f', 'anulus': 'm', 'raphe': 'f', 'lamina': 'f', 'stratum': 'n'}


def read_ta2(path):
    table = {}
    with open(path, encoding='utf-8-sig') as source:
        for line in source:
            parts = line.strip().strip('"').split(';')
            if len(parts) >= 3 and parts[1].strip() and parts[2].strip():
                table.setdefault(parts[1].strip().lower(), parts[2].strip())
    return table


def latin_name(base, side, ta2, system):
    lower = base.lower()
    latin = LATIN_FIX.get(base)
    for key in () if latin else (lower, re.sub(r' muscles?$', '', lower), re.sub(r'^\((.*)\)$', r'\1', lower)):
        if key in ta2:
            latin = ta2[key]
            break
    if latin is None:
        return None
    latin = latin.replace('(', '').replace(')', '').strip()
    latin = re.sub(r'^Tendon ', 'Tendo ', latin)
    first = latin.split()[0].lower()
    if system == 'musculus' and first not in LATIN_NOT_MUSCLE:
        # TA2 даёт «Bucinator», «Levatores costarum» без родового слова
        latin = ('Musculi ' if first.endswith(('es', 'i')) else 'Musculus ') + latin[0].lower() + latin[1:]
    latin = latin[0].upper() + latin[1:].lower() if latin.split()[0] == 'Symphysis' else latin[0].upper() + latin[1:]
    if side:
        first = latin.split()[0].lower()
        position = 0 if side == 'right' else 1
        if first in GENDER:
            latin += ' ' + SIDE_ADJECTIVE[GENDER[first]][position]
        else:
            latin += ', lateris ' + ('dextri' if side == 'right' else 'sinistri')
    return latin


def name_key(text):
    """Набор слов названия без стороны и служебных слов, с синонимами: «Iliocostalis colli muscle»
    и «left iliocostalis cervicis» дают один ключ."""
    text = re.sub(r'[()]', ' ', text.lower()).replace('-', ' ')
    for pattern, replacement in SYNONYMS:
        text = re.sub(pattern, replacement, text)
    return frozenset(word for word in text.split() if word not in DROP_WORDS)


def area(points, faces):
    return float(numpy.linalg.norm(numpy.cross(points[faces[:, 1]] - points[faces[:, 0]],
                                               points[faces[:, 2]] - points[faces[:, 0]]), axis=1).sum() / 2)


def classify(base, collection):
    if SKIP_WORDS.search(base):
        return None
    if LIGAMENT_WORDS.search(base):
        return 'ligamentum'
    if CARTILAGE_WORDS.search(base):
        return 'cartilago'
    if collection == '4: Muscular system':
        return 'musculus'
    return 'ligamentum'


def main():
    blend_path, ta2_path = sys.argv[1], sys.argv[2]
    dry = '--dry' in sys.argv
    za = ZAnatomy(blend_path)
    collections_data = za.collections()
    ta2 = read_ta2(ta2_path)
    skeleton = json.load(open(os.path.join(REPO, 'data', 'skeleton.json')))
    binary = open(os.path.join(REPO, skeleton['meshFile']), 'rb').read()
    soft = json.load(open(os.path.join(REPO, 'data', 'soft.json')))
    soft_binary = open(os.path.join(REPO, soft['meshFile']), 'rb').read()
    transform = json.load(open(os.path.join(REPO, 'data', 'za_transform.json')))
    warp = Warp(transform, load_za_bones(za, transform))

    # точки уже имеющихся мягких тканей (BodyParts3D), для отсева дублей
    existing, existing_labels, existing_area = [], [], []
    for index, record in enumerate(soft['structures']):
        mesh = record['mesh']
        local = numpy.frombuffer(soft_binary, '<i2', mesh['vertexCount'] * 3, mesh['vertexOffset']).reshape(-1, 3)
        points = local * soft['unit'] + numpy.array(record['center'])
        faces = numpy.frombuffer(soft_binary, '<u2', mesh['indexCount'], mesh['indexOffset']).reshape(-1, 3).astype(int)
        existing.append(points)
        existing_labels.append(numpy.full(len(points), index))
        existing_area.append(area(points, faces))
    existing_systems = [record['system'] for record in soft['structures']]
    existing_points = numpy.vstack(existing)
    existing_labels = numpy.concatenate(existing_labels)
    existing_tree = cKDTree(existing_points)
    existing_keys = {name_key(record['english']) for record in soft['structures']}
    # мышцы, которые в BodyParts3D есть частями («acromial part of deltoid») — целая мышца Z-Anatomy дубль;
    # и наоборот, часть мышцы Z-Anatomy, если в BodyParts3D есть целая
    whole_of_parts = set()
    for record in soft['structures']:
        match = re.match(r'^.+? (part|head|belly) of (.+)$', record['english'])
        if match:
            whole_of_parts.add(name_key(match.group(2)))

    def duplicate_of(vertices, triangles, system):
        """Названия структур BodyParts3D, которые эта сетка повторяет, или пустой список."""
        distance, index = existing_tree.query(vertices)
        labels = existing_labels[index]
        same = numpy.array([existing_systems[label] == system for label in labels])
        counts = collections.Counter(labels[(distance < NEAR) & same].tolist())
        # часть мышцы (головка, брюшко, сухожилие) или хряща целиком внутри одной имеющейся структуры.
        # Не для связок: короткая связка лежит вплотную к соседней (подошвенная пяточно-кубовидная
        # под длинной подошвенной, шилонижнечелюстная у шилоподъязычной), но это другая структура
        if system != 'ligamentum':
            inside = collections.Counter(labels[(distance < INSIDE) & same].tolist())
            for label, count in inside.items():
                if count >= 0.8 * len(vertices):
                    return [soft['structures'][label]['english']]
        # та же структура или группа: 60 % вершин у структур, которые сами на 40 % лежат у неё,
        # и площади сравнимы (вращатели под многораздельной мышцей — не дубль)
        own_tree = cKDTree(vertices)
        contained = [label for label, count in counts.items() if count >= 0.05 * len(vertices)
                     and (own_tree.query(existing[label])[0] < NEAR).mean() >= 0.4]
        if not contained:
            return []
        cover = numpy.isin(labels, contained) & (distance < NEAR) & same
        ratio = sum(existing_area[label] for label in contained) / max(area(vertices, triangles), 1e-9)
        if cover.mean() >= 0.6 and ratio >= 0.5:
            return [soft['structures'][label]['english'] for label in contained]
        return []

    candidates = []
    skipped = collections.defaultdict(list)
    for collection in ('4: Muscular system', '3: Joints'):
        for name in sorted(za.members(collection, collections_data)):
            if re.search(r'\.(o|e)\d*[lr]?$', name) or name.endswith(('.j', '.i', '.t', '.s', '.g')):
                continue
            match = re.match(r'^(.*)\.(l|r)$', name)
            base, side = (match.group(1), {'l': 'left', 'r': 'right'}[match.group(2)]) if match else (name, '')
            base = base.strip()
            system = classify(base, collection)
            if system is None:
                skipped['не входит в слой (фасция, сумка, влагалище …)'].append(name)
                continue
            evaluated = za.evaluated(name)
            if evaluated is None:
                skipped['неподдерживаемый модификатор или пустая сетка'].append(name)
                continue
            vertices, triangles = evaluated
            if len(triangles) < 4:
                skipped['пустая сетка'].append(name)
                continue
            part_match = re.match(r'^.+? (part|head|belly|parts) of (.+)$', base)
            # шейная, грудная, поясничная часть мышцы, которая в слое BodyParts3D есть целиком
            # (многораздельная из BodyParts3D 3.0 — от крестца до шеи)
            region_match = re.match(r'^(\w+) (colli|thoracis|lumborum) muscles?$', base)
            if (name_key(base) in existing_keys or name_key(base) in whole_of_parts or base in DUPLICATE_GROUPS
                    or (part_match and name_key(part_match.group(2)) in existing_keys)
                    or (region_match and name_key(region_match.group(1)) in existing_keys)):
                skipped['уже есть в слое BodyParts3D (название)'].append(name)
                continue
            vertices = warp(vertices)
            same = [] if base in NOT_DUPLICATE else duplicate_of(vertices, triangles, system)
            latin = latin_name(base, side, ta2, system)
            if latin is None and not same:
                skipped['нет латинского названия в TA2'].append(name)
                continue
            candidates.append({'name': name, 'base': base, 'side': side, 'system': system, 'latin': latin,
                               'vertices': vertices, 'triangles': triangles, 'same': same})
    # дубль по геометрии — решение общее для левой и правой: правая и левая сетки BodyParts3D
    # различаются, и порог срабатывает то с одной стороны, то с обеих
    duplicate_bases = {item['base'] for item in candidates if item['same']}
    kept = []
    for item in candidates:
        if item['base'] not in duplicate_bases:
            kept.append(item)
        elif item['same']:
            skipped['уже есть в слое BodyParts3D (геометрия)'].append(f"{item['name']} = {'; '.join(item['same'])}")
        else:
            skipped['уже есть в слое BodyParts3D (геометрия)'].append(f"{item['name']} = как сетка другой стороны")
    candidates = kept
    total = sum(len(item['triangles']) for item in candidates)
    keep = min(1.0, TRIANGLE_BUDGET / max(total, 1))
    print(f'candidates {len(candidates)}, triangles {total}, keep {keep:.3f}')
    for reason, names in skipped.items():
        print(f'  skipped {len(names)}: {reason}')
    if dry:
        for item in candidates:
            print(f"   {item['system']:10s} {len(item['triangles']):6d}  {item['name']}  —  {item['latin']}")
        return

    skinner = Skinner(skeleton, binary)
    out = bytearray()
    records = []
    for item in candidates:
        vertices, faces = item['vertices'], item['triangles']
        target = max(MIN_TRIANGLES, int(len(faces) * keep))
        if len(faces) > target:
            vertices, faces = fast_simplification.simplify(vertices.astype(numpy.float32), faces.astype(numpy.int32),
                                                           target_reduction=1 - target / len(faces))
            vertices = vertices.astype(numpy.float64)
        faces = numpy.asarray(faces, dtype=numpy.int64)
        used_vertices = numpy.unique(faces)		# убрать вершины без граней
        remap = numpy.full(len(vertices), -1)
        remap[used_vertices] = numpy.arange(len(used_vertices))
        vertices, faces = vertices[used_vertices], remap[faces]
        if len(vertices) > 65535:
            raise ValueError(f"too many vertices: {item['name']}")
        first, second, weight, used, share, main_bone = skinner.skin(vertices, CONTACT_SHARE)
        local_index = {bone: position for position, bone in enumerate(used)}
        center = vertices.mean(axis=0)
        local = numpy.round((vertices - center) / UNIT).astype(numpy.int64)
        if numpy.abs(local).max() > 32767:
            raise ValueError(f"out of range: {item['name']}")
        while len(out) % 4:
            out.append(0)
        vertex_offset = len(out)
        out += local.astype('<i2').tobytes()
        skin_offset = len(out)
        skin = numpy.stack([[local_index[int(bone)] for bone in first], [local_index[int(bone)] for bone in second],
                            numpy.round(weight * 255)], axis=1).astype(numpy.uint8)
        out += skin.tobytes()
        while len(out) % 4:
            out.append(0)
        index_offset = len(out)
        out += faces.astype('<u2').tobytes()
        english = item['base'] + (f" ({item['side']})" if item['side'] else '')
        records.append({
            'id': 'za_' + slug(english), 'latin': item['latin'], 'english': english, 'system': item['system'],
            'side': item['side'], 'region': skeleton['bones'][main_bone]['region'],
            'center': [round(float(value), 5) for value in center],
            'bones': [skeleton['bones'][bone]['id'] for bone in used],
            'attached': [skeleton['bones'][bone]['id'] for bone, value in share.most_common(4)
                         if value > 0.08 * len(vertices)],
            'mesh': {'vertexOffset': vertex_offset, 'vertexCount': int(len(vertices)), 'skinOffset': skin_offset,
                     'indexOffset': index_offset, 'indexCount': int(faces.size)},
            'source': item['name'], 'license': 'CC BY-SA 4.0',
        })
        if TENDINOUS.search(item['base']):
            records[-1]['tendinous'] = True

    os.makedirs(os.path.join(REPO, 'meshes', 'z-anatomy'), exist_ok=True)
    with open(os.path.join(REPO, 'meshes', 'z-anatomy', 'soft.bin'), 'wb') as target:
        target.write(out)
    summary = {'source': 'Z-Anatomy (CC BY-SA 4.0), основана на BodyParts3D; перенос, привязка и латынь — '
                         'skeleton26; весь слой — CC BY-SA 4.0',
               'unit': UNIT, 'meshFile': 'meshes/z-anatomy/soft.bin', 'license': 'CC BY-SA 4.0',
               'structures': records,
               'skipped': {reason: sorted(names) for reason, names in skipped.items()}}
    with open(os.path.join(REPO, 'meshes', 'z-anatomy', 'structures.json'), 'w') as target:
        json.dump(summary, target, ensure_ascii=False, indent=1)
    counts = collections.Counter(record['system'] for record in records)
    triangles = sum(record['mesh']['indexCount'] // 3 for record in records)
    print(f'{len(records)} structures {dict(counts)}, triangles {triangles}, bin {len(out) / 1e6:.2f} MB')


if __name__ == '__main__':
    main()
