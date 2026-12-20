#!/usr/bin/env python3
"""
skeleton26: мениски коленного сустава из Human Reference Atlas, перенесённые на кости skeleton26.

В BodyParts3D (ни в 4.0, ни в 3.0) менисков нет. Они взяты из эталонного органа «knee» Human
Reference Atlas (HRA), мужское левое и правое колено v1.2, построенного по Visible Human Male
(https://humanatlas.io/3d-reference-library, CC BY 4.0):
    https://cdn.humanatlas.io/digital-objects/ref-organ/knee-male-left/v1.2/assets/3d-vh-m-knee-l.glb
    https://cdn.humanatlas.io/digital-objects/ref-organ/knee-male-right/v1.2/assets/3d-vh-m-knee-r.glb

Суставной хрящ колена из того же файла («articular_cartilage_of_knee») не берётся: это не покрышка
мыщелков, а несколько открытых полос с дырами (324 вершины, 24,7 см²), см. docs/HRA_KNEE.md.

Использование:
    python3 tools/hra_knee.py <каталог BodyParts3D 4.0> <каталог с двумя файлами .glb>

Как переносится (для каждого колена отдельно):
  1. Оси HRA (x влево, y вверх, z вперёд, м) переводятся в исходные оси BodyParts3D (x влево, y назад,
     z вверх).
  2. Бедренная, большеберцовая, малоберцовая кости и надколенник HRA совмещаются с костями
     BodyParts3D 4.0 той же стороны подобием (ICP с парами в обе стороны), только в шаре радиусом 8 см
     вокруг центра сустава: тело другого человека, и длинные кости целиком совпадают хуже (невязка
     бедра 5 мм, большеберцовой 4,6 мм), чем их концы у колена.
  3. Мениски переносятся смесью преобразований костей и полем остаточных сдвигов у их поверхности
     (класс Warp из tools/bp3d30_align.py).
  4. Вершины, оказавшиеся внутри большеберцовой кости (кости BodyParts3D замкнуты), выносятся на её
     поверхность с зазором 0,3 мм: у BodyParts3D суставной щели почти нет — между мыщелками бедра и
     плато большеберцовой 0,6–1,2 мм.
Сетка менисков HRA — две связные части; медиальный мениск — та, что ближе к средней линии.

Выход: data/hra_knee_transform.json (преобразования, невязки, проверка). build_soft.py с третьим
аргументом (этот каталог) добавляет мениски в слой (функция menisci).
"""
import json
import os
import sys

import numpy
import trimesh
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..')
sys.path.insert(0, HERE)
import bp3d30_align  # noqa: E402

FILES = {'left': '3d-vh-m-knee-l.glb', 'right': '3d-vh-m-knee-r.glb'}
LETTER = {'left': 'L', 'right': 'R'}
BONES = ('femur', 'tibia', 'fibula', 'patella')
REGION = 0.08		# совмещение костей — в шаре 8 см вокруг центра сустава
CLEARANCE = 0.0003	# вершины мениска внутри кости выносятся на 0,3 мм над её поверхностью


def load_hra(path):
    """{имя узла: (вершины в осях BodyParts3D, м; грани)}."""
    scene = trimesh.load(path)
    result = {}
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        geometry = scene.geometry[name]
        points = trimesh.transform_points(geometry.vertices, transform)
        result[node] = (numpy.stack([points[:, 0], -points[:, 2], points[:, 1]], axis=1), numpy.array(geometry.faces))
    return result


def bone_mesh(root40, english):
    """Кость BodyParts3D 4.0 (по data/bones.json) как замкнутая сетка trimesh, м."""
    entries = {entry['english']: entry for entry in json.load(open(os.path.join(REPO, 'data', 'bones.json')))['bones']}
    vertices, faces, base = [], [], 0
    for element in entries[english]['meshes']:
        points, triangles = bp3d30_align.read_obj(os.path.join(root40, bp3d30_align.OBJ_DIR_40, element + '.obj'))
        vertices.append(points)
        faces.append(triangles + base)
        base += len(points)
    return trimesh.Trimesh(numpy.vstack(vertices), numpy.vstack(faces))


def joint_center(femur, tibia):
    """Середина между самыми нижними точками бедра и самыми верхними точками большеберцовой (5 мм)."""
    low = femur[femur[:, 2] < femur[:, 2].min() + 0.005]
    high = tibia[tibia[:, 2] > tibia[:, 2].max() - 0.005]
    return numpy.vstack([low, high]).mean(axis=0)


def fit_knee(root40, hra_dir, side):
    """Преобразования костей колена HRA -> BodyParts3D, отчёт и всё нужное для переноса."""
    hra = load_hra(os.path.join(hra_dir, FILES[side]))
    letter = LETTER[side]
    meshes = {bone: bone_mesh(root40, f'{side} {bone}') for bone in BONES}
    center = joint_center(meshes['femur'].vertices, meshes['tibia'].vertices)
    hra_center = joint_center(hra[f'VH_M_femur_{letter}'][0], hra[f'VH_M_tibia_{letter}'][0])
    transforms, pairs, report = {}, {}, {}
    for bone in BONES:
        source = hra[f'VH_M_{bone}_{letter}'][0]
        target = meshes[bone].vertices
        source = source[numpy.linalg.norm(source - hra_center, axis=1) < REGION]
        target = numpy.asarray(target[numpy.linalg.norm(target - center, axis=1) < REGION])
        tree = cKDTree(target)
        start = (1.0, numpy.eye(3), center - hra_center)
        transform = bp3d30_align.icp_two_way(source, tree, start, with_scale=True)
        transforms[bone], pairs[bone] = transform, (source, target)
        report[bone] = {'scale': round(float(transform[0]), 4), 'rotation': numpy.round(transform[1], 6).tolist(),
                        'shift': numpy.round(transform[2], 6).tolist(),
                        'errorBefore_mm': round(bp3d30_align.two_way_error(bp3d30_align.apply(start, source), tree) * 1000, 2),
                        'error_mm': round(bp3d30_align.two_way_error(bp3d30_align.apply(transform, source), tree) * 1000, 2),
                        'watertight': bool(meshes[bone].is_watertight)}
    return hra, meshes, bp3d30_align.Warp(transforms, pairs), report


def menisci(root40, hra_dir, report=None):
    """[{'english', 'source', 'vertices' (м, исходные координаты BodyParts3D 4.0), 'faces'}] для обеих сторон."""
    result = []
    for side in ('left', 'right'):
        hra, meshes, warp, bones = fit_knee(root40, hra_dir, side)
        name = f'VH_M_meniscus_{LETTER[side]}'
        mesh = trimesh.Trimesh(*hra[name])		# слить повторяющиеся вершины
        moved = warp(numpy.asarray(mesh.vertices))
        tibia = meshes['tibia']
        inside = tibia.contains(moved)
        depth = 0.0
        if inside.any():
            closest, distance, triangle = trimesh.proximity.closest_point(tibia, moved[inside])
            depth = float(distance.max())
            moved[inside] = closest + tibia.face_normals[triangle] * CLEARANCE
        check = {'insideTibiaBefore': round(float(inside.mean()), 3), 'deepestBefore_mm': round(depth * 1000, 2)}
        for bone in BONES:
            check[f'inside_{bone}_after'] = round(float(meshes[bone].contains(moved).mean()), 4)
        check['femurClearanceMin_mm'] = round(float(trimesh.proximity.closest_point(meshes['femur'], moved)[1].min()) * 1000, 2)
        tibia_center = numpy.asarray(tibia.vertices).mean(axis=0)
        parts = bp3d30_align.components(len(moved), numpy.asarray(mesh.faces))
        parts.sort(key=lambda part: abs(moved[part, 0].mean()))		# ближе к средней линии — медиальный
        for kind, part in zip(('medial', 'lateral'), parts):
            index = numpy.full(len(moved), -1)
            index[part] = numpy.arange(len(part))
            faces = index[mesh.faces[(index[mesh.faces] >= 0).all(axis=1)]]
            result.append({'english': f'{side} {kind} meniscus', 'source': f'HRA:{name}',
                           'vertices': moved[part], 'faces': faces})
            check[f'{kind}Vertices'] = len(part)
        check['medialIsMedial'] = bool(abs(moved[parts[0], 0].mean()) < abs(tibia_center[0]))
        if report is not None:
            report[side] = {'bones': bones, 'meniscus': check}
    return result


def main():
    report = {}
    menisci(sys.argv[1], sys.argv[2], report)
    out = {'about': 'Human Reference Atlas, колено Visible Human Male v1.2 (CC BY 4.0) -> кости BodyParts3D 4.0, '
                    'исходные координаты BodyParts3D в метрах: p = scale * v @ rotation + shift по костям в шаре 8 см '
                    'вокруг центра сустава, смесь и поле остаточных сдвигов (tools/hra_knee.py).',
           'region_m': REGION, 'clearance_m': CLEARANCE, 'sides': report}
    with open(os.path.join(REPO, 'data', 'hra_knee_transform.json'), 'w') as target:
        json.dump(out, target, ensure_ascii=False, indent=1)
    for side, item in report.items():
        print(side, {bone: value['error_mm'] for bone, value in item['bones'].items()}, item['meniscus'])


if __name__ == '__main__':
    main()
