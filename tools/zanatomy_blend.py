"""Чтение сеток Z-Anatomy из Startup.blend (Blender 3.5) без Blender.

Объект -> вершины в мировых координатах и треугольники, с применёнными модификаторами
Subdivision (Catmull-Clark) и Solidify — так, как сетка выглядит в Z-Anatomy.
Остальные модификаторы (Hook, Skin, Mirror, Array, Curve …) не поддерживаются: объекты с ними
пропускаются вызывающей программой.
"""
import struct

import numpy

from blendinfo import BlendFile

MOD_SUBSURF = 1
MOD_SOLIDIFY = 33
SUPPORTED = {MOD_SUBSURF, MOD_SOLIDIFY}
SOLIDIFY_RIM = 1 << 0
SOLIDIFY_FLIP = 1 << 3


class ZAnatomy:
    def __init__(self, path):
        self.blend = BlendFile(path)
        blend = self.blend
        self.end = blend.endian
        self.f_type = blend.field('Object', 'type')[2]
        self.f_data = blend.field('Object', 'data')[2]
        self.f_obmat = blend.field('Object', 'obmat')[2]
        self.f_mods = blend.field('Object', 'modifiers')[2]
        self.f_mod_type = blend.field('ModifierData', 'type')[2]
        self.f_mod_mode = blend.field('ModifierData', 'mode')[2]
        self.f_mod_name = blend.field('ModifierData', 'name')[2]
        self.objects = {}
        for block in blend.blocks:
            if block['code'] == 'OB':
                self.objects[blend.read_name(block)[2:]] = block

    def collections(self):
        """{имя коллекции: (объекты, дочерние коллекции)}"""
        blend = self.blend
        names_by_block = {}
        result = {}
        for block in blend.blocks:
            if block['code'] == 'GR':
                names_by_block[block['address']] = blend.read_name(block)[2:]
        for block in blend.blocks:
            if block['code'] != 'GR':
                continue
            name = blend.read_name(block)[2:]
            members, children = [], []
            for list_offset, target, sink in ((192, 'OB', members), (208, 'GR', children)):
                pointer = blend.read_pointer(block['offset'] + list_offset)
                guard = 0
                while pointer and guard < 100000:
                    guard += 1
                    item = blend.block_after(pointer, block)
                    if item is None:
                        break
                    linked = blend.read_pointer(item['offset'] + 16)
                    if target == 'OB':
                        found = [other for other in blend.all_by_address.get(linked, []) if other['code'] == 'OB']
                        if found:
                            sink.append(blend.read_name(found[0])[2:])
                    elif linked in names_by_block:
                        sink.append(names_by_block[linked])
                    pointer = blend.read_pointer(item['offset'])
            result[name] = (members, children)
        return result

    def members(self, top, collections=None):
        """Все объекты коллекции top и её потомков: {объект: путь коллекций}."""
        collections = collections or self.collections()
        result = {}
        stack = [(top, [top])]
        seen = set()
        while stack:
            name, path = stack.pop()
            if name in seen or name not in collections:
                continue
            seen.add(name)
            objects, children = collections[name]
            for obj in objects:
                result.setdefault(obj, path)
            for child in children:
                stack.append((child, path + [child]))
        return result

    def info(self, name):
        blend = self.blend
        block = self.objects[name]
        base = block['offset']
        (type_code,) = struct.unpack_from(self.end + 'h', blend.data, base + self.f_type)
        matrix = numpy.array(struct.unpack_from(self.end + '16f', blend.data, base + self.f_obmat)).reshape(4, 4)
        modifiers = []
        pointer = blend.read_pointer(base + self.f_mods)
        while pointer and pointer in blend.all_by_address:
            mod_block = blend.block_after(pointer, block)
            offset = mod_block['offset']
            (mod_type,) = struct.unpack_from(self.end + 'i', blend.data, offset + self.f_mod_type)
            (mode,) = struct.unpack_from(self.end + 'i', blend.data, offset + self.f_mod_mode)
            params = {}
            if mod_type == MOD_SUBSURF:
                levels, render_levels = struct.unpack_from(self.end + 'hh', blend.data, offset + 122)
                params = {'levels': levels, 'render': render_levels}
            elif mod_type == MOD_SOLIDIFY:
                thickness, offset_fac = struct.unpack_from(self.end + 'ff', blend.data, offset + 312)
                (flag,) = struct.unpack_from(self.end + 'i', blend.data, offset + 344)
                params = {'thickness': thickness, 'offset': offset_fac, 'flag': flag}
            # mode bit 0 — eModifierMode_Realtime (включён в окне)
            modifiers.append({'type': mod_type, 'enabled': bool(mode & 1), **params})
            pointer = blend.read_pointer(offset)
        return {'type': type_code, 'matrix': matrix, 'modifiers': modifiers,
                'data': blend.read_pointer(base + self.f_data)}

    def mesh_block(self, data_pointer):
        candidates = [block for block in self.blend.all_by_address.get(data_pointer, []) if block['code'] == 'ME']
        return candidates[0] if candidates else None

    def mesh(self, data_pointer):
        """Вершины (локальные) и многоугольники (списки индексов)."""
        blend = self.blend
        block = self.mesh_block(data_pointer)
        base = block['offset']
        totvert, _, totpoly, totloop = struct.unpack_from(self.end + '4i', blend.data, base + 224)
        if totvert == 0 or totpoly == 0:
            return numpy.zeros((0, 3)), []
        vert_block = blend.block_after(blend.read_pointer(base + 1376), block)
        poly_block = blend.block_after(blend.read_pointer(base + 1360), block)
        loop_block = blend.block_after(blend.read_pointer(base + 1368), block)
        names = [blend.structs[item['sdna']][0] for item in (vert_block, poly_block, loop_block)]
        if names != ['MVert', 'MPoly', 'MLoop']:
            raise ValueError('unexpected mesh layout: %s' % names)
        verts = numpy.frombuffer(blend.data, dtype=numpy.dtype([('co', '<f4', 3), ('rest', 'V4')]),
                                 count=totvert, offset=vert_block['offset'])['co'].astype(numpy.float64)
        polys = numpy.frombuffer(blend.data, dtype=numpy.dtype([('start', '<i4'), ('count', '<i4'), ('rest', 'V4')]),
                                 count=totpoly, offset=poly_block['offset'])
        loops = numpy.frombuffer(blend.data, dtype='<i4', count=totloop * 2, offset=loop_block['offset'])[0::2]
        faces = [loops[start:start + count].tolist() for start, count in zip(polys['start'], polys['count'])]
        return verts, faces

    def evaluated(self, name, max_levels=2):
        """(вершины в мировых координатах, треугольники) или None, если модификатор не поддержан."""
        info = self.info(name)
        if info['type'] != 1 or self.mesh_block(info['data']) is None:
            return None
        verts, faces = self.mesh(info['data'])
        if not faces:
            return None
        for modifier in info['modifiers']:
            if not modifier['enabled']:
                continue
            if modifier['type'] not in SUPPORTED:
                return None
            if modifier['type'] == MOD_SUBSURF:
                for _ in range(min(modifier['levels'], max_levels)):
                    verts, faces = catmull_clark(verts, faces)
            else:
                verts, faces = solidify(verts, faces, modifier['thickness'], modifier['offset'],
                                        bool(modifier['flag'] & SOLIDIFY_RIM), bool(modifier['flag'] & SOLIDIFY_FLIP))
        matrix = info['matrix']
        world = verts @ matrix[:3, :3] + matrix[3, :3]
        triangles = triangulate(faces)
        if numpy.linalg.det(matrix[:3, :3]) < 0:		# отражённый объект: развернуть грани
            triangles = triangles[:, ::-1]
        return world, triangles


def triangulate(faces):
    result = []
    for face in faces:
        for index in range(1, len(face) - 1):
            result.append((face[0], face[index], face[index + 1]))
    return numpy.array(result, dtype=numpy.int64).reshape(-1, 3)


def catmull_clark(verts, faces):
    count = len(verts)
    face_points = numpy.array([verts[face].mean(axis=0) for face in faces])
    edge_index = {}
    edge_faces = []
    edge_verts = []
    face_edges = []
    for face_number, face in enumerate(faces):
        ids = []
        for position in range(len(face)):
            first, second = face[position], face[(position + 1) % len(face)]
            key = (first, second) if first < second else (second, first)
            edge = edge_index.get(key)
            if edge is None:
                edge = len(edge_verts)
                edge_index[key] = edge
                edge_verts.append(key)
                edge_faces.append([])
            edge_faces[edge].append(face_number)
            ids.append(edge)
        face_edges.append(ids)
    edge_verts = numpy.array(edge_verts)
    midpoints = verts[edge_verts].mean(axis=1)
    edge_points = midpoints.copy()
    boundary = numpy.zeros(len(edge_verts), dtype=bool)
    for edge, adjacent in enumerate(edge_faces):
        if len(adjacent) == 2:
            edge_points[edge] = (verts[edge_verts[edge, 0]] + verts[edge_verts[edge, 1]]
                                 + face_points[adjacent[0]] + face_points[adjacent[1]]) / 4
        else:
            boundary[edge] = True
    # новые положения исходных вершин
    face_sum = numpy.zeros((count, 3))
    face_count = numpy.zeros(count)
    for face_number, face in enumerate(faces):
        face_sum[face] += face_points[face_number]
        face_count[face] += 1
    edge_sum = numpy.zeros((count, 3))
    edge_count = numpy.zeros(count)
    numpy.add.at(edge_sum, edge_verts[:, 0], midpoints)
    numpy.add.at(edge_sum, edge_verts[:, 1], midpoints)
    numpy.add.at(edge_count, edge_verts[:, 0], 1)
    numpy.add.at(edge_count, edge_verts[:, 1], 1)
    border_sum = numpy.zeros((count, 3))
    border_count = numpy.zeros(count)
    border = edge_verts[boundary]
    numpy.add.at(border_sum, border[:, 0], verts[border[:, 1]])
    numpy.add.at(border_sum, border[:, 1], verts[border[:, 0]])
    numpy.add.at(border_count, border[:, 0], 1)
    numpy.add.at(border_count, border[:, 1], 1)
    new_verts = verts.copy()
    # внутренняя вершина многообразия: рёбер столько же, сколько граней, и не меньше трёх;
    # прочие (неравномерные, с тремя гранями на ребре) остаются на месте
    interior = (border_count == 0) & (face_count >= 3) & (face_count == edge_count)
    valence = numpy.maximum(face_count, 1)
    q_avg = face_sum / valence[:, None]
    r_avg = edge_sum / numpy.maximum(edge_count, 1)[:, None]
    new_verts[interior] = ((q_avg + 2 * r_avg + (valence[:, None] - 3) * verts) / valence[:, None])[interior]
    on_border = border_count == 2
    new_verts[on_border] = ((6 * verts + border_sum) / 8)[on_border]
    # сборка
    all_verts = numpy.vstack([new_verts, edge_points, face_points])
    edge_base = count
    face_base = count + len(edge_points)
    new_faces = []
    for face_number, face in enumerate(faces):
        ids = face_edges[face_number]
        size = len(face)
        for position in range(size):
            new_faces.append([face[position], edge_base + ids[position], face_base + face_number,
                              edge_base + ids[(position - 1) % size]])
    return all_verts, new_faces


def vertex_normals(verts, faces):
    normals = numpy.zeros_like(verts)
    for face in faces:
        points = verts[face]
        normal = numpy.zeros(3)
        for index in range(len(face)):		# формула Ньюэлла
            current, following = points[index], points[(index + 1) % len(face)]
            normal += numpy.cross(current, following)
        normals[face] += normal
    length = numpy.linalg.norm(normals, axis=1)
    length[length == 0] = 1
    return normals / length[:, None]


def solidify(verts, faces, thickness, offset, rim, flip):
    normals = vertex_normals(verts, faces)
    if flip:
        normals = -normals
    outer = verts + normals * thickness * (offset + 1) / 2
    inner = verts + normals * thickness * (offset - 1) / 2
    count = len(verts)
    new_faces = [list(face) for face in faces] + [[index + count for index in reversed(face)] for face in faces]
    if rim:
        edge_use = {}
        for face in faces:
            for position in range(len(face)):
                first, second = face[position], face[(position + 1) % len(face)]
                key = (min(first, second), max(first, second))
                edge_use.setdefault(key, []).append((first, second))
        for uses in edge_use.values():
            if len(uses) == 1:
                first, second = uses[0]
                new_faces.append([second, first, first + count, second + count])
    return numpy.vstack([outer, inner]), new_faces
