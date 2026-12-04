"""Minimal .blend reader: lists objects with type, mesh data and vertex counts.

Reads the SDNA catalogue of the file itself, so it does not need Blender.
Usage: python3 -I blendinfo.py Startup.blend out.tsv
"""
import struct
import sys

OBJECT_TYPES = {0: 'EMPTY', 1: 'MESH', 2: 'CURVE', 3: 'SURF', 4: 'FONT', 5: 'MBALL',
                10: 'LAMP', 11: 'CAMERA', 25: 'ARMATURE', 26: 'LATTICE', 27: 'GPENCIL'}


class BlendFile:
    def __init__(self, path):
        self.data = open(path, 'rb').read()
        header = self.data[:12]
        if not header.startswith(b'BLENDER'):
            raise ValueError('not an uncompressed blend file')
        self.ptr_size = 8 if header[7:8] == b'-' else 4
        self.endian = '<' if header[8:9] == b'v' else '>'
        self.version = header[9:12].decode()
        self.blocks = []
        self.by_address = {}
        self.all_by_address = {}
        self.read_blocks()
        self.read_sdna()

    def read_blocks(self):
        pos = 12
        head_fmt = self.endian + '4si' + ('Q' if self.ptr_size == 8 else 'I') + 'ii'
        head_size = struct.calcsize(head_fmt)
        while pos < len(self.data):
            code, length, address, sdna_index, count = struct.unpack_from(head_fmt, self.data, pos)
            code = code.rstrip(b'\0').decode('latin1')
            block = {'code': code, 'length': length, 'address': address,
                     'sdna': sdna_index, 'count': count, 'offset': pos + head_size}
            block['index'] = len(self.blocks)
            self.blocks.append(block)
            self.by_address[address] = block
            self.all_by_address.setdefault(address, []).append(block)
            pos += head_size + length
            if code == 'ENDB':
                break

    def read_sdna(self):
        dna = next(block for block in self.blocks if block['code'] == 'DNA1')
        pos = dna['offset']
        data = self.data

        def align(value):
            return (value + 3) & ~3

        assert data[pos:pos + 4] == b'SDNA'
        pos += 4
        assert data[pos:pos + 4] == b'NAME'
        pos += 4
        (count,) = struct.unpack_from(self.endian + 'i', data, pos)
        pos += 4
        self.names = []
        for _ in range(count):
            end = data.index(b'\0', pos)
            self.names.append(data[pos:end].decode('latin1'))
            pos = end + 1
        pos = align(pos)
        pos = data.index(b'TYPE', pos)
        pos += 4
        (count,) = struct.unpack_from(self.endian + 'i', data, pos)
        pos += 4
        self.types = []
        for _ in range(count):
            end = data.index(b'\0', pos)
            self.types.append(data[pos:end].decode('latin1'))
            pos = end + 1
        pos = align(pos)
        pos = data.index(b'TLEN', pos)
        pos += 4
        self.type_lengths = list(struct.unpack_from(self.endian + '%dh' % len(self.types), data, pos))
        pos = align(pos + 2 * len(self.types))
        pos = data.index(b'STRC', pos)
        pos += 4
        (count,) = struct.unpack_from(self.endian + 'i', data, pos)
        pos += 4
        self.structs = []
        self.struct_by_type = {}
        for index in range(count):
            type_index, field_count = struct.unpack_from(self.endian + 'hh', data, pos)
            pos += 4
            fields = []
            offset = 0
            for _ in range(field_count):
                field_type, field_name = struct.unpack_from(self.endian + 'hh', data, pos)
                pos += 4
                name = self.names[field_name]
                size = self.field_size(field_type, name)
                fields.append((self.types[field_type], name, offset, size))
                offset += size
            self.structs.append((self.types[type_index], fields))
            self.struct_by_type[self.types[type_index]] = index

    def field_size(self, type_index, name):
        multiplier = 1
        bracket = name.find('[')
        while bracket >= 0:
            close = name.index(']', bracket)
            multiplier *= int(name[bracket + 1:close])
            bracket = name.find('[', close)
        if name.startswith('*') or name.startswith('(*'):
            return self.ptr_size * multiplier
        return self.type_lengths[type_index] * multiplier

    def field(self, struct_name, field_name):
        _, fields = self.structs[self.struct_by_type[struct_name]]
        for type_name, name, offset, size in fields:
            clean = name.lstrip('*').split('[')[0]
            if clean == field_name:
                return type_name, name, offset, size
        return None

    def block_after(self, address, owner):
        """Блок данных с адресом address, записанный после блока owner (адреса в файле повторяются)."""
        candidates = [block for block in self.all_by_address.get(address, []) if block['index'] > owner['index']]
        if not candidates:
            return self.by_address.get(address)
        return min(candidates, key=lambda block: block['index'])

    def read_pointer(self, pos):
        fmt = self.endian + ('Q' if self.ptr_size == 8 else 'I')
        return struct.unpack_from(fmt, self.data, pos)[0]

    def read_name(self, block):
        _, _, offset, size = self.field('ID', 'name')
        id_offset = self.field(self.structs[block['sdna']][0], 'id')[2]
        raw = self.data[block['offset'] + id_offset + offset: block['offset'] + id_offset + offset + size]
        return raw.split(b'\0')[0].decode('utf-8', 'replace')


def main():
    blend = BlendFile(sys.argv[1])
    print('version', blend.version, 'pointer', blend.ptr_size, 'blocks', len(blend.blocks))
    obj_type = blend.field('Object', 'type')
    obj_data = blend.field('Object', 'data')
    mesh_vert = blend.field('Mesh', 'totvert') or blend.field('Mesh', 'verts_num')
    mesh_poly = blend.field('Mesh', 'totpoly') or blend.field('Mesh', 'faces_num')
    rows = []
    for block in blend.blocks:
        if block['code'] != 'OB':
            continue
        name = blend.read_name(block)[2:]
        (type_code,) = struct.unpack_from(blend.endian + 'h', blend.data, block['offset'] + obj_type[2])
        data_ptr = blend.read_pointer(block['offset'] + obj_data[2])
        verts = polys = 0
        mesh_name = ''
        mesh_blocks = [item for item in blend.all_by_address.get(data_ptr, []) if item['code'] == 'ME']
        if type_code == 1 and mesh_blocks:
            mesh_block = mesh_blocks[0]
            mesh_name = blend.read_name(mesh_block)[2:]
            (verts,) = struct.unpack_from(blend.endian + 'i', blend.data, mesh_block['offset'] + mesh_vert[2])
            (polys,) = struct.unpack_from(blend.endian + 'i', blend.data, mesh_block['offset'] + mesh_poly[2])
        rows.append((name, OBJECT_TYPES.get(type_code, str(type_code)), mesh_name, verts, polys))
    with open(sys.argv[2], 'w') as out:
        out.write('object\ttype\tmesh\tverts\tpolys\n')
        for row in sorted(rows):
            out.write('\t'.join(str(value) for value in row) + '\n')
    counts = {}
    for row in rows:
        counts[row[1]] = counts.get(row[1], 0) + 1
    print(counts)


if __name__ == '__main__':
    main()
