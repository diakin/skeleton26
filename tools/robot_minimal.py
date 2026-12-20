"""Минимальная кинематическая схема человекообразного двуногого робота по данным skeleton26.

Из 250 степеней свободы скелета оставлено 18:
  ноги (по 6)  — тазобедренный: поворот, отведение, сгибание (оси пересекаются в центре головки
                 бедра); коленный: сгибание; голеностоп: сгибание и инверсия (оси пересекаются
                 в центре блоковидного сустава);
  руки (по 3)  — плечевой: сгибание и отведение (центр головки плечевой кости); локтевой: сгибание.
Корпус (таз + позвоночник + грудная клетка + плечевой пояс), голова, кисть и стопа — жёсткие звенья.

Размеры — по центрам суставов skeleton26 (data/skeleton.json): длины бедра, голени, плеча,
предплечья — расстояния между центрами суставов; ширина таза — между центрами головок бёдер;
плечи — центры головок плечевых костей; стопа — по костям стопы в её собственной оси.
Ноги и руки выпрямлены (суставы точно друг под другом), стопы — прямо вперёд; оси суставов
повёрнуты к главным осям тела. Отклонения осей и положений скелета от схемы — в отчёте.
Пределы — пределы skeleton26 (AAOS); знаки — как в skeleton26: положительный угол — сгибание,
отведение, поворот внутрь, тыльное сгибание, инверсия, одинаково слева и справа.

Динамические звенья — человеческие: доли массы, центры масс и радиусы инерции de Leva (1996) для
мужчин, привязанные к ориентирам скелета (см. DE_LEVA); масса тела — выборка de Leva (73,0 кг при
росте 1,741 м), пересчитанная на рост skeleton26 при том же индексе массы тела.

Использование: python3 tools/robot_minimal.py
Выход: data/robot_minimal.json, data/robot_minimal.urdf, docs/robot_minimal.svg
"""
import json
import math
import os

import numpy

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# суставы робота: (имя, кость skeleton26, степень свободы, главная ось робота, предел робота или None)
# главная ось задана в осях skeleton26 (X — влево, Y — вверх, Z — вперёд) для левой стороны
LEG = [
    ('hip_yaw', 'femur', 'rotatio', None),
    ('hip_roll', 'femur', 'abductio', None),
    ('hip_pitch', 'femur', 'flexio', None),
    ('knee_pitch', 'tibia', 'flexio', (0, None)),	# без переразгибания: прямое колено — упор
    ('ankle_pitch', 'talus', 'dorsiflexio', None),
    ('ankle_roll', None, 'pes.inversio', None),		# подтаранный + Шопара (орган управления pes.inversio)
]
ARM = [
    ('shoulder_pitch', 'humerus', 'flexio', None),
    ('shoulder_roll', 'humerus', 'abductio', None),
    ('elbow_pitch', 'ulna', 'flexio', (0, None)),
]
# de Leva P. Adjustments to Zatsiorsky-Seluyanov's segment inertia parameters. J Biomech 1996;29(9):1223-30,
# таблица для мужчин: доля массы тела, центр масс (доля длины от начала отрезка), радиусы инерции
# (доли длины) относительно поперечной (сагиттальной), передне-задней и продольной осей
DE_LEVA = {
    'head': {'segment': 'VERT → MIDG (макушка — середина углов нижней челюсти)', 'mass': 0.0694, 'com': 0.5976,
             'radii': (0.362, 0.376, 0.312)},
    'trunk': {'segment': 'SUPR → MIDH (яремная вырезка — середина центров тазобедренных)', 'mass': 0.4346,
              'com': 0.4486, 'radii': (0.372, 0.347, 0.191)},
    'upper_arm': {'segment': 'SJC → EJC (центры плечевого и локтевого)', 'mass': 0.0271, 'com': 0.5772,
                  'radii': (0.285, 0.269, 0.158)},
    'forearm': {'segment': 'EJC → WJC (центры локтевого и лучезапястного)', 'mass': 0.0162, 'com': 0.4574,
                'radii': (0.276, 0.265, 0.121)},
    'hand': {'segment': 'WJC → MET3 (центр лучезапястного — головка III пястной)', 'mass': 0.0061, 'com': 0.7900,
             'radii': (0.628, 0.513, 0.401)},
    'thigh': {'segment': 'HJC → KJC (центры тазобедренного и коленного)', 'mass': 0.1416, 'com': 0.4095,
              'radii': (0.329, 0.329, 0.149)},
    'shank': {'segment': 'KJC → LMAL (центр коленного — латеральная лодыжка)', 'mass': 0.0433, 'com': 0.4459,
              'radii': (0.255, 0.249, 0.103)},
    'foot': {'segment': 'HEEL → TTIP (пятка — кончик пальца)', 'mass': 0.0137, 'com': 0.4415,
             'radii': (0.257, 0.245, 0.124)},
}
DE_LEVA_SAMPLE = {'mass': 73.0, 'height': 1.741}

ARM_DRAWN = 20.0		# на виде спереди руки рисуются отведёнными, градусы
RUSSIAN = {
    'hip_yaw': 'тазобедренный: поворот внутрь / наружу',
    'hip_roll': 'тазобедренный: отведение / приведение',
    'hip_pitch': 'тазобедренный: сгибание / разгибание',
    'knee_pitch': 'коленный: сгибание',
    'ankle_pitch': 'голеностопный: тыльное / подошвенное сгибание',
    'ankle_roll': 'голеностопный: инверсия / эверсия',
    'shoulder_pitch': 'плечевой: сгибание / разгибание',
    'shoulder_roll': 'плечевой: отведение / приведение',
    'elbow_pitch': 'локтевой: сгибание',
}
HUMAN = {
    'hip_yaw': 'Articulatio coxae — rotatio',
    'hip_roll': 'Articulatio coxae — abductio',
    'hip_pitch': 'Articulatio coxae — flexio',
    'knee_pitch': 'Articulatio genus — flexio (ось надмыщелков бедра)',
    'ankle_pitch': 'Articulatio talocruralis — dorsiflexio (ось лодыжек)',
    'ankle_roll': 'Articulatio subtalaris + tarsi transversa — inversio (ось Inman)',
    'shoulder_pitch': 'Articulatio humeri — flexio (относительно грудины, с ритмом лопатки)',
    'shoulder_roll': 'Articulatio humeri — abductio (относительно грудины, с ритмом лопатки)',
    'elbow_pitch': 'Articulatio cubiti — flexio (ось надмыщелков плеча)',
}


def load():
    skeleton = json.load(open(os.path.join(REPO, 'data', 'skeleton.json')))
    binary = open(os.path.join(REPO, skeleton['meshFile']), 'rb').read()
    bones = {bone['id']: bone for bone in skeleton['bones']}

    def points(bone_id):
        bone = bones[bone_id]
        local = numpy.vstack([numpy.frombuffer(binary, '<i2', part['vertexCount'] * 3, part['vertexOffset']).reshape(-1, 3)
                              for part in bone['mesh']]) * skeleton['meshUnit']
        return local + numpy.array(bone['pivot'])
    return skeleton, bones, points


def snap(axis):
    """Главная ось тела, ближайшая к оси сустава (со знаком), и угол между ними, градусы."""
    axis = numpy.array(axis, dtype=float)
    index = int(numpy.argmax(numpy.abs(axis)))
    principal = numpy.zeros(3)
    principal[index] = math.copysign(1.0, axis[index])
    return principal, math.degrees(math.acos(min(1.0, abs(axis[index]) / numpy.linalg.norm(axis))))


def body_mass(height):
    """Масса тела: выборка de Leva, пересчитанная на рост при том же индексе массы тела."""
    return DE_LEVA_SAMPLE['mass'] * (height / DE_LEVA_SAMPLE['height']) ** 2


def principal_inertia(mass, length, radii):
    """Моменты инерции относительно центра масс: (поперечная ось, передне-задняя, продольная)."""
    return [mass * (radius * length) ** 2 for radius in radii]


def frame_inertia(moments, longitudinal, sagittal):
    """Тензор инерции в осях skeleton26 по главным моментам и направлениям продольной и поперечной осей."""
    longitudinal = numpy.array(longitudinal, dtype=float)
    longitudinal /= numpy.linalg.norm(longitudinal)
    sagittal = numpy.array(sagittal, dtype=float)
    sagittal -= longitudinal * (sagittal @ longitudinal)
    sagittal /= numpy.linalg.norm(sagittal)
    transverse = numpy.cross(longitudinal, sagittal)
    axes = numpy.column_stack([sagittal, transverse, longitudinal])
    return axes @ numpy.diag(moments) @ axes.T


def dynamics(geometry, points, pivot, bones, mass):
    """Массы, центры масс (оси skeleton26, нулевая поза робота, левая сторона) и тензоры инерции звеньев."""
    lift = geometry['hipHeight'] - pivot['left_femur'][1]	# скелет -> робот по высоте (доли миллиметра)
    to_robot = numpy.array([0.0, lift, 0.0])
    half = geometry['pelvisHalfWidth']
    hip_height = geometry['hipHeight']

    # ориентиры de Leva на скелете
    manubrium = points('manubrium')
    midline = manubrium[numpy.abs(manubrium[:, 0]) < 0.006]
    suprasternale = midline[numpy.argmax(midline[:, 1])] + to_robot
    suprasternale[0] = 0.0
    skull = numpy.vstack([points(key) for key, bone in bones.items() if bone['region'] == 'cranium'])
    vertex = skull[numpy.argmax(skull[:, 1])] + to_robot
    vertex[0] = 0.0
    mandible = points('mandible')
    gonia = []
    for sign in (1, -1):
        half_mandible = mandible[mandible[:, 0] * sign > 0.02]
        gonia.append(half_mandible[numpy.argmin(half_mandible[:, 1] + half_mandible[:, 2])])
    mid_gonion = (gonia[0] + gonia[1]) / 2 + to_robot
    mid_gonion[0] = 0.0
    metacarpal = points('left_third_metacarpal_bone')
    met3_length = float(numpy.linalg.norm(metacarpal[numpy.argmin(metacarpal[:, 1])] - pivot['left_lunate']))
    fibula = points('left_fibula')
    malleolus = fibula[fibula[:, 1] < pivot['left_talus'][1] + 0.04]
    lateral_malleolus = malleolus[numpy.argmax(malleolus[:, 0])]
    shank_length = float(numpy.linalg.norm(pivot['left_tibia'] - lateral_malleolus))

    bodies = {}

    def add(name, kind, com, inertia, length, landmarks):
        table = DE_LEVA[kind]
        bodies[name] = {'mass': table['mass'] * mass, 'com': [float(value) for value in com],
                        'inertia': inertia.tolist(), 'segment': table['segment'], 'length': length,
                        'deLeva': {'massShare': table['mass'], 'comShare': table['com'], 'radii': list(table['radii'])},
                        'landmarks': landmarks}

    # корпус: таз + позвоночник + грудная клетка (жёсткое звено робота).
    # У de Leva концы звена — проекции ориентиров на продольную ось, центр масс задан только вдоль оси.
    # Ось корпуса — вертикаль через MIDH; SUPR (яремная вырезка на передней поверхности грудины) проецируется
    # на неё (docs/TRUNK_COM.md)
    mid_hip = numpy.array([0.0, hip_height, 0.0])
    suprasternale_axis = numpy.array([0.0, suprasternale[1], 0.0])
    length = float(suprasternale_axis[1] - mid_hip[1])
    com = suprasternale_axis + DE_LEVA['trunk']['com'] * (mid_hip - suprasternale_axis)
    moments = principal_inertia(DE_LEVA['trunk']['mass'] * mass, length, DE_LEVA['trunk']['radii'])
    add('trunk', 'trunk', com, frame_inertia(moments, [0, 1, 0], [1, 0, 0]), length,
        {'SUPR': suprasternale.round(5).tolist(), 'SUPR на оси': suprasternale_axis.round(5).tolist(),
         'MIDH': mid_hip.round(5).tolist()})
    # голова
    length = float(numpy.linalg.norm(vertex - mid_gonion))
    com = vertex + DE_LEVA['head']['com'] * (mid_gonion - vertex)
    moments = principal_inertia(DE_LEVA['head']['mass'] * mass, length, DE_LEVA['head']['radii'])
    add('head', 'head', com, frame_inertia(moments, vertex - mid_gonion, [1, 0, 0]), length,
        {'VERT': vertex.round(5).tolist(), 'MIDG': mid_gonion.round(5).tolist()})
    # нога: бедро, голень, стопа (ноги прямые, как в схеме)
    hip = numpy.array([half, hip_height, 0.0])
    knee = numpy.array([half, geometry['ankleHeight'] + geometry['shank'], 0.0])
    down = numpy.array([0.0, -1.0, 0.0])
    for name, start, length in (('thigh', hip, geometry['thigh']), ('shank', knee, shank_length)):
        table = DE_LEVA[name]
        com = start + down * table['com'] * length
        moments = principal_inertia(table['mass'] * mass, length, table['radii'])
        add(name, name, com, frame_inertia(moments, [0, 1, 0], [1, 0, 0]), length, {})
    bodies['shank']['landmarks'] = {'LMAL (скелет)': lateral_malleolus.round(5).tolist()}
    sole = geometry['sole']
    heel = numpy.array(geometry['footHeel'])
    toe = numpy.array(geometry['footToe'])
    length = float(numpy.linalg.norm(toe - heel))
    com = heel + DE_LEVA['foot']['com'] * (toe - heel)
    moments = principal_inertia(DE_LEVA['foot']['mass'] * mass, length, DE_LEVA['foot']['radii'])
    # у стопы продольная ось — вперёд, поперечная (ось сгибания) — X, передне-задняя у de Leva — вертикаль
    add('foot', 'foot', com, frame_inertia(moments, toe - heel, [1, 0, 0]), length,
        {'HEEL': heel.round(5).tolist(), 'TTIP': toe.round(5).tolist(), 'sole': sole})
    # рука: плечо; предплечье вместе с кистью (одно звено робота)
    shoulder = numpy.array(geometry['shoulder'])
    elbow = shoulder + down * geometry['upperArm']
    wrist = elbow + down * geometry['forearm']
    table = DE_LEVA['upper_arm']
    com = shoulder + down * table['com'] * geometry['upperArm']
    moments = principal_inertia(table['mass'] * mass, geometry['upperArm'], table['radii'])
    add('upper_arm', 'upper_arm', com, frame_inertia(moments, [0, 1, 0], [1, 0, 0]), geometry['upperArm'], {})
    parts = []
    for kind, start, length in (('forearm', elbow, geometry['forearm']), ('hand', wrist, met3_length)):
        table = DE_LEVA[kind]
        part_mass = table['mass'] * mass
        part_com = start + down * table['com'] * length
        moments = principal_inertia(part_mass, length, table['radii'])
        parts.append((part_mass, part_com, frame_inertia(moments, [0, 1, 0], [1, 0, 0])))
    total = sum(part[0] for part in parts)
    com = sum(part[0] * part[1] for part in parts) / total
    inertia = numpy.zeros((3, 3))
    for part_mass, part_com, part_inertia in parts:
        offset = part_com - com
        inertia += part_inertia + part_mass * (offset @ offset * numpy.eye(3) - numpy.outer(offset, offset))
    bodies['forearm_hand'] = {
        'mass': total, 'com': com.tolist(), 'inertia': inertia.tolist(),
        'segment': DE_LEVA['forearm']['segment'] + ' + ' + DE_LEVA['hand']['segment'],
        'length': geometry['forearm'] + met3_length,
        'deLeva': {'forearm': DE_LEVA['forearm'], 'hand': DE_LEVA['hand']},
        'landmarks': {'MET3 от центра лучезапястного, м': round(met3_length, 5)}}
    for body in bodies.values():
        body['mass'] = round(body['mass'], 4)
        body['com'] = [round(value, 5) for value in body['com']]
        body['inertia'] = [[round(value, 6) for value in row] for row in body['inertia']]
    # центр масс всего тела в нулевой позе (две ноги, две руки)
    total_mass = 0.0
    moment = numpy.zeros(3)
    for name, body in bodies.items():
        count = 1 if name in ('trunk', 'head') else 2
        com = numpy.array(body['com'])
        total_mass += count * body['mass']
        moment += body['mass'] * (com if count == 1 else com * [0, 1, 1]) * count
    return bodies, {'mass': round(total_mass, 3), 'com': (moment / total_mass).round(5).tolist()}


def bone_id(side, name):
    return f'{side}_{name}'


def joint_dof(bones, side, bone, dof):
    for item in bones[bone_id(side, bone)]['joint']['dofs']:
        if item['id'] == dof:
            return item
    raise KeyError((side, bone, dof))


def build():
    skeleton, bones, points = load()
    controls = {control['id']: control for control in skeleton['controls']}
    pivot = {key: numpy.array(bone['pivot']) for key, bone in bones.items()}

    # --- размеры по левой стороне (правая — отражение) ---
    hip = pivot['left_femur']
    knee = pivot['left_tibia']
    ankle = pivot['left_talus']
    shoulder = pivot['left_humerus']
    elbow = pivot['left_ulna']
    wrist = pivot['left_lunate']		# центр лучезапястного сустава
    thigh = float(numpy.linalg.norm(hip - knee))
    shank = float(numpy.linalg.norm(knee - ankle))
    upper_arm = float(numpy.linalg.norm(shoulder - elbow))
    forearm = float(numpy.linalg.norm(elbow - wrist))
    finger = points('distal_phalanx_of_left_middle_finger')
    fingertip = finger[numpy.argmin(finger[:, 1])]
    hand = float(numpy.linalg.norm(fingertip - wrist))

    # стопа в своей оси: от заднего края пяточной кости к кончику II пальца
    heel_points = points('left_calcaneus')
    heel = heel_points[numpy.argmin(heel_points[:, 2])]
    toe_points = points('distal_phalanx_of_left_second_toe')
    toe = toe_points[numpy.argmax(toe_points[:, 2])]
    toe_out = math.degrees(math.atan2(toe[0] - heel[0], toe[2] - heel[2]))
    foot_ids = [key for key, bone in bones.items() if bone['side'] == 'left'
                and bone['group'] in ('ossa tarsi', 'ossa metatarsi', 'ossa digitorum pedis', 'ossa sesamoidea pedis')]
    foot = numpy.vstack([points(key) for key in foot_ids])
    angle = math.radians(toe_out)
    forward = numpy.array([math.sin(angle), 0.0, math.cos(angle)])
    lateral = numpy.array([math.cos(angle), 0.0, -math.sin(angle)])
    along = (foot - ankle) @ forward
    across = (foot - ankle) @ lateral
    sole = {'heel': float(along.min()), 'toe': float(along.max()),
            'medial': float(across.min()), 'lateral': float(across.max())}
    # точка переката: середина головок I и V плюсневых костей, вдоль оси стопы от голеностопа
    heads = []
    for key in ('left_first_metatarsal_bone', 'left_fifth_metatarsal_bone'):
        metatarsal = points(key)
        heads.append(metatarsal[numpy.argmax((metatarsal - ankle) @ forward)])
    ball_offset = float(((heads[0] + heads[1]) / 2 - ankle) @ forward)
    # пятка и кончик II пальца в системе стопы робота (стопа прямо вперёд, голеностоп над осью)
    heel_robot = [float(ankle[0] + (heel - ankle) @ lateral), float(heel[1]), float((heel - ankle) @ forward)]
    toe_robot = [float(ankle[0] + (toe - ankle) @ lateral), float(toe[1]), float((toe - ankle) @ forward)]

    skull = numpy.vstack([points(key) for key, bone in bones.items() if bone['region'] == 'cranium'])
    head_top = float(skull[:, 1].max())
    neck = pivot['occipital_bone']

    mass = body_mass(skeleton['height'])

    # --- схема робота (оси skeleton26: X влево, Y вверх, Z вперёд; пол Y = 0) ---
    ankle_height = float(ankle[1])
    hip_height = ankle_height + shank + thigh
    geometry = {
        'pelvisHalfWidth': float(hip[0]), 'thigh': thigh, 'shank': shank, 'ankleHeight': ankle_height,
        'hipHeight': hip_height,
        'sole': {'heel': sole['heel'], 'toe': sole['toe'], 'medial': sole['medial'], 'lateral': sole['lateral'],
                 'length': sole['toe'] - sole['heel'], 'width': sole['lateral'] - sole['medial']},
        'shoulder': [float(shoulder[0]), float(shoulder[1] - hip[1] + hip_height), 0.0],	# во фронтальной плоскости таза
        'upperArm': upper_arm, 'forearm': forearm, 'hand': hand,
        'neck': [0.0, float(neck[1] - hip[1] + hip_height), float(neck[2])],
        'headTop': head_top - hip[1] + hip_height,
        'footHeel': heel_robot, 'footToe': toe_robot, 'ballOffset': ball_offset,
    }
    human = {
        'hip': hip.tolist(), 'knee': knee.tolist(), 'ankle': ankle.tolist(),
        'subtalar': pivot['left_calcaneus'].tolist(), 'shoulder': shoulder.tolist(), 'elbow': elbow.tolist(),
        'wrist': wrist.tolist(), 'fingertip': fingertip.tolist(), 'heel': heel.tolist(), 'toe': toe.tolist(),
        'toeOutDeg': toe_out, 'height': skeleton['height'],
    }

    joints = []
    for limb, chain in (('leg', LEG), ('arm', ARM)):
        for side in ('left', 'right'):
            for index, (name, bone, dof, override) in enumerate(chain):
                if bone is None:
                    control = controls[f'{side}.{dof}']
                    member = next(item for item in bones[f'{side}_calcaneus']['joint']['dofs'] if item['id'] == 'inversio')
                    human_axis = member['axis']
                    low, high = control['min'], control['max']
                else:
                    item = joint_dof(bones, side, bone, dof)
                    human_axis = item['axis']
                    low, high = item['min'], item['max']
                principal, deviation = snap(human_axis)
                if name == 'ankle_roll':
                    # ось инверсии (Inman) ближе к вертикали, чем к продольной оси стопы; у робота
                    # инверсия — поворот вокруг продольной оси стопы, знак берётся по проекции на Z
                    principal = numpy.array([0.0, 0.0, math.copysign(1.0, human_axis[2])])
                    deviation = math.degrees(math.acos(abs(human_axis[2]) / numpy.linalg.norm(human_axis)))
                if limb == 'leg' and name.startswith('ankle'):
                    # стопа скелета развёрнута наружу на toe_out; у робота стопа прямо вперёд, поэтому
                    # отклонение оси считается в системе стопы (поворот на toe_out вокруг вертикали)
                    turn = math.radians(toe_out if side == 'left' else -toe_out)
                    cosine, sine = math.cos(turn), math.sin(turn)
                    rotated = numpy.array([cosine * human_axis[0] - sine * human_axis[2], human_axis[1],
                                           sine * human_axis[0] + cosine * human_axis[2]])
                    deviation_foot = math.degrees(math.acos(abs(rotated @ principal) / numpy.linalg.norm(rotated)))
                else:
                    deviation_foot = None
                robot_low, robot_high = low, high
                if override:
                    robot_low = override[0] if override[0] is not None else low
                    robot_high = override[1] if override[1] is not None else high
                joints.append({
                    'number': index + 1 + (0 if limb == 'leg' else len(LEG)), 'name': f'{side}_{name}', 'side': side,
                    'limb': limb, 'motion': RUSSIAN[name], 'human': HUMAN[name],
                    'axis': principal.tolist(), 'humanAxis': [round(value, 5) for value in human_axis],
                    'axisDeviationDeg': round(deviation, 1),
                    'axisDeviationFootDeg': round(deviation_foot, 1) if deviation_foot is not None else None,
                    'humanLimitsDeg': [low, high], 'limitsDeg': [robot_low, robot_high],
                })

    bodies, whole = dynamics(geometry, points, pivot, bones, mass)

    # точки суставов робота в нулевой позе (оси skeleton26)
    def mirror(point, side):
        return [point[0] if side == 'left' else -point[0], point[1], point[2]]
    positions = {}
    for side in ('left', 'right'):
        hip_point = [geometry['pelvisHalfWidth'], hip_height, 0.0]
        for name in ('hip_yaw', 'hip_roll', 'hip_pitch'):
            positions[f'{side}_{name}'] = mirror(hip_point, side)
        positions[f'{side}_knee_pitch'] = mirror([hip_point[0], ankle_height + shank, 0.0], side)
        for name in ('ankle_pitch', 'ankle_roll'):
            positions[f'{side}_{name}'] = mirror([hip_point[0], ankle_height, 0.0], side)
        shoulder_point = [geometry['shoulder'][0], geometry['shoulder'][1], 0.0]
        for name in ('shoulder_pitch', 'shoulder_roll'):
            positions[f'{side}_{name}'] = mirror(shoulder_point, side)
        positions[f'{side}_elbow_pitch'] = mirror([shoulder_point[0], shoulder_point[1] - upper_arm, 0.0], side)
        positions[f'{side}_wrist'] = mirror([shoulder_point[0], shoulder_point[1] - upper_arm - forearm, 0.0], side)
        positions[f'{side}_fingertip'] = mirror([shoulder_point[0], shoulder_point[1] - upper_arm - forearm - hand, 0.0], side)
    for joint in joints:
        joint['position'] = [round(value, 5) for value in positions[joint['name']]]

    # возможные расширения: суммы пределов skeleton26 по уровням
    def total(bone_ids, dof):
        low = high = 0.0
        for key in bone_ids:
            for item in bones[key]['joint']['dofs']:
                if item['id'] == dof:
                    low += item['min']
                    high += item['max']
        return [round(low, 1), round(high, 1)]
    ordinal = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth',
               'eleventh', 'twelfth']
    thoracic = [f'{word}_thoracic_vertebra' for word in ordinal]
    lumbar = [f'{word}_lumbar_vertebra' for word in ordinal[:5]]
    # уровни C2–C3 … C7–T1 — суставы костей axis, C3 … C7; голова — атлант и затылочная кость
    neck_bones = ['occipital_bone', 'atlas', 'axis'] + [f'{word}_cervical_vertebra' for word in ordinal[2:7]]

    def dof_range(key, dof):
        item = next(item for item in bones[key]['joint']['dofs'] if item['id'] == dof)
        return [item['min'], item['max']]
    extensions = [
        {'name': 'waist_yaw', 'motion': 'поворот туловища (грудной и поясничный отделы, 17 уровней)',
         'humanLimitsDeg': total(thoracic + lumbar, 'rotatio'),
         'why': 'встречный поворот плеч и таза при ходьбе; поворот корпуса без переступания'},
        {'name': 'neck_yaw', 'motion': 'поворот головы (атлантозатылочный, атлантоосевой, C2–C3 … C7–T1)',
         'humanLimitsDeg': total(neck_bones, 'rotatio'), 'why': 'обзор камер без поворота корпуса'},
        {'name': 'neck_pitch', 'motion': 'наклон головы вперёд / назад (те же уровни)',
         'humanLimitsDeg': total(neck_bones, 'flexio'), 'why': 'смотреть под ноги'},
        {'name': 'shoulder_yaw', 'motion': 'плечевой: поворот внутрь / наружу',
         'humanLimitsDeg': dof_range('left_humerus', 'rotatio'), 'why': 'руки перед собой: брать предметы, опираться'},
        {'name': 'toe_pitch', 'motion': 'плюснефаланговый I: сгибание / разгибание пальцев',
         'humanLimitsDeg': dof_range('proximal_phalanx_of_left_big_toe', 'flexio'),
         'why': 'перекат через носок: длиннее шаг, быстрее ходьба'},
        {'name': 'forearm_roll', 'motion': 'лучелоктевые: пронация (0 — супинация)',
         'humanLimitsDeg': dof_range('left_radius', 'pronatio'), 'why': 'захват: поворот кисти'},
        {'name': 'wrist_pitch', 'motion': 'лучезапястный + среднезапястный: сгибание / разгибание',
         'humanLimitsDeg': [controls['left.carpus.flexio']['min'], controls['left.carpus.flexio']['max']],
         'why': 'захват'},
    ]
    return {'about': 'Минимальная кинематическая схема человекообразного двуногого робота по skeleton26 '
                     '(tools/robot_minimal.py). Оси: X — влево, Y — вверх, Z — вперёд, метры, пол Y = 0. '
                     'Положительный угол — сгибание, отведение, поворот внутрь, тыльное сгибание, инверсия '
                     '(одинаково слева и справа). Цепи: таз → бедро → голень → стопа; корпус → плечо → '
                     'предплечье с кистью; таз и корпус — одно жёсткое звено.',
            'geometry': {key: (round(value, 5) if isinstance(value, float) else
                               ([round(item, 5) for item in value] if isinstance(value, list) else
                                {k: round(v, 5) for k, v in value.items()})) for key, value in geometry.items()},
            'human': {key: (round(value, 5) if isinstance(value, float) else [round(item, 5) for item in value])
                      for key, value in human.items()},
            'joints': joints, 'extensions': extensions,
            'dynamics': {'about': 'Человеческие звенья: de Leva (1996), мужчины. Центры масс — в осях skeleton26 '
                                  '(X влево, Y вверх, Z вперёд) для нулевой позы робота, левая сторона '
                                  '(правая — отражение X); тензоры инерции — относительно центра масс, в тех же осях.',
                         'bodyMass': round(mass, 2), 'bodies': bodies, 'whole': whole}}


# ---------------------------------------------------------------- URDF

def ros(vector):
    """Оси skeleton26 (X влево, Y вверх, Z вперёд) -> ROS (x вперёд, y влево, z вверх)."""
    return [vector[2], vector[0], vector[1]]


def fmt(values):
    return ' '.join(f'{value:.5f}'.rstrip('0').rstrip('.') if abs(value) > 1e-9 else '0' for value in values)


def urdf(scheme):
    geometry = scheme['geometry']
    joints = {joint['name']: joint for joint in scheme['joints']}
    lines = ['<?xml version="1.0"?>',
             '<!-- skeleton26: минимальная кинематическая схема человекообразного двуногого робота.',
             '     Создано tools/robot_minimal.py по data/skeleton.json, CC0 1.0.',
             '     Оси ROS: x вперёд, y влево, z вверх; начало — середина между центрами тазобедренных суставов',
             '     (высота над полом — в комментарии base_link). Массы и моменты инерции — человеческие, de Leva (1996),',
             f'     масса тела {scheme["dynamics"]["bodyMass"]} кг. Моменты силы и скорости приводов в URDF не заданы',
             '     (effort и velocity = 0 — заглушки); требования к ним — docs/ROBOT_DYNAMICS.md. -->',
             '<robot name="skeleton26_minimal">']
    hip_height = geometry['hipHeight']

    bodies = scheme['dynamics']['bodies']
    permutation = numpy.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)	# оси skeleton26 -> ROS
    mirror = numpy.diag([-1.0, 1.0, 1.0])

    def inertial(body_name, frame_origin, side='left'):
        """Инерция звена в системе звена (ROS); frame_origin — начало системы звена, оси skeleton26."""
        body = bodies[body_name]
        com = numpy.array(body['com'])
        tensor = numpy.array(body['inertia'])
        origin = numpy.array(frame_origin, dtype=float)
        if side == 'right':
            com = mirror @ com
            origin = mirror @ origin
            tensor = mirror @ tensor @ mirror
        local = permutation @ (com - origin)
        tensor = permutation @ tensor @ permutation.T
        return (f'    <inertial><origin xyz="{fmt(local)}" rpy="0 0 0"/><mass value="{body["mass"]:.4f}"/>'
                f'<inertia ixx="{tensor[0, 0]:.6f}" ixy="{tensor[0, 1]:.6f}" ixz="{tensor[0, 2]:.6f}" '
                f'iyy="{tensor[1, 1]:.6f}" iyz="{tensor[1, 2]:.6f}" izz="{tensor[2, 2]:.6f}"/></inertial>')

    def link(name, visual=None, comment=None, mass=None):
        if comment:
            lines.append(f'  <!-- {comment} -->')
        if visual is None and mass is None:
            lines.append(f'  <link name="{name}"/>')
            return
        lines.append(f'  <link name="{name}">')
        if mass is not None:
            lines.append(inertial(*mass))
        if visual is not None:
            origin, shape = visual
            lines.append(f'    <visual><origin xyz="{fmt(origin)}" rpy="0 0 0"/><geometry>{shape}</geometry></visual>')
        lines.append('  </link>')

    def joint(name, parent, child, origin, axis=None, limits=None):
        kind = 'revolute' if axis else 'fixed'
        lines.append(f'  <joint name="{name}" type="{kind}">')
        lines.append(f'    <parent link="{parent}"/><child link="{child}"/>')
        lines.append(f'    <origin xyz="{fmt(origin)}" rpy="0 0 0"/>')
        if axis:
            lines.append(f'    <axis xyz="{fmt(axis)}"/>')
            low, high = (math.radians(value) for value in limits)
            lines.append(f'    <limit lower="{low:.5f}" upper="{high:.5f}" effort="0" velocity="0"/>')
        lines.append('  </joint>')

    half = geometry['pelvisHalfWidth']
    shoulder = geometry['shoulder']
    torso_top = shoulder[1] - hip_height
    link('base_link', ([0, 0, 0.06], f'<box size="0.12 {2 * half + 0.06:.3f} 0.14"/>'),
         f'таз + корпус: одно жёсткое звено; base_link на высоте {hip_height:.4f} м над полом')
    link('torso', ([0, 0, torso_top / 2], f'<box size="0.16 {2 * shoulder[0] - 0.06:.3f} {torso_top - 0.1:.3f}"/>'),
         'корпус: масса и инерция туловища de Leva (таз + позвоночник + грудная клетка)',
         ('trunk', [0, hip_height, 0]))
    joint('torso_fixed', 'base_link', 'torso', [0, 0, 0])
    neck = geometry['neck']
    head = geometry['headTop'] - neck[1]
    link('head', ([0, 0, head / 2], f'<sphere radius="{head / 2:.3f}"/>'), 'голова — жёсткая',
         ('head', [0, neck[1], neck[2]]))
    joint('neck_fixed', 'torso', 'head', ros([0, neck[1] - hip_height, neck[2]]))

    for side, sign in (('left', 1), ('right', -1)):
        def J(name):
            return joints[f'{side}_{name}']
        prefix = side
        link(f'{prefix}_hip_yaw_link', comment=f'{side} leg')
        joint(f'{prefix}_hip_yaw', 'base_link', f'{prefix}_hip_yaw_link', [0, sign * half, 0],
              ros(J('hip_yaw')['axis']), J('hip_yaw')['limitsDeg'])
        link(f'{prefix}_hip_roll_link')
        joint(f'{prefix}_hip_roll', f'{prefix}_hip_yaw_link', f'{prefix}_hip_roll_link', [0, 0, 0],
              ros(J('hip_roll')['axis']), J('hip_roll')['limitsDeg'])
        hip_point = [half, hip_height, 0]
        knee_point = [half, geometry['ankleHeight'] + geometry['shank'], 0]
        ankle_point = [half, geometry['ankleHeight'], 0]
        link(f'{prefix}_thigh', ([0, 0, -geometry['thigh'] / 2], f'<cylinder radius="0.035" length="{geometry["thigh"]:.4f}"/>'),
             mass=('thigh', hip_point, side))
        joint(f'{prefix}_hip_pitch', f'{prefix}_hip_roll_link', f'{prefix}_thigh', [0, 0, 0],
              ros(J('hip_pitch')['axis']), J('hip_pitch')['limitsDeg'])
        link(f'{prefix}_shank', ([0, 0, -geometry['shank'] / 2], f'<cylinder radius="0.03" length="{geometry["shank"]:.4f}"/>'),
             mass=('shank', knee_point, side))
        joint(f'{prefix}_knee_pitch', f'{prefix}_thigh', f'{prefix}_shank', [0, 0, -geometry['thigh']],
              ros(J('knee_pitch')['axis']), J('knee_pitch')['limitsDeg'])
        link(f'{prefix}_ankle_pitch_link')
        joint(f'{prefix}_ankle_pitch', f'{prefix}_shank', f'{prefix}_ankle_pitch_link', [0, 0, -geometry['shank']],
              ros(J('ankle_pitch')['axis']), J('ankle_pitch')['limitsDeg'])
        sole = geometry['sole']
        # подошва: вдоль x от пятки до носка, поперёк y — от медиального к латеральному краю (латеральный — наружу)
        center_x = (sole['heel'] + sole['toe']) / 2
        center_y = sign * (sole['medial'] + sole['lateral']) / 2
        link(f'{prefix}_foot', ([center_x, center_y, -geometry['ankleHeight'] + 0.01],
                                f'<box size="{sole["length"]:.4f} {sole["width"]:.4f} 0.02"/>'),
             mass=('foot', ankle_point, side))
        joint(f'{prefix}_ankle_roll', f'{prefix}_ankle_pitch_link', f'{prefix}_foot', [0, 0, 0],
              ros(J('ankle_roll')['axis']), J('ankle_roll')['limitsDeg'])
        link(f'{prefix}_sole')
        joint(f'{prefix}_sole_fixed', f'{prefix}_foot', f'{prefix}_sole', [0, 0, -geometry['ankleHeight']])

        link(f'{prefix}_shoulder_pitch_link', comment=f'{side} arm')
        joint(f'{prefix}_shoulder_pitch', 'torso', f'{prefix}_shoulder_pitch_link',
              ros([sign * shoulder[0], torso_top, shoulder[2]]), ros(J('shoulder_pitch')['axis']), J('shoulder_pitch')['limitsDeg'])
        shoulder_point = [shoulder[0], shoulder[1], 0]
        elbow_point = [shoulder[0], shoulder[1] - geometry['upperArm'], 0]
        link(f'{prefix}_upper_arm', ([0, 0, -geometry['upperArm'] / 2], f'<cylinder radius="0.025" length="{geometry["upperArm"]:.4f}"/>'),
             mass=('upper_arm', shoulder_point, side))
        joint(f'{prefix}_shoulder_roll', f'{prefix}_shoulder_pitch_link', f'{prefix}_upper_arm', [0, 0, 0],
              ros(J('shoulder_roll')['axis']), J('shoulder_roll')['limitsDeg'])
        lower = geometry['forearm'] + geometry['hand']
        link(f'{prefix}_forearm', ([0, 0, -lower / 2], f'<cylinder radius="0.02" length="{lower:.4f}"/>'),
             mass=('forearm_hand', elbow_point, side))
        joint(f'{prefix}_elbow_pitch', f'{prefix}_upper_arm', f'{prefix}_forearm', [0, 0, -geometry['upperArm']],
              ros(J('elbow_pitch')['axis']), J('elbow_pitch')['limitsDeg'])
        link(f'{prefix}_hand_tip')
        joint(f'{prefix}_hand_tip_fixed', f'{prefix}_forearm', f'{prefix}_hand_tip', [0, 0, -lower])
    lines.append('</robot>')
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------- SVG

def svg(scheme):
    """Два вида: спереди (X–Y) и справа (Z–Y), масштаб 1 : 5 (1 мм рисунка = 5 мм)."""
    geometry = scheme['geometry']
    scale = 400.0		# пикселей на метр
    height_px = (geometry['headTop'] + 0.06) * scale
    ground = height_px + 10
    front_center = 270
    side_center = 700
    out = []
    width = 1080
    total_height = ground + 120
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{total_height:.0f}" '
               f'viewBox="0 0 {width} {total_height:.0f}" font-family="DejaVu Sans, Arial, sans-serif" font-size="12">')
    out.append('<rect width="100%" height="100%" fill="white"/>')
    out.append('<style>.link{stroke:#222;stroke-width:3;fill:none;stroke-linecap:round}'
               '.body{fill:#f2efe6;stroke:#999;stroke-width:1}'
               '.joint{fill:white;stroke:#c0392b;stroke-width:2}'
               '.label{fill:#c0392b;font-weight:bold}'
               '.note{fill:#555;font-size:11px}.dim{stroke:#777;stroke-width:1}</style>')

    def front(point):
        # вид спереди: левая сторона человека — справа на рисунке
        return front_center + point[0] * scale, ground - point[1] * scale

    def side(point):
        # вид справа: вперёд — вправо
        return side_center + point[2] * scale, ground - point[1] * scale

    def line(a, b, cls='link'):
        out.append(f'<line class="{cls}" x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}"/>')

    def text(point, value, cls='label', anchor='start'):
        out.append(f'<text class="{cls}" x="{point[0]:.1f}" y="{point[1]:.1f}" text-anchor="{anchor}">{value}</text>')

    def symbol(center, axis_on_paper, label=None, label_side=1, tilt=0.0):
        """Шарнир: ось перпендикулярна листу — кружок; ось в плоскости листа — цилиндр вдоль оси
        (tilt — наклон оси на листе, градусы)."""
        x, y = center
        if axis_on_paper is None:
            out.append(f'<circle class="joint" cx="{x:.1f}" cy="{y:.1f}" r="7"/>')
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="1.8" fill="#c0392b"/>')
        elif axis_on_paper == 'h':
            out.append(f'<rect class="joint" x="{x - 12:.1f}" y="{y - 5:.1f}" width="24" height="10" rx="2" '
                       f'transform="rotate({tilt:.1f} {x:.1f} {y:.1f})"/>')
        else:
            out.append(f'<rect class="joint" x="{x - 5:.1f}" y="{y - 12:.1f}" width="10" height="24" rx="2"/>')
        if label is not None:
            text((x + label_side * 16, y + 4), label, anchor='start' if label_side > 0 else 'end')

    half = geometry['pelvisHalfWidth']
    hip_y = geometry['hipHeight']
    knee_y = geometry['ankleHeight'] + geometry['shank']
    ankle_y = geometry['ankleHeight']
    shoulder = geometry['shoulder']
    elbow_y = shoulder[1] - geometry['upperArm']
    wrist_y = elbow_y - geometry['forearm']
    tip_y = wrist_y - geometry['hand']
    sole = geometry['sole']
    neck = geometry['neck']
    head_top = geometry['headTop']
    gap = 0.045		# разнос условных знаков совпадающих осей на рисунке, м
    y_dim = ground + 30

    # ---- вид спереди
    out.append(f'<text x="{front_center}" y="22" text-anchor="middle" font-size="14" font-weight="bold">Вид спереди</text>')
    head_r = (head_top - neck[1]) / 2
    out.append(f'<ellipse class="body" cx="{front(( 0, 0))[0]:.1f}" cy="{front((0, neck[1] + head_r))[1]:.1f}" '
               f'rx="{0.075 * scale:.1f}" ry="{head_r * scale:.1f}"/>')
    line(front((0, hip_y + gap)), front((0, shoulder[1])))			# корпус
    line(front((-shoulder[0], shoulder[1])), front((shoulder[0], shoulder[1])))	# плечевой пояс
    line(front((0, shoulder[1])), front((0, neck[1])))				# шея
    line(front((-half, hip_y + gap)), front((half, hip_y + gap)))		# таз
    for sign in (1, -1):
        x = sign * half
        line(front((x, hip_y + gap)), front((x, hip_y - gap)))
        line(front((x, hip_y - gap)), front((x, ankle_y)))
        inner, outer = x + sign * sole['medial'], x + sign * sole['lateral']
        line(front((x, ankle_y)), front((x, 0.0)))
        line(front((inner, 0.0)), front((outer, 0.0)))
        sx = sign * shoulder[0]
        # руки на виде спереди отведены на ARM_DRAWN градусов, чтобы не закрывать ноги
        spread = math.radians(ARM_DRAWN)
        direction = numpy.array([sign * math.sin(spread), -math.cos(spread)])
        start = numpy.array([sx, shoulder[1]])
        roll_point = start + direction * gap
        elbow_point = start + direction * geometry['upperArm']
        wrist_point = elbow_point + direction * geometry['forearm']
        tip_point = wrist_point + direction * geometry['hand']
        line(front(start), front(tip_point))
        label_side = 1 if sign > 0 else -1
        tag = 'л' if sign > 0 else 'п'
        symbol(front((x, hip_y + gap)), 'v', f'1{tag}', label_side)
        symbol(front((x, hip_y)), None, f'2{tag}', label_side)
        symbol(front((x, hip_y - gap)), 'h', f'3{tag}', label_side)
        symbol(front((x, knee_y)), 'h', f'4{tag}', label_side)
        symbol(front((x, ankle_y + gap / 2)), 'h', f'5{tag}', label_side)
        symbol(front((x, ankle_y - gap / 4)), None, f'6{tag}', label_side)
        symbol(front(start), 'h', f'7{tag}', label_side)
        symbol(front(roll_point), None, f'8{tag}', label_side)
        symbol(front(elbow_point), 'h', f'9{tag}', label_side, tilt=-sign * ARM_DRAWN)
        out.append(f'<circle cx="{front(wrist_point)[0]:.1f}" cy="{front(wrist_point)[1]:.1f}" r="3" fill="#222"/>')
    # земля
    line((front_center - 200, ground), (front_center + 200, ground), 'dim')
    for index in range(-20, 21):
        out.append(f'<line class="dim" x1="{front_center + index * 10:.1f}" y1="{ground:.1f}" '
                   f'x2="{front_center + index * 10 - 6:.1f}" y2="{ground + 6:.1f}"/>')
    # размеры
    def dim_vertical(x, y1, y2, value, to_left=True):
        line((x, y1), (x, y2), 'dim')
        line((x - 4, y1), (x + 4, y1), 'dim')
        line((x - 4, y2), (x + 4, y2), 'dim')
        out.append(f'<text class="note" x="{x + (-6 if to_left else 6):.1f}" y="{(y1 + y2) / 2 + 4:.1f}" '
                   f'text-anchor="{"end" if to_left else "start"}">{value}</text>')
    xr = front((-half, 0))[0] - 75
    dim_vertical(xr, front((0, hip_y))[1], front((0, knee_y))[1], f'{geometry["thigh"] * 1000:.0f}')
    dim_vertical(xr, front((0, knee_y))[1], front((0, ankle_y))[1], f'{geometry["shank"] * 1000:.0f}')
    dim_vertical(xr, front((0, ankle_y))[1], front((0, 0))[1], f'{ankle_y * 1000:.0f}')
    out.append(f'<text class="note" x="{front_center}" y="{y_dim + 46}" text-anchor="middle">'
               f'руки показаны отведёнными на {ARM_DRAWN:.0f}° (в нулевой позе висят вдоль тела)</text>')
    line(front((-half, 0))[:1] + (y_dim,), front((half, 0))[:1] + (y_dim,), 'dim')
    out.append(f'<text class="note" x="{front_center}" y="{y_dim + 14}" text-anchor="middle">'
               f'{2 * half * 1000:.0f} (между центрами головок бёдер)</text>')
    out.append(f'<text class="note" x="{front_center}" y="{y_dim + 30}" text-anchor="middle">'
               f'плечи: {2 * shoulder[0] * 1000:.0f} между центрами головок плечевых костей</text>')

    # ---- вид справа
    out.append(f'<text x="{side_center}" y="22" text-anchor="middle" font-size="14" font-weight="bold">Вид справа</text>')
    out.append(f'<ellipse class="body" cx="{side((0, 0, 0.0))[0]:.1f}" cy="{side((0, neck[1] + head_r, 0))[1]:.1f}" '
               f'rx="{0.095 * scale:.1f}" ry="{head_r * scale:.1f}"/>')
    line(side((0, hip_y + gap, 0)), side((0, shoulder[1], 0)))
    line(side((0, shoulder[1], 0)), side((0, neck[1], neck[2])))
    line(side((0, hip_y + gap, 0)), side((0, hip_y - gap, 0)))
    line(side((0, hip_y - gap, 0)), side((0, 0, 0)))
    line(side((0, 0, sole['heel'])), side((0, 0, sole['toe'])))
    line(side((0, shoulder[1], 0)), side((0, tip_y, 0)))
    symbol(side((0, hip_y + gap, 0)), 'v', '1', -1)
    symbol(side((0, hip_y, 0)), 'h', '2', -1)
    symbol(side((0, hip_y - gap, 0)), None, '3', -1)
    symbol(side((0, knee_y, 0)), None, '4', -1)
    symbol(side((0, ankle_y + gap / 2, 0)), None, '5', -1)
    symbol(side((0, ankle_y - gap / 4, 0)), 'h', '6', -1)
    symbol(side((0, shoulder[1], 0)), None, '7', 1)
    symbol(side((0, shoulder[1] - gap, 0)), 'h', '8', 1)
    symbol(side((0, elbow_y, 0)), None, '9', 1)
    out.append(f'<circle cx="{side((0, wrist_y, 0))[0]:.1f}" cy="{side((0, wrist_y, 0))[1]:.1f}" r="3" fill="#222"/>')
    xa = side_center + 70
    dim_vertical(xa, side((0, shoulder[1], 0))[1], side((0, elbow_y, 0))[1], f'{geometry["upperArm"] * 1000:.0f}', False)
    dim_vertical(xa, side((0, elbow_y, 0))[1], side((0, wrist_y, 0))[1], f'{geometry["forearm"] * 1000:.0f}', False)
    dim_vertical(xa, side((0, wrist_y, 0))[1], side((0, tip_y, 0))[1], f'{geometry["hand"] * 1000:.0f}', False)
    line((side_center - 170, ground), (side_center + 170, ground), 'dim')
    for index in range(-17, 18):
        out.append(f'<line class="dim" x1="{side_center + index * 10:.1f}" y1="{ground:.1f}" '
                   f'x2="{side_center + index * 10 - 6:.1f}" y2="{ground + 6:.1f}"/>')
    line((side((0, 0, sole['heel']))[0], y_dim), (side((0, 0, sole['toe']))[0], y_dim), 'dim')
    out.append(f'<text class="note" x="{side((0, 0, (sole["heel"] + sole["toe"]) / 2))[0]:.1f}" y="{y_dim + 14}" '
               f'text-anchor="middle">стопа {sole["length"] * 1000:.0f} (пятка {-sole["heel"] * 1000:.0f} '
               f'за осью голеностопа)</text>')
    out.append(f'<text class="note" x="{side_center}" y="{y_dim + 30}" text-anchor="middle">'
               f'рост {head_top * 1000:.0f}, центр тазобедренного {hip_y * 1000:.0f} над полом</text>')

    # ---- легенда
    legend_y = 60
    lx = 900
    out.append(f'<text x="{lx}" y="{legend_y}" font-weight="bold">Условные знаки</text>')
    symbol((lx + 10, legend_y + 22), None)
    out.append(f'<text class="note" x="{lx + 26}" y="{legend_y + 26}">ось ⟂ листу</text>')
    symbol((lx + 10, legend_y + 50), 'h')
    out.append(f'<text class="note" x="{lx + 26}" y="{legend_y + 54}">ось вдоль</text>')
    symbol((lx + 10, legend_y + 82), 'v')
    out.append(f'<text class="note" x="{lx + 26}" y="{legend_y + 86}">ось вертик.</text>')
    notes = ['1 поворот бедра', '2 отведение бедра', '3 сгибание бедра', '4 колено',
             '5 тыльн. сгиб. стопы', '6 инверсия стопы', '7 сгибание плеча', '8 отведение плеча', '9 локоть',
             '', 'Оси 1–3 пересекаются', 'в центре головки бедра,', 'оси 5–6 — в центре', 'голеностопа, 7–8 —',
             'в центре головки', 'плеча; на рисунке', 'знаки разнесены.', '', 'л / п — левая / правая',
             'Размеры — мм.']
    for index, note in enumerate(notes):
        out.append(f'<text class="note" x="{lx}" y="{legend_y + 120 + index * 15}">{note}</text>')
    out.append('</svg>')
    return '\n'.join(out) + '\n'


def main():
    scheme = build()
    json.dump(scheme, open(os.path.join(REPO, 'data', 'robot_minimal.json'), 'w'), indent=1, ensure_ascii=False)
    open(os.path.join(REPO, 'data', 'robot_minimal.urdf'), 'w').write(urdf(scheme))
    open(os.path.join(REPO, 'docs', 'robot_minimal.svg'), 'w').write(svg(scheme))
    geometry = scheme['geometry']
    print('joints', len(scheme['joints']))
    for joint in scheme['joints']:
        if joint['side'] == 'left':
            print(f"  {joint['number']} {joint['name']:22} axis {joint['axis']} dev {joint['axisDeviationDeg']:5.1f}° "
                  f"limits {joint['limitsDeg']} (human {joint['humanLimitsDeg']})")
    print(json.dumps(geometry, ensure_ascii=False))
    for item in scheme['extensions']:
        print('  ext', item['name'], item['humanLimitsDeg'])


if __name__ == '__main__':
    main()
