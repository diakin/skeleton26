"""Расширенная кинематическая схема робота (33 степени свободы) по данным skeleton26.

К минимальной схеме (tools/robot_minimal.py, 18 степеней свободы) добавлено то, что нужно для свободного
движения (docs/ROBOT_MOTIONS.md):
  корпус (3, общие) — поворот, наклон вбок, наклон вперёд / назад в поясничном отделе (уровень L3–L4);
  шея (2, общие)     — поворот и наклон головы (у затылочно-атлантового сустава);
  нога (+1)          — пальцы стопы: плюснефаланговые суставы, одна ось у головок плюсневых костей;
  рука (+4)          — поворот плеча, пронация предплечья, сгибание кисти, хват (пальцы II–V вместе).
Итого 7 на ногу, 7 на руку, 3 корпуса, 2 шеи.

Звенья — те же человеческие доли de Leva (1996): туловище разделено на нижнюю часть (таз, LPT) и верхнюю
(UPT + MPT) по уровню L3–L4; кисть — на ладонь и пальцы II–V, стопа — на заднюю часть и пальцы по доле
объёма костей skeleton26 (допущение: у пальцев та же доля массы, что и объёма костей).

Пределы — пределы skeleton26 (суммы по уровням для корпуса и шеи). Знаки — как в skeleton26:
положительный угол — сгибание (корпус и голова вперёд, кисть и пальцы в сторону ладони, пальцы стопы
вниз), наклон влево, поворот влево (корпус, голова), поворот плеча внутрь, пронация.

В URDF у приводов effort и velocity — требования из docs/ROBOT_DYNAMICS.md и docs/ROBOT_MOTIONS.md
(момент в Н·м, скорость в рад/с); 0 — не определено.

Использование: python3 tools/robot_extended.py
Выход: data/robot_extended.json, data/robot_extended.urdf, docs/robot_extended.png
"""
import json
import math
import os
import sys

import numpy

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..')
sys.path.insert(0, HERE)
import robot_minimal as minimal  # noqa: E402

# de Leva 1996, таблица 4 (мужчины): части туловища. Доля массы, центр масс (доля от начала отрезка),
# радиусы инерции (поперечная, передне-задняя, продольная оси), доли длины
DE_LEVA_TRUNK = {
    'upper_trunk': {'segment': 'SUPR → XYPH (яремная вырезка — мечевидный отросток)', 'mass': 0.1596,
                    'com': 0.2999, 'radii': (0.716, 0.454, 0.659)},
    'middle_trunk': {'segment': 'XYPH → OMPH (мечевидный отросток — пупок)', 'mass': 0.1633, 'com': 0.4502,
                     'radii': (0.482, 0.468, 0.383)},
    'lower_trunk': {'segment': 'OMPH → MIDH (пупок — середина центров тазобедренных)', 'mass': 0.1117,
                    'com': 0.6115, 'radii': (0.615, 0.551, 0.587)},
}
FINGER_GROUP = 'ossa digitorum manus'
TOE_GROUP = 'ossa digitorum pedis'

RUSSIAN = dict(minimal.RUSSIAN, **{
    'toe_pitch': 'плюснефаланговые: сгибание / разгибание пальцев стопы',
    'waist_yaw': 'поясничный отдел (L3–L4): поворот корпуса влево / вправо',
    'waist_roll': 'поясничный отдел: наклон корпуса влево / вправо',
    'waist_pitch': 'поясничный отдел: наклон вперёд / назад',
    'neck_yaw': 'шея: поворот головы влево / вправо',
    'neck_pitch': 'шея: наклон головы вперёд / назад',
    'shoulder_yaw': 'плечевой: поворот внутрь / наружу',
    'forearm_roll': 'лучелоктевые: пронация (0 — супинация)',
    'wrist_pitch': 'кисть: сгибание / разгибание',
    'hand_grip': 'пястно-фаланговые II–V: сгибание пальцев (хват)',
})
HUMAN = dict(minimal.HUMAN, **{
    'toe_pitch': 'Articulationes metatarsophalangeae — flexio (ось I пальца)',
    'waist_yaw': 'Columna thoracica + lumbalis — rotatio (17 уровней)',
    'waist_roll': 'Columna thoracica + lumbalis — inclinatio lateralis',
    'waist_pitch': 'Columna thoracica + lumbalis — flexio',
    'neck_yaw': 'Articulationes atlantooccipitalis, atlantoaxialis, C2–C3 … C7–T1 — rotatio',
    'neck_pitch': 'те же уровни — flexio',
    'shoulder_yaw': 'Articulatio humeri — rotatio',
    'forearm_roll': 'Articulationes radioulnares — pronatio',
    'wrist_pitch': 'Articulatio radiocarpalis + mediocarpalis — flexio (орган управления carpus.flexio)',
    'hand_grip': 'Articulationes metacarpophalangeae II–V — flexio (ось III пальца)',
})
# требования к приводам: (момент Н·м, скорость рад/с, откуда); 0 — не определено
REQUIREMENTS = {
    'hip_yaw': (72, 0, 'бег (ROBOT_DYNAMICS.md)'),
    'hip_roll': (233, 0, 'бег'),
    'hip_pitch': (317, 14, 'бег; группировка в сальто за 0,3 с (ROBOT_MOTIONS.md)'),
    'knee_pitch': (252, 33, 'бег, прыжок; скорость — удар по мячу'),
    'ankle_pitch': (283, 11.7, 'бег'),
    'ankle_roll': (44, 0, 'бег'),
    'toe_pitch': (14, 0, 'сила сгибателей пальцев человека; нагрузку держат упор и пружина'),
    'waist_yaw': (50, 10, 'разгон верхней части тела (оценка)'),
    'waist_roll': (0, 0, 'не определено'),
    'waist_pitch': (250, 0, 'наибольшая сила разгибания корпуса человека'),
    'neck_yaw': (10, 0, 'оценка'),
    'neck_pitch': (10, 0, 'оценка'),
    'shoulder_pitch': (100, 19, 'подтягивание; мах руками в сальто'),
    'shoulder_roll': (100, 0, 'подтягивание широким хватом'),
    'shoulder_yaw': (35, 0, 'наибольшая сила поворота плеча (оценка)'),
    'elbow_pitch': (92, 0, 'подтягивание'),
    'forearm_roll': (10, 0, 'отжимание'),
    'wrist_pitch': (30, 0, 'стойка на руках, колесо; нагрузку держит упор'),
    'hand_grip': (28, 0, 'хват 700 Н на кисть при плече 0,04 м (допущение)'),
}
LEG = ['hip_yaw', 'hip_roll', 'hip_pitch', 'knee_pitch', 'ankle_pitch', 'ankle_roll', 'toe_pitch']
ARM = ['shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow_pitch', 'forearm_roll', 'wrist_pitch', 'hand_grip']
CENTER = ['waist_yaw', 'waist_roll', 'waist_pitch', 'neck_yaw', 'neck_pitch']


def bone_mesh(skeleton, binary, bone):
    vertices, faces, base = [], [], 0
    for part in bone['mesh']:
        local = numpy.frombuffer(binary, '<i2', part['vertexCount'] * 3, part['vertexOffset']).reshape(-1, 3)
        vertices.append(local * skeleton['meshUnit'] + numpy.array(bone['pivot']))
        index = numpy.frombuffer(binary, '<u2', part['indexCount'], part['indexOffset']).reshape(-1, 3).astype(int)
        faces.append(index + base)
        base += part['vertexCount']
    return numpy.vstack(vertices), numpy.vstack(faces)


def volume(vertices, faces):
    """Объём замкнутой сетки (сумма объёмов тетраэдров от начала координат)."""
    tri = vertices[faces]
    return abs(float(numpy.einsum('ij,ij->i', tri[:, 0], numpy.cross(tri[:, 1], tri[:, 2])).sum()) / 6)


def box_inertia(mass, size):
    """Тензор инерции однородного бруса с размерами (x, y, z) относительно центра."""
    sx, sy, sz = size
    return numpy.diag([mass * (sy ** 2 + sz ** 2) / 12, mass * (sx ** 2 + sz ** 2) / 12, mass * (sx ** 2 + sy ** 2) / 12])


def shift(inertia, mass, offset):
    offset = numpy.asarray(offset, dtype=float)
    return inertia + mass * (offset @ offset * numpy.eye(3) - numpy.outer(offset, offset))


def combine(parts):
    """[(масса, центр масс, тензор относительно своего центра)] -> одно тело."""
    mass = sum(part[0] for part in parts)
    com = sum(part[0] * numpy.asarray(part[1]) for part in parts) / mass
    inertia = sum(shift(numpy.asarray(part[2]), part[0], numpy.asarray(part[1]) - com) for part in parts)
    return mass, com, inertia


def subtract(whole, part):
    """Тело без части: масса, центр масс, тензор относительно нового центра."""
    mass = whole[0] - part[0]
    com = (whole[0] * numpy.asarray(whole[1]) - part[0] * numpy.asarray(part[1])) / mass
    inertia = (shift(numpy.asarray(whole[2]), whole[0], numpy.asarray(whole[1]) - com)
               - shift(numpy.asarray(part[2]), part[0], numpy.asarray(part[1]) - com))
    return mass, com, inertia


def segment(kind, table, start, end, total_mass, sagittal=(1, 0, 0)):
    """Звено de Leva от start к end: масса, центр масс, тензор (оси skeleton26)."""
    start, end = numpy.asarray(start, dtype=float), numpy.asarray(end, dtype=float)
    length = float(numpy.linalg.norm(end - start))
    mass = table['mass'] * total_mass
    com = start + table['com'] * (end - start)
    moments = minimal.principal_inertia(mass, length, table['radii'])
    return mass, com, minimal.frame_inertia(moments, start - end, list(sagittal)), length


def build():
    base = minimal.build()
    skeleton, bones, points = minimal.load()
    binary = open(os.path.join(REPO, skeleton['meshFile']), 'rb').read()
    controls = {control['id']: control for control in skeleton['controls']}
    pivot = {key: numpy.array(bone['pivot']) for key, bone in bones.items()}
    geometry = dict(base['geometry'])
    hip_height = geometry['hipHeight']
    lift = hip_height - pivot['left_femur'][1]  # высота скелета -> робота
    mass_total = base['dynamics']['bodyMass']
    old = base['dynamics']['bodies']
    down = numpy.array([0.0, -1.0, 0.0])

    # --- новые точки схемы ---
    waist = pivot['third_lumbar_vertebra'] + [0.0, lift, 0.0]  # сустав L3–L4
    waist[0] = 0.0
    xiphoid = points('xiphoid_process')
    xiphoid_height = float(xiphoid[:, 1].min() + lift)
    supr = numpy.array(old['trunk']['landmarks']['SUPR на оси'])  # SUPR на вертикальной оси корпуса (docs/TRUNK_COM.md)
    midh = numpy.array(old['trunk']['landmarks']['MIDH'])

    def on_trunk_line(height):
        share = (supr[1] - height) / (supr[1] - midh[1])
        return supr + share * (midh - supr)
    xyph, omph = on_trunk_line(xiphoid_height), on_trunk_line(float(waist[1]))
    shoulder = numpy.array([geometry['shoulder'][0], geometry['shoulder'][1], 0.0])
    elbow = shoulder + down * geometry['upperArm']
    wrist = elbow + down * geometry['forearm']
    met3 = float(old['forearm_hand']['landmarks']['MET3 от центра лучезапястного, м'])
    mcp = wrist + down * met3
    finger_length = geometry['hand'] - met3
    # плюснефаланговые: середина центров I и V суставов, в системе стопы робота (стопа прямо вперёд)
    ankle_skeleton = pivot['left_talus']
    toe_out = math.radians(base['human']['toeOutDeg'])
    forward = numpy.array([math.sin(toe_out), 0.0, math.cos(toe_out)])
    lateral = numpy.array([math.cos(toe_out), 0.0, -math.sin(toe_out)])
    mtp_skeleton = (pivot['proximal_phalanx_of_left_big_toe'] + pivot['proximal_phalanx_of_left_little_toe']) / 2
    ankle = numpy.array([geometry['pelvisHalfWidth'], geometry['ankleHeight'], 0.0])
    mtp = ankle + [float((mtp_skeleton - ankle_skeleton) @ lateral), float(mtp_skeleton[1] - ankle_skeleton[1]),
                   float((mtp_skeleton - ankle_skeleton) @ forward)]
    toe_tip = numpy.array(geometry['footToe'])
    toe_length = float(toe_tip[2] - mtp[2])
    geometry.update({'waist': waist.round(5).tolist(), 'xiphoidHeight': round(xiphoid_height, 5),
                     'met3': round(met3, 5), 'fingers': round(finger_length, 5), 'mtp': mtp.round(5).tolist(),
                     'toes': round(toe_length, 5)})

    # --- доли пальцев по объёму костей ---
    def group_volume(groups, exclude=()):
        total = 0.0
        for key, bone in bones.items():
            if bone['side'] == 'left' and bone['group'] in groups and not any(word in key for word in exclude):
                total += volume(*bone_mesh(skeleton, binary, bone))
        return total
    foot_groups = ('ossa tarsi', 'ossa metatarsi', TOE_GROUP, 'ossa sesamoidea pedis')
    hand_groups = ('ossa carpi', 'ossa metacarpi', FINGER_GROUP)
    toe_share = group_volume((TOE_GROUP,)) / group_volume(foot_groups)
    finger_share = group_volume((FINGER_GROUP,), exclude=('thumb',)) / group_volume(hand_groups)

    # --- звенья ---
    bodies = {}

    def add(name, body, segment_text, extra=None):
        mass, com, inertia = body[:3]
        bodies[name] = {'mass': round(float(mass), 4), 'com': [round(float(value), 5) for value in com],
                        'inertia': [[round(float(value), 6) for value in row] for row in inertia],
                        'segment': segment_text}
        if extra:
            bodies[name].update(extra)
    lower = segment('lower_trunk', DE_LEVA_TRUNK['lower_trunk'], omph, midh, mass_total)
    upper = segment('upper_trunk', DE_LEVA_TRUNK['upper_trunk'], supr, xyph, mass_total)
    middle = segment('middle_trunk', DE_LEVA_TRUNK['middle_trunk'], xyph, omph, mass_total)
    add('pelvis', lower, DE_LEVA_TRUNK['lower_trunk']['segment'])
    add('torso', combine([upper[:3], middle[:3]]),
        DE_LEVA_TRUNK['upper_trunk']['segment'] + ' + ' + DE_LEVA_TRUNK['middle_trunk']['segment'])
    for name in ('head', 'thigh', 'shank', 'upper_arm'):
        bodies[name] = {key: old[name][key] for key in ('mass', 'com', 'inertia', 'segment')}
    forearm = segment('forearm', minimal.DE_LEVA['forearm'], elbow, wrist, mass_total)
    add('forearm', forearm, minimal.DE_LEVA['forearm']['segment'])
    hand = segment('hand', minimal.DE_LEVA['hand'], wrist, mcp, mass_total)
    fingers_mass = finger_share * hand[0]
    fingers = (fingers_mass, mcp + down * finger_length / 2, box_inertia(fingers_mass, (0.08, finger_length, 0.02)))
    add('palm', subtract(hand[:3], fingers), 'кисть de Leva без пальцев II–V', {'fingerShare': round(finger_share, 4)})
    add('fingers', fingers, 'пальцы II–V: доля массы кисти по объёму костей, однородный брус 80 × длина × 20 мм')
    foot = (old['foot']['mass'], numpy.array(old['foot']['com']), numpy.array(old['foot']['inertia']))
    toes_mass = toe_share * foot[0]
    sole = geometry['sole']
    toes = (toes_mass, [mtp[0], mtp[1] - 0.005, mtp[2] + toe_length / 2],
            box_inertia(toes_mass, (sole['width'], 0.02, toe_length)))
    add('rearfoot', subtract(foot, toes), 'стопа de Leva без пальцев', {'toeShare': round(toe_share, 4)})
    add('toes', toes, 'пальцы стопы: доля массы стопы по объёму костей, однородный брус ширина стопы × 20 мм × длина')

    # --- суставы ---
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
    spine = [f'{word}_thoracic_vertebra' for word in ordinal] + [f'{word}_lumbar_vertebra' for word in ordinal[:5]]
    neck_bones = ['occipital_bone', 'atlas', 'axis'] + [f'{word}_cervical_vertebra' for word in ordinal[2:7]]

    def dof_item(key, dof):
        return next(item for item in bones[key]['joint']['dofs'] if item['id'] == dof)
    new = {
        'waist_yaw': (dof_item('third_lumbar_vertebra', 'rotatio')['axis'], total(spine, 'rotatio'), waist),
        'waist_roll': (dof_item('third_lumbar_vertebra', 'inclinatio')['axis'], total(spine, 'inclinatio'), waist),
        'waist_pitch': (dof_item('third_lumbar_vertebra', 'flexio')['axis'], total(spine, 'flexio'), waist),
        'neck_yaw': (dof_item('atlas', 'rotatio')['axis'], total(neck_bones, 'rotatio'), numpy.array(geometry['neck'])),
        'neck_pitch': (dof_item('occipital_bone', 'flexio')['axis'], total(neck_bones, 'flexio'),
                       numpy.array(geometry['neck'])),
    }
    side_new = {
        'shoulder_yaw': ('left_humerus', 'rotatio', None, shoulder),
        'forearm_roll': ('left_radius', 'pronatio', None, elbow),
        'wrist_pitch': ('left_lunate', 'flexio', 'left.carpus.flexio', wrist),
        'hand_grip': ('proximal_phalanx_of_left_middle_finger', 'flexio', None, mcp),
        'toe_pitch': ('proximal_phalanx_of_left_big_toe', 'flexio', None, mtp),
    }
    robot_limits = {'hand_grip': (0, None)}  # без переразгибания пальцев
    old_joints = {joint['name']: joint for joint in base['joints']}
    joints = []

    def mirror_point(point, side):
        return [float(point[0]) if side == 'left' else -float(point[0]), float(point[1]), float(point[2])]

    def requirement(name):
        torque, speed, source = REQUIREMENTS[name]
        return {'torqueNm': torque, 'speedRadS': speed, 'source': source}
    number = 0
    for limb, chain in (('leg', LEG), ('arm', ARM)):
        for side in ('left', 'right'):
            for name in chain:
                number_in_chain = chain.index(name) + 1
                key = f'{side}_{name}'
                if key in old_joints:
                    joint = dict(old_joints[key])
                else:
                    bone, dof, control, point = side_new[name]
                    bone = bone.replace('left', side)
                    item = dof_item(bone, dof)
                    low, high = item['min'], item['max']
                    if control:
                        control_item = controls[control.replace('left', side)]
                        low, high = control_item['min'], control_item['max']
                    human_axis = item['axis']
                    principal, deviation = minimal.snap(human_axis)
                    deviation_foot = None
                    if name == 'toe_pitch':  # отклонение оси — в системе стопы (стопа робота прямо вперёд)
                        turn = toe_out if side == 'left' else -toe_out
                        rotated = numpy.array([math.cos(turn) * human_axis[0] - math.sin(turn) * human_axis[2],
                                               human_axis[1],
                                               math.sin(turn) * human_axis[0] + math.cos(turn) * human_axis[2]])
                        deviation_foot = round(math.degrees(math.acos(abs(rotated @ principal) / numpy.linalg.norm(rotated))), 1)
                    override = robot_limits.get(name)
                    robot_low = override[0] if override and override[0] is not None else low
                    robot_high = override[1] if override and override[1] is not None else high
                    joint = {'name': key, 'side': side, 'limb': limb, 'motion': RUSSIAN[name], 'human': HUMAN[name],
                             'axis': principal.tolist(), 'humanAxis': [round(value, 5) for value in human_axis],
                             'axisDeviationDeg': round(deviation, 1), 'axisDeviationFootDeg': deviation_foot,
                             'humanLimitsDeg': [low, high], 'limitsDeg': [robot_low, robot_high],
                             'position': [round(value, 5) for value in mirror_point(point, side)]}
                number += 1
                joint['number'] = number
                joint['chainIndex'] = number_in_chain
                joint['requirement'] = requirement(name)
                joints.append(joint)
    for name in CENTER:
        human_axis, limits, point = new[name]
        principal, deviation = minimal.snap(human_axis)
        number += 1
        joints.append({'number': number, 'name': name, 'side': 'center', 'limb': 'waist' if name.startswith('waist') else 'neck',
                       'motion': RUSSIAN[name], 'human': HUMAN[name], 'axis': principal.tolist(),
                       'humanAxis': [round(value, 5) for value in human_axis], 'axisDeviationDeg': round(deviation, 1),
                       'axisDeviationFootDeg': None, 'humanLimitsDeg': limits, 'limitsDeg': limits,
                       'position': [round(float(value), 5) for value in point], 'requirement': requirement(name)})

    # центр масс всего тела в нулевой позе
    total_mass, moment = 0.0, numpy.zeros(3)
    for name, body in bodies.items():
        count = 1 if name in ('pelvis', 'torso', 'head') else 2
        com = numpy.array(body['com'])
        total_mass += count * body['mass']
        moment += count * body['mass'] * (com if count == 1 else com * [0, 1, 1])
    whole = {'mass': round(total_mass, 3), 'com': (moment / total_mass).round(5).tolist()}
    trunk = combine([(bodies[name]['mass'], bodies[name]['com'], bodies[name]['inertia']) for name in ('pelvis', 'torso')])
    check = {'trunkComMinimal': old['trunk']['com'], 'trunkComExtended': trunk[1].round(5).tolist(),
             'wholeComMinimal': base['dynamics']['whole']['com']}
    return {'about': 'Расширенная кинематическая схема человекообразного робота по skeleton26 (tools/robot_extended.py), '
                     '33 степени свободы. Оси: X — влево, Y — вверх, Z — вперёд, метры, пол Y = 0. Цепи: таз → бедро → '
                     'голень → стопа → пальцы; таз → корпус (поясница) → голова (шея); корпус → плечо → предплечье → '
                     'кисть → пальцы. requirement — требования к приводу (docs/ROBOT_DYNAMICS.md, docs/ROBOT_MOTIONS.md), '
                     '0 — не определено.',
            'geometry': geometry, 'human': base['human'], 'joints': joints,
            'dynamics': {'about': 'Человеческие звенья de Leva (1996), мужчины; туловище — три части de Leva; пальцы кисти '
                                  'и стопы — по доле объёма костей skeleton26. Центры масс и тензоры — в осях skeleton26 для '
                                  'нулевой позы, левая сторона (правая — отражение X).',
                         'bodyMass': mass_total, 'bodies': bodies, 'whole': whole, 'check': check}}


# ---------------------------------------------------------------- URDF

def urdf(scheme):
    geometry = scheme['geometry']
    joints = {joint['name']: joint for joint in scheme['joints']}
    bodies = scheme['dynamics']['bodies']
    ros, fmt = minimal.ros, minimal.fmt
    hip_height = geometry['hipHeight']
    permutation = numpy.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float)
    mirror = numpy.diag([-1.0, 1.0, 1.0])
    lines = ['<?xml version="1.0"?>',
             '<!-- skeleton26: расширенная кинематическая схема человекообразного робота, 33 степени свободы.',
             '     Создано tools/robot_extended.py по data/skeleton.json, CC0 1.0.',
             '     Оси ROS: x вперёд, y влево, z вверх; начало — середина между центрами тазобедренных суставов',
             f'     (высота над полом {hip_height:.4f} м). Массы и моменты инерции — человеческие, de Leva (1996),',
             f'     масса тела {scheme["dynamics"]["bodyMass"]} кг. effort (Н·м) и velocity (рад/с) — требования к приводам',
             '     из docs/ROBOT_DYNAMICS.md и docs/ROBOT_MOTIONS.md; 0 — не определено. -->',
             '<robot name="skeleton26_extended">']

    def inertial(body_name, frame_origin, side='left'):
        body = bodies[body_name]
        com, tensor = numpy.array(body['com']), numpy.array(body['inertia'])
        origin = numpy.array(frame_origin, dtype=float)
        if side == 'right':
            com, origin, tensor = mirror @ com, mirror @ origin, mirror @ tensor @ mirror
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

    def joint(name, parent, child, origin, key=None):
        lines.append(f'  <joint name="{name}" type="{"revolute" if key else "fixed"}">')
        lines.append(f'    <parent link="{parent}"/><child link="{child}"/>')
        lines.append(f'    <origin xyz="{fmt(origin)}" rpy="0 0 0"/>')
        if key:
            item = joints[key]
            lines.append(f'    <axis xyz="{fmt(ros(item["axis"]))}"/>')
            low, high = (math.radians(value) for value in item['limitsDeg'])
            need = item['requirement']
            lines.append(f'    <limit lower="{low:.5f}" upper="{high:.5f}" effort="{need["torqueNm"]}" '
                         f'velocity="{need["speedRadS"]}"/>')
        lines.append('  </joint>')

    def rel(point, frame):
        """Точка (оси skeleton26) относительно начала звена frame (оси skeleton26) -> ROS."""
        return ros([point[0] - frame[0], point[1] - frame[1], point[2] - frame[2]])

    half = geometry['pelvisHalfWidth']
    pelvis_origin = [0.0, hip_height, 0.0]
    waist = geometry['waist']
    # base_link без массы: у корневого звена масса в Pinocchio не учитывается (как в минимальной схеме)
    link('base_link', comment=f'начало: середина центров тазобедренных, {hip_height:.4f} м над полом')
    link('pelvis', ([0, 0, 0.03], f'<box size="0.12 {2 * half + 0.06:.3f} 0.12"/>'),
         'таз: нижняя часть туловища de Leva (пупок — тазобедренные)', ('pelvis', pelvis_origin))
    joint('pelvis_fixed', 'base_link', 'pelvis', [0, 0, 0])
    # корпус
    link('waist_yaw_link', comment='корпус: поясничный отдел, L3–L4')
    joint('waist_yaw', 'pelvis', 'waist_yaw_link', rel(waist, pelvis_origin), 'waist_yaw')
    link('waist_roll_link')
    joint('waist_roll', 'waist_yaw_link', 'waist_roll_link', [0, 0, 0], 'waist_roll')
    shoulder = geometry['shoulder']
    torso_height = shoulder[1] - waist[1]
    link('torso', ([0, 0, torso_height / 2], f'<box size="0.16 {2 * shoulder[0] - 0.06:.3f} {torso_height:.3f}"/>'),
         'корпус: верхняя и средняя части туловища de Leva', ('torso', waist))
    joint('waist_pitch', 'waist_roll_link', 'torso', [0, 0, 0], 'waist_pitch')
    neck = geometry['neck']
    head = geometry['headTop'] - neck[1]
    link('neck_yaw_link', comment='шея')
    joint('neck_yaw', 'torso', 'neck_yaw_link', rel(neck, waist), 'neck_yaw')
    link('head', ([0, 0, head / 2], f'<sphere radius="{head / 2:.3f}"/>'), mass=('head', neck))
    joint('neck_pitch', 'neck_yaw_link', 'head', [0, 0, 0], 'neck_pitch')

    for side, sign in (('left', 1), ('right', -1)):
        def key(name):
            return f'{side}_{name}'
        hip_point = [half, hip_height, 0]
        knee_point = [half, geometry['ankleHeight'] + geometry['shank'], 0]
        ankle_point = [half, geometry['ankleHeight'], 0]
        link(key('hip_yaw_link'), comment=f'{side} leg')
        joint(key('hip_yaw'), 'pelvis', key('hip_yaw_link'), [0, sign * half, 0], key('hip_yaw'))
        link(key('hip_roll_link'))
        joint(key('hip_roll'), key('hip_yaw_link'), key('hip_roll_link'), [0, 0, 0], key('hip_roll'))
        link(key('thigh'), ([0, 0, -geometry['thigh'] / 2], f'<cylinder radius="0.035" length="{geometry["thigh"]:.4f}"/>'),
             mass=('thigh', hip_point, side))
        joint(key('hip_pitch'), key('hip_roll_link'), key('thigh'), [0, 0, 0], key('hip_pitch'))
        link(key('shank'), ([0, 0, -geometry['shank'] / 2], f'<cylinder radius="0.03" length="{geometry["shank"]:.4f}"/>'),
             mass=('shank', knee_point, side))
        joint(key('knee_pitch'), key('thigh'), key('shank'), [0, 0, -geometry['thigh']], key('knee_pitch'))
        link(key('ankle_pitch_link'))
        joint(key('ankle_pitch'), key('shank'), key('ankle_pitch_link'), [0, 0, -geometry['shank']], key('ankle_pitch'))
        sole = geometry['sole']
        mtp = geometry['mtp']
        rear_length = mtp[2] - sole['heel']
        center_y = sign * (sole['medial'] + sole['lateral']) / 2
        link(key('foot'), ([(sole['heel'] + mtp[2]) / 2, center_y, -geometry['ankleHeight'] + 0.01],
                           f'<box size="{rear_length:.4f} {sole["width"]:.4f} 0.02"/>'),
             mass=('rearfoot', ankle_point, side))
        joint(key('ankle_roll'), key('ankle_pitch_link'), key('foot'), [0, 0, 0], key('ankle_roll'))
        link(key('sole'))
        joint(key('sole_fixed'), key('foot'), key('sole'), [0, 0, -geometry['ankleHeight']])
        toe_offset = [sign * (mtp[0] - half), mtp[1] - geometry['ankleHeight'], mtp[2]]
        link(key('toes'), ([geometry['toes'] / 2, 0, -mtp[1] + 0.01], f'<box size="{geometry["toes"]:.4f} {sole["width"]:.4f} 0.02"/>'),
             mass=('toes', mtp, side))
        joint(key('toe_pitch'), key('foot'), key('toes'), ros(toe_offset), key('toe_pitch'))

        shoulder_point = [shoulder[0], shoulder[1], 0]
        elbow_point = [shoulder[0], shoulder[1] - geometry['upperArm'], 0]
        wrist_point = [shoulder[0], elbow_point[1] - geometry['forearm'], 0]
        mcp_point = [shoulder[0], wrist_point[1] - geometry['met3'], 0]
        link(key('shoulder_pitch_link'), comment=f'{side} arm')
        joint(key('shoulder_pitch'), 'torso', key('shoulder_pitch_link'),
              ros([sign * shoulder[0], shoulder[1] - waist[1], -waist[2]]), key('shoulder_pitch'))
        link(key('shoulder_roll_link'))
        joint(key('shoulder_roll'), key('shoulder_pitch_link'), key('shoulder_roll_link'), [0, 0, 0], key('shoulder_roll'))
        link(key('upper_arm'), ([0, 0, -geometry['upperArm'] / 2], f'<cylinder radius="0.025" length="{geometry["upperArm"]:.4f}"/>'),
             mass=('upper_arm', shoulder_point, side))
        joint(key('shoulder_yaw'), key('shoulder_roll_link'), key('upper_arm'), [0, 0, 0], key('shoulder_yaw'))
        link(key('elbow_link'))
        joint(key('elbow_pitch'), key('upper_arm'), key('elbow_link'), [0, 0, -geometry['upperArm']], key('elbow_pitch'))
        link(key('forearm'), ([0, 0, -geometry['forearm'] / 2], f'<cylinder radius="0.02" length="{geometry["forearm"]:.4f}"/>'),
             mass=('forearm', elbow_point, side))
        joint(key('forearm_roll'), key('elbow_link'), key('forearm'), [0, 0, 0], key('forearm_roll'))
        link(key('palm'), ([0, 0, -geometry['met3'] / 2], f'<box size="0.03 0.08 {geometry["met3"]:.4f}"/>'),
             mass=('palm', wrist_point, side))
        joint(key('wrist_pitch'), key('forearm'), key('palm'), [0, 0, -geometry['forearm']], key('wrist_pitch'))
        link(key('fingers'), ([0, 0, -geometry['fingers'] / 2], f'<box size="0.02 0.08 {geometry["fingers"]:.4f}"/>'),
             mass=('fingers', mcp_point, side))
        joint(key('hand_grip'), key('palm'), key('fingers'), [0, 0, -geometry['met3']], key('hand_grip'))
        link(key('hand_tip'))
        joint(key('hand_tip_fixed'), key('fingers'), key('hand_tip'), [0, 0, -geometry['fingers']])
    lines.append('</robot>')
    return '\n'.join(lines) + '\n'


def main():
    scheme = build()
    with open(os.path.join(REPO, 'data', 'robot_extended.json'), 'w') as target:
        json.dump(scheme, target, indent=1, ensure_ascii=False)
    with open(os.path.join(REPO, 'data', 'robot_extended.urdf'), 'w') as target:
        target.write(urdf(scheme))
    print('joints', len(scheme['joints']))
    for joint in scheme['joints']:
        if joint['side'] != 'right':
            print(f"  {joint['number']:2} {joint['name']:22} axis {joint['axis']} dev {joint['axisDeviationDeg']:5.1f}° "
                  f"limits {joint['limitsDeg']} pos {joint['position']}")
    print(json.dumps(scheme['dynamics']['whole']), json.dumps(scheme['dynamics']['check']))
    for name, body in scheme['dynamics']['bodies'].items():
        print(f"  {name:10} {body['mass']:7.4f} {body['com']}")


if __name__ == '__main__':
    main()
