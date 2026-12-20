"""Требования к приводам робота skeleton26 при человеческих показателях движения и силы мышц,
которые дают эти моменты на местах своего крепления.

Звенья — человеческие (data/robot_minimal.json, раздел dynamics: de Leva 1996), масса тела 70,15 кг.

1. Требования к суставам (момент, скорость, мощность) по видам движения:
   - бег 100 м за 12 с — измеренные моменты и мощности при беге 3,50–8,95 м/с (Schache et al. 2011):
     наибольшее из измеренных и продолжение до нужной скорости (оценка);
   - прыжок вверх с места 35 см — измерения McHugh et al. 2024 (прыжок 37,8 см) и проверка по импульсу;
   - прыжок в высоту 1,20 м — расчёт по импульсу: скорость отрыва и сила на толчковую ногу;
   - подъём по лестнице — измерения Wang et al. 2003;
   - мах руками при беге и груз в руке — расчёт по звеньям схемы (допущения названы в коде).
2. Мышцы: для каждого требования — мышцы, которые дают момент нужного знака, их плечи относительно
   оси сустава схемы по местам крепления в слое BodyParts3D (data/soft.json, левая сторона; у руки —
   по изменению длины пути с огибанием головки плечевой кости и блока локтя) и силы
   при одинаковой доле от максимальной изометрической силы (модели OpenSim: Rajagopal 2016 — нога,
   Seth 2019 — плечо, arm26 / Holzbaur 2005 — мышцы, проходящие через локоть).

Использование: python3 tools/robot_dynamics.py
Выход: data/robot_dynamics.json
"""
import json
import math
import os

import numpy
from scipy.spatial import cKDTree

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAVITY = 9.81

# ---------------------------------------------------------------- источники

SOURCES = {
    'deLeva1996': "de Leva P. Adjustments to Zatsiorsky-Seluyanov's segment inertia parameters. "
                  'J Biomech 1996;29(9):1223-30',
    'Schache2011': 'Schache AG, Blanch PD, Dorn TW, Brown NAT, Rosemond D, Pandy MG. Effect of running speed on '
                   'lower limb joint kinetics. Med Sci Sports Exerc 2011;43(7):1260-71 (8 бегунов, 73,0 кг, 176 см)',
    'McHugh2024': 'McHugh MP, Cohen JA, Orishimo KF, Kremenic IJ. Effect of countermovement depth on the '
                  'neuromechanics of a vertical jump. Transl Sports Med 2024:7113900 (10 мужчин, 83,5 кг)',
    'Koivunen2026': 'Koivunen K, Laakkonen EK, Ahtiainen JP, Walker S. Effect of age and sex on lower extremity '
                    'power production capacity throughout the lifespan based on 30 217 Finnish participant data. '
                    'Scand J Med Sci Sports 2026;36(6):e70322',
    'Wang2003': 'Wang MY, Flanagan S, Song JE, Greendale GA, Salem GJ. Lower-extremity biomechanics during '
                'forward and lateral stepping activities in older adults. Clin Biomech 2003;18(3):214-21 '
                '(ступенька 21 см, 70-85 лет)',
    'HighJump2024': 'прыгуны в высоту мирового уровня, чемпионат мира в помещении 2018 (PMC10876886): '
                    'центр масс при отрыве 1,35 м при росте 1,94 м, время отталкивания 0,169 с, '
                    'вершина центра масс над планкой ~0,06-0,08 м',
    'Furusawa1927': 'модель разгона v(t) = vmax(1 - exp(-t/tau)) (Furusawa, Hill, Parkinson 1927; Samozino 2016)',
    'Rajagopal2016': 'Rajagopal A, Dembia CL, DeMers MS, Delp DD, Hicks JL, Delp SL. Full-body musculoskeletal '
                     'model for muscle-driven simulation of human gait. IEEE Trans Biomed Eng 2016 '
                     '(файл Rajagopal2016.osim, github.com/opensim-org/opensim-models)',
    'Seth2019': 'Seth A, Dong M, Matias R, Delp S. Muscle contributions to upper-extremity movement and work from '
                'a musculoskeletal model of the human shoulder. Front Neurorobot 2019;13:90, таблица 1',
    'Holzbaur2005': 'Holzbaur KRS, Murray WM, Delp SL. A model of the upper extremity for simulating '
                    'musculoskeletal surgery and analyzing neuromuscular control. Ann Biomed Eng 2005;33(6):829-40 '
                    '(значения из arm26.osim, github.com/opensim-org/opensim-models)',
}

# Schache 2011, таблица 1: пики, Н·м/кг и Вт/кг при 3,50; 5,02; 6,97; 8,95 м/с
SCHACHE_SPEEDS = [3.50, 5.02, 6.97, 8.95]
SCHACHE_TORQUE = {
    ('hip_pitch', 'extension', 'начало опоры'): [2.02, 2.95, 3.18, 4.09],
    ('hip_pitch', 'extension', 'конец переноса'): [0.91, 1.41, 2.45, 4.18],
    ('hip_pitch', 'flexion', 'начало переноса'): [1.09, 1.69, 2.59, 4.30],
    ('hip_roll', 'abduction', 'опора'): [2.00, 2.42, 3.10, 3.29],
    ('hip_yaw', 'internal', 'опора'): [0.49, 0.56, 0.70, 0.99],
    ('knee_pitch', 'extension', 'середина опоры'): [3.12, 3.52, 3.59, 3.55],
    ('knee_pitch', 'flexion', 'конец переноса'): [0.53, 0.71, 1.08, 1.76],
    ('ankle_pitch', 'plantarflexion', 'середина опоры'): [2.94, 3.55, 3.77, 4.00],
    ('ankle_roll', 'inversion', 'опора'): [0.24, 0.31, 0.61, 0.63],
}
# пики мощности, Вт/кг (знак: + выработка, − поглощение) в той же фазе, что и пик момента
SCHACHE_POWER = {
    ('hip_pitch', 'extension', 'конец переноса'): [3.40, 7.46, 17.41, 41.06],
    ('hip_pitch', 'flexion', 'начало переноса'): [3.80, 7.55, 15.16, 29.01],
    ('knee_pitch', 'extension', 'середина опоры'): [7.72, 11.04, 13.03, 15.91],
    ('knee_pitch', 'flexion', 'конец переноса'): [-4.61, -8.50, -18.30, -37.15],
    ('ankle_pitch', 'plantarflexion', 'середина опоры'): [16.09, 27.25, 37.10, 46.98],
}
# McHugh 2024: прыжок с места 0,378 м, пиковые моменты разгибателей (Н·м/кг) и мощности (Вт/кг)
MCHUGH = {'height': 0.378, 'depth': 0.467, 'peakForceBW': 2.25,
          'torque': {'hip_pitch': 3.80, 'knee_pitch': 3.44, 'ankle_pitch': 2.39},
          'power': {'hip_pitch': 11.2, 'knee_pitch': 24.2}}
# Wang 2003: подъём на ступеньку 21 см, пиковые моменты (Н·м/кг), наибольшие из шага вперёд / вбок
WANG = {'hip_pitch': 1.17, 'knee_pitch': 0.91, 'ankle_pitch': 0.83, 'hip_roll': 0.75}
# цели
TARGET_100M = 12.0
TARGET_STANDING_JUMP = 0.35		# средний прыжок вверх с места у мужчин 21-30 лет, руки на поясе (Koivunen 2026)
TARGET_HIGH_JUMP = 1.20

# ---------------------------------------------------------------- мышцы

# мышца в слое BodyParts3D -> максимальная изометрическая сила, Н (части одной мышцы в модели сложены)
LEG_MUSCLES = {	# Rajagopal 2016
    'left_gluteus_maximus': 983.8 + 1406.0 + 947.8,
    'left_gluteus_medius': 1093.5 + 765.1 + 871.2,
    'left_gluteus_minimus': 374.0 + 394.8 + 446.8,
    'left_iliacus': 1021.1,
    'left_psoas_major': 1426.8,
    'left_rectus_femoris': 2191.7,
    'left_vastus_lateralis': 5148.8,
    'left_vastus_medialis': 2747.8,
    'left_vastus_intermedius': 1697.4,
    'left_semimembranosus': 2201.0,
    'left_semitendinosus': 591.3,
    'long_head_of_left_biceps_femoris': 1313.2,
    'short_head_of_left_biceps_femoris': 557.1,
    'left_adductor_magnus': 597.3 * 4,
    'left_adductor_longus': 916.8,
    'left_adductor_brevis': 625.8,
    'left_gracilis': 281.3,
    'left_sartorius': 249.4,
    'left_tensor_fasciae_latae': 411.2,
    'left_piriformis': 1029.8,
    'medial_head_of_left_gastrocnemius': 3115.5,
    'lateral_head_of_left_gastrocnemius': 1575.1,
    'left_soleus': 6194.8,
    'left_tibialis_anterior': 1227.5,
    'left_tibialis_posterior': 1730.2,
    'left_fibularis_longus': 1115.4,
    'left_fibularis_brevis': 521.2,
    'left_extensor_digitorum_longus': 603.5,
    'left_extensor_hallucis_longus': 285.9,
    'left_flexor_digitorum_longus': 423.2,
    'left_flexor_hallucis_longus': 907.8,
}
SHOULDER_MUSCLES = {	# Seth 2019
    'clavicular_part_of_left_deltoid': 707.7,
    'acromial_part_of_left_deltoid': 2597.8,
    'spinal_part_of_left_deltoid': 1324.4,
    'clavicular_part_of_left_pectoralis_major': 408.8,
    'sternocostal_part_of_left_pectoralis_major': 683.2,
    'abdominal_part_of_left_pectoralis_major': 571.2,
    'left_teres_major': 851.2,
    'left_coracobrachialis': 648.2,
    'left_supraspinatus': 543.2 + 326.2,
    'left_infraspinatus_muscle': 967.4 + 1037.4,
    'left_subscapularis': 540.4 + 609.0 + 854.0,
    'left_teres_minor': 695.8,
    'left_latissimus_dorsi': 201.6 + 315.0 + 270.2,	# три части в модели Seth; сетка — BodyParts3D 3.0
}
ELBOW_MUSCLES = {	# arm26 / Holzbaur 2005; через плечевой сустав проходят длинная головка трёхглавой и двуглавая
    'long_head_of_left_biceps_brachii': 624.3,
    'short_head_of_left_biceps_brachii': 435.6,
    'left_brachialis': 987.3,
    'long_head_of_left_triceps_brachii': 798.5,
    'lateral_head_of_left_triceps_brachii': 624.3,
    'medial_head_of_left_triceps_brachii': 624.3,
}
MUSCLE_SOURCE = {**{key: 'Rajagopal2016' for key in LEG_MUSCLES}, **{key: 'Seth2019' for key in SHOULDER_MUSCLES},
                 **{key: 'Holzbaur2005' for key in ELBOW_MUSCLES}}
QUADRICEPS = ['left_rectus_femoris', 'left_vastus_lateralis', 'left_vastus_medialis', 'left_vastus_intermedius']
TRICEPS_SURAE = ['left_soleus', 'medial_head_of_left_gastrocnemius', 'lateral_head_of_left_gastrocnemius']

LUMBAR = ['first_lumbar_vertebra', 'second_lumbar_vertebra', 'third_lumbar_vertebra', 'fourth_lumbar_vertebra',
          'fifth_lumbar_vertebra', 'twelfth_thoracic_vertebra']
LOWER_BACK = ['seventh_thoracic_vertebra', 'eighth_thoracic_vertebra', 'ninth_thoracic_vertebra',
              'tenth_thoracic_vertebra', 'eleventh_thoracic_vertebra'] + LUMBAR + ['left_hip_bone']
FOOT_GROUPS = ('ossa tarsi', 'ossa metatarsi', 'ossa digitorum pedis', 'ossa sesamoidea pedis')

# суставы схемы: кость с центром сустава и мышцы, которые могут через него проходить
JOINTS = {
    'hip': {'center': 'left_femur', 'muscles': LEG_MUSCLES},
    'knee': {'center': 'left_tibia', 'muscles': LEG_MUSCLES},
    'ankle': {'center': 'left_talus', 'muscles': LEG_MUSCLES},	# через какой сустав идёт мышца — по её пути (PATHS)
    'shoulder': {'center': 'left_humerus', 'muscles': {**SHOULDER_MUSCLES, **ELBOW_MUSCLES}},
    'elbow': {'center': 'left_ulna', 'muscles': ELBOW_MUSCLES},
}
# ось степени свободы схемы (левая сторона, оси skeleton26), положительное направление — как в
# data/robot_minimal.json: сгибание, отведение, поворот внутрь, тыльное сгибание, инверсия
AXES = {
    'hip_pitch': ('hip', [-1, 0, 0]), 'hip_roll': ('hip', [0, 0, 1]), 'hip_yaw': ('hip', [0, -1, 0]),
    'knee_pitch': ('knee', [1, 0, 0]), 'ankle_pitch': ('ankle', [-1, 0, 0]), 'ankle_roll': ('ankle', [0, 0, -1]),
    'shoulder_pitch': ('shoulder', [-1, 0, 0]), 'shoulder_roll': ('shoulder', [0, 0, 1]),
    'elbow_pitch': ('elbow', [-1, 0, 0]),
}
DIRECTION_SIGN = {'extension': -1, 'flexion': 1, 'abduction': 1, 'internal': 1, 'plantarflexion': -1,
                  'dorsiflexion': 1, 'inversion': 1}
# поза, при которой берутся плечи мышц (угол степени свободы, градусы; допущение — типичная поза пика;
# у руки — поза задачи: груз на руке, вытянутой вперёд или в сторону, — 90°, конец маха вперёд — 60°)
POSTURE = {
    ('hip_pitch', 'extension'): 30, ('hip_pitch', 'flexion'): -10, ('knee_pitch', 'extension'): 40,
    ('knee_pitch', 'flexion'): 30, ('ankle_pitch', 'plantarflexion'): 15, ('hip_roll', 'abduction'): 0,
    ('hip_yaw', 'internal'): 0, ('ankle_roll', 'inversion'): 0, ('shoulder_pitch', 'flexion'): 90,
    ('shoulder_pitch', 'extension'): 60, ('shoulder_roll', 'abduction'): 90, ('elbow_pitch', 'flexion'): 90,
    ('elbow_pitch', 'extension'): 90,
}
# Где силы мышц не считаются — только момент: веерные мышцы (средняя и малая ягодичные) одной линией
# не описать — передние пучки поворачивают бедро внутрь, задние — наружу; инверсию у робота даёт ось
# вдоль стопы, а не косая ось подтаранного сустава
SINGLE_LINE_UNRELIABLE = {'hip_yaw', 'ankle_roll'}
PATELLA_SHARE = 0.7		# надколенник поворачивается на 0,7 угла сгибания колена (skeleton26, этап 3)


def load():
    scheme = json.load(open(os.path.join(REPO, 'data', 'robot_minimal.json')))
    skeleton = json.load(open(os.path.join(REPO, 'data', 'skeleton.json')))
    binary = open(os.path.join(REPO, skeleton['meshFile']), 'rb').read()
    bones = {bone['id']: bone for bone in skeleton['bones']}
    soft = json.load(open(os.path.join(REPO, 'data', 'soft.json')))
    soft_binary = open(os.path.join(REPO, soft['meshFile']), 'rb').read()
    structures = {item['id']: item for item in soft['structures']}

    def bone_points(bone_id):
        bone = bones[bone_id]
        local = numpy.vstack([numpy.frombuffer(binary, '<i2', part['vertexCount'] * 3, part['vertexOffset']).reshape(-1, 3)
                              for part in bone['mesh']]) * skeleton['meshUnit']
        return local + numpy.array(bone['pivot'])

    def muscle_points(muscle_id):
        item = structures[muscle_id]
        mesh = item['mesh']
        local = numpy.frombuffer(soft_binary, '<i2', mesh['vertexCount'] * 3, mesh['vertexOffset']).reshape(-1, 3)
        return local * soft['unit'] + numpy.array(item['center'])
    return scheme, skeleton, bones, bone_points, muscle_points


# ---------------------------------------------------------------- требования

def sprint_speed():
    """Наибольшая скорость, нужная для 100 м за 12 с, по модели разгона v = vmax(1 - exp(-t/tau)):
    x(t) = vmax (t - tau (1 - exp(-t/tau))). Без торможения к финишу; время реакции 0 или 0,15 с."""
    cases = []
    for tau in (0.8, 1.0, 1.3):
        for reaction in (0.0, 0.15):
            run = TARGET_100M - reaction
            vmax = 100.0 / (run - tau * (1 - math.exp(-run / tau)))
            cases.append({'tau': tau, 'reaction': reaction, 'vmax': vmax, 'startAcceleration': vmax / tau})
    speeds = [case['vmax'] for case in cases]
    return {'cases': cases, 'vmaxRange': [min(speeds), max(speeds)]}


def extrapolate(values, speed):
    """Продолжение по двум последним скоростям Schache (6,97 и 8,95 м/с)."""
    slope = (values[3] - values[2]) / (SCHACHE_SPEEDS[3] - SCHACHE_SPEEDS[2])
    return values[3] + slope * (speed - SCHACHE_SPEEDS[3])


def standing_jump_check():
    """Проверка по импульсу: пиковая сила при полуволне синуса ускорения центра масс."""
    speed = math.sqrt(2 * GRAVITY * MCHUGH['height'])
    mean_net = speed ** 2 / (2 * MCHUGH['depth']) / GRAVITY
    return {'takeoffSpeed': speed, 'meanForceBW': 1 + mean_net, 'peakForceBW': 1 + math.pi / 2 * mean_net,
            'measuredPeakForceBW': MCHUGH['peakForceBW'],
            'targetTakeoffSpeed': math.sqrt(2 * GRAVITY * TARGET_STANDING_JUMP)}


def high_jump(height):
    """Прыжок в высоту: центр масс при отрыве — та же доля роста, что у прыгунов мирового уровня
    (1,35 / 1,94); вершина центра масс над планкой — от 0,05 (фосбери, как у мастеров) до 0,20 м
    (перешагивание, допущение). Отталкивание 0,169 с (мастера), вертикальная скорость к постановке ноги 0."""
    takeoff_height = 1.35 / 1.94 * height
    cases = []
    for margin in (0.05, 0.10, 0.20):
        rise = TARGET_HIGH_JUMP + margin - takeoff_height
        speed = math.sqrt(2 * GRAVITY * rise)
        mean = 1 + speed / 0.169 / GRAVITY
        cases.append({'margin': margin, 'rise': rise, 'takeoffSpeed': speed, 'meanForceBW': mean,
                      'peakForceBW': 1 + math.pi / 2 * (mean - 1)})
    return {'takeoffHeight': takeoff_height, 'cases': cases}


def arm_bodies(scheme):
    bodies = scheme['dynamics']['bodies']
    geometry = scheme['geometry']
    shoulder = numpy.array(geometry['shoulder'])
    upper = bodies['upper_arm']
    lower = bodies['forearm_hand']
    return {'upperMass': upper['mass'], 'upperCom': shoulder[1] - upper['com'][1], 'upperInertia': upper['inertia'][0][0],
            'lowerMass': lower['mass'], 'lowerCom': shoulder[1] - geometry['upperArm'] - lower['com'][1],
            'lowerInertia': lower['inertia'][0][0], 'upperLength': geometry['upperArm'],
            'forearm': geometry['forearm'], 'hand': geometry['hand']}


def arm_swing(scheme, amplitude=50.0, middle=10.0, frequency=2.2, elbow=90.0):
    """Мах рукой при беге: плечо — синусоида middle ± amplitude градусов с частотой шага одной ноги
    frequency (допущения: шаг ~2,1 м при ~9,3 м/с), локоть держится согнутым на elbow градусов.
    Плоская обратная динамика двух звеньев; моменты сгибания положительны."""
    arm = arm_bodies(scheme)
    time = numpy.linspace(0.0, 1.0 / frequency, 2001)
    step = time[1] - time[0]
    angle = numpy.radians(middle + amplitude * numpy.sin(2 * math.pi * frequency * time))	# сгибание плеча
    # плоскость (z вперёд, y вверх); при сгибании на angle рука уходит вниз-вперёд
    upper_dir = numpy.stack([numpy.sin(angle), -numpy.cos(angle)], axis=-1)
    lower_angle = angle + math.radians(elbow)
    lower_dir = numpy.stack([numpy.sin(lower_angle), -numpy.cos(lower_angle)], axis=-1)
    elbow_point = arm['upperLength'] * upper_dir
    upper_com = arm['upperCom'] * upper_dir
    lower_com = elbow_point + arm['lowerCom'] * lower_dir

    def second(values):
        return numpy.gradient(numpy.gradient(values, step, axis=0), step, axis=0)

    def cross(vector, force):
        # момент в плоскости (z, y); + — поворот от z к y, то есть сгибание (рука вниз -> вперёд)
        return vector[..., 0] * force[..., 1] - vector[..., 1] * force[..., 0]
    gravity = numpy.array([0.0, -GRAVITY])
    # предплечье с кистью: сила в локте (от плеча на предплечье) и момент в локте
    force_elbow = arm['lowerMass'] * (second(lower_com) - gravity)
    moment_elbow = arm['lowerInertia'] * second(lower_angle) - cross(elbow_point - lower_com, force_elbow)
    # плечо: сила и момент в плечевом суставе (от корпуса на плечо)
    force_shoulder = arm['upperMass'] * (second(upper_com) - gravity) + force_elbow
    moment_shoulder = (arm['upperInertia'] * second(angle) + moment_elbow - cross(-upper_com, force_shoulder)
                       + cross(elbow_point - upper_com, force_elbow))
    inner = slice(5, -5)
    velocity = numpy.gradient(angle, step)
    power = moment_shoulder * velocity
    return {'amplitudeDeg': amplitude, 'middleDeg': middle, 'frequencyHz': frequency, 'elbowDeg': elbow,
            'shoulderFlexionNm': float(moment_shoulder[inner].max()),
            'shoulderExtensionNm': float(-moment_shoulder[inner].min()),
            'shoulderVelocityRadS': float(numpy.abs(velocity).max()),
            'shoulderPowerW': float(numpy.abs(power[inner]).max()),
            'elbowFlexionNm': float(moment_elbow[inner].max()), 'elbowExtensionNm': float(-moment_elbow[inner].min())}


def hand_loads(scheme, carried=10.0, held=5.0):
    """Груз в кисти: carried кг при локте 90° и вертикальном плече; held кг на прямой руке, поднятой
    вперёд до горизонтали. Хват — посередине между лучезапястным и кончиком пальцев (допущения)."""
    arm = arm_bodies(scheme)
    grip_from_elbow = arm['forearm'] + arm['hand'] / 2
    elbow = (carried * grip_from_elbow + arm['lowerMass'] * arm['lowerCom']) * GRAVITY
    reach = arm['upperLength'] + grip_from_elbow
    shoulder = (held * reach + arm['upperMass'] * arm['upperCom'] +
                arm['lowerMass'] * (arm['upperLength'] + arm['lowerCom'])) * GRAVITY
    return {'carriedKg': carried, 'heldKg': held, 'elbowFlexionNm': elbow, 'shoulderFlexionNm': shoulder,
            'gripFromElbowM': grip_from_elbow, 'reachM': reach}


def requirements(scheme, height):
    mass = scheme['dynamics']['bodyMass']
    speeds = sprint_speed()
    target_speed = sum(speeds['vmaxRange']) / 2
    rows = []
    for (joint, direction, phase), values in SCHACHE_TORQUE.items():
        row = {'joint': joint, 'direction': direction, 'task': f'бег, {phase}', 'source': 'Schache2011',
               'measuredNm': values[3] * mass, 'measuredAtSpeed': SCHACHE_SPEEDS[3],
               'peakAnySpeedNm': max(values) * mass,
               'estimateNm': max(max(values), extrapolate(values, target_speed)) * mass,
               'estimateAtSpeed': target_speed}
        power = SCHACHE_POWER.get((joint, direction, phase))
        if power:
            row['powerW'] = abs(power[3]) * mass
            row['powerEstimateW'] = max(abs(power[3]), abs(extrapolate(power, target_speed))) * mass
            row['powerKind'] = 'выработка' if power[3] > 0 else 'поглощение'
            row['velocityLowerBoundRadS'] = abs(power[3]) / values[3]	# ω ≥ P/τ при пиковых значениях
        rows.append(row)
    for joint, value in MCHUGH['torque'].items():
        direction = 'plantarflexion' if joint == 'ankle_pitch' else 'extension'
        row = {'joint': joint, 'direction': direction, 'task': 'прыжок вверх с места', 'source': 'McHugh2024',
               'measuredNm': value * mass, 'estimateNm': value * mass}
        if joint in MCHUGH['power']:
            row['powerW'] = MCHUGH['power'][joint] * mass
            row['velocityLowerBoundRadS'] = MCHUGH['power'][joint] / value
        rows.append(row)
    for joint, value in WANG.items():
        direction = {'hip_roll': 'abduction', 'ankle_pitch': 'plantarflexion'}.get(joint, 'extension')
        rows.append({'joint': joint, 'direction': direction, 'task': 'подъём на ступеньку 21 см', 'source': 'Wang2003',
                     'measuredNm': value * mass, 'estimateNm': value * mass})
    swing = arm_swing(scheme)
    for direction, field in (('flexion', 'shoulderFlexionNm'), ('extension', 'shoulderExtensionNm')):
        rows.append({'joint': 'shoulder_pitch', 'direction': direction, 'task': 'мах руками при беге', 'source': 'расчёт',
                     'estimateNm': swing[field], 'velocityRadS': swing['shoulderVelocityRadS'],
                     'powerW': swing['shoulderPowerW']})
    rows.append({'joint': 'elbow_pitch', 'direction': 'flexion', 'task': 'мах руками при беге', 'source': 'расчёт',
                 'estimateNm': swing['elbowFlexionNm']})
    rows.append({'joint': 'elbow_pitch', 'direction': 'extension', 'task': 'мах руками при беге', 'source': 'расчёт',
                 'estimateNm': swing['elbowExtensionNm']})
    loads = hand_loads(scheme)
    rows.append({'joint': 'elbow_pitch', 'direction': 'flexion', 'task': f'{loads["carriedKg"]:.0f} кг в кисти, локоть 90°',
                 'source': 'расчёт', 'estimateNm': loads['elbowFlexionNm']})
    rows.append({'joint': 'shoulder_pitch', 'direction': 'flexion',
                 'task': f'{loads["heldKg"]:.0f} кг на прямой руке вперёд', 'source': 'расчёт',
                 'estimateNm': loads['shoulderFlexionNm']})
    rows.append({'joint': 'shoulder_roll', 'direction': 'abduction',
                 'task': f'{loads["heldKg"]:.0f} кг на прямой руке в сторону', 'source': 'расчёт',
                 'estimateNm': loads['shoulderFlexionNm']})
    return rows, {'sprint': speeds, 'standingJump': standing_jump_check(), 'highJump': high_jump(height),
                  'armSwing': swing, 'handLoads': loads}


def summary(rows):
    """Наибольшее требование по каждому суставу и направлению; скорость и мощность — наибольшие из всех."""
    table = {}
    for row in rows:
        key = (row['joint'], row['direction'])
        if key not in table or row['estimateNm'] > table[key]['estimateNm']:
            keep = {field: table[key][field] for field in ('speedRadS', 'peakPowerW') if key in table and field in table[key]}
            table[key] = dict(row, **keep)
        for field in ('velocityLowerBoundRadS', 'velocityRadS'):
            if field in row:
                table[key]['speedRadS'] = max(table[key].get('speedRadS', 0.0), row[field])
        for field in ('powerEstimateW', 'powerW'):
            if field in row:
                table[key]['peakPowerW'] = max(table[key].get('peakPowerW', 0.0), row[field])
    return table


# ---------------------------------------------------------------- мышцы

def rotate(points, center, axis, degrees):
    """Поворот точек вокруг оси через center (формула Родрига)."""
    axis = numpy.array(axis, dtype=float)
    axis /= numpy.linalg.norm(axis)
    angle = math.radians(degrees)
    vectors = points - center
    rotated = (vectors * math.cos(angle) + numpy.cross(axis, vectors) * math.sin(angle) +
               numpy.outer(vectors @ axis, axis) * (1 - math.cos(angle)))
    return rotated + center


# путь мышцы: кости начала, промежуточные точки (ориентиры) и кости прикрепления
HIP_BONE = ['left_hip_bone']
PATHS = {
    'left_gluteus_maximus': (['left_hip_bone', 'sacrum', 'coccyx'], [], ['left_femur:below_trochanter']),
    'left_gluteus_medius': (HIP_BONE, [], ['left_femur']),
    'left_gluteus_minimus': (HIP_BONE, [], ['left_femur']),
    'left_iliacus': (HIP_BONE, ['iliopubic'], ['left_femur']),
    'left_psoas_major': (LUMBAR, ['iliopubic'], ['left_femur']),
    'left_rectus_femoris': (['aiis'], ['patella_apex'], ['tibial_tuberosity']),
    'left_vastus_lateralis': (['left_femur'], ['patella_apex'], ['tibial_tuberosity']),
    'left_vastus_medialis': (['left_femur'], ['patella_apex'], ['tibial_tuberosity']),
    'left_vastus_intermedius': (['left_femur'], ['patella_apex'], ['tibial_tuberosity']),
    'left_semimembranosus': (HIP_BONE, [], ['left_tibia']),
    'left_semitendinosus': (HIP_BONE, [], ['left_tibia']),
    'long_head_of_left_biceps_femoris': (HIP_BONE, [], ['left_fibula']),
    'short_head_of_left_biceps_femoris': (['left_femur'], [], ['left_fibula']),
    'left_adductor_magnus': (HIP_BONE, [], ['left_femur']),
    'left_adductor_longus': (HIP_BONE, [], ['left_femur']),
    'left_adductor_brevis': (HIP_BONE, [], ['left_femur']),
    'left_gracilis': (HIP_BONE, [], ['left_tibia']),
    'left_sartorius': (['asis'], [], ['left_tibia']),
    'left_tensor_fasciae_latae': (['asis'], [], ['left_femur']),
    'left_piriformis': (['sacrum'], [], ['left_femur']),
    'medial_head_of_left_gastrocnemius': (['left_femur'], ['belly_low'], ['calcaneal_tuber']),
    'lateral_head_of_left_gastrocnemius': (['left_femur'], ['belly_low'], ['calcaneal_tuber']),
    'left_soleus': (['left_tibia', 'left_fibula'], ['belly_low'], ['calcaneal_tuber']),
    'left_tibialis_anterior': (['left_tibia'], ['anterior_ankle'], ['left_medial_cuneiform_bone', 'left_first_metatarsal_bone']),
    'left_extensor_digitorum_longus': (['left_tibia', 'left_fibula'], ['anterior_ankle'], ['left_third_metatarsal_bone']),
    'left_extensor_hallucis_longus': (['left_fibula'], ['anterior_ankle'], ['left_first_metatarsal_bone']),
    'left_tibialis_posterior': (['left_tibia', 'left_fibula'], ['medial_malleolus'], ['navicular_bone_of_left_foot']),
    'left_flexor_digitorum_longus': (['left_tibia'], ['medial_malleolus'], ['left_third_metatarsal_bone']),
    'left_flexor_hallucis_longus': (['left_fibula'], ['medial_malleolus'], ['left_first_metatarsal_bone']),
    'left_fibularis_longus': (['left_fibula'], ['lateral_malleolus'], ['left_cuboid_bone']),
    'left_fibularis_brevis': (['left_fibula'], ['lateral_malleolus'], ['left_fifth_metatarsal_bone']),
    'clavicular_part_of_left_deltoid': (['left_clavicle'], [], ['left_humerus:shaft']),
    'acromial_part_of_left_deltoid': (['left_scapula'], [], ['left_humerus:shaft']),
    'spinal_part_of_left_deltoid': (['left_scapula'], [], ['left_humerus:shaft']),
    'clavicular_part_of_left_pectoralis_major': (['left_clavicle'], [], ['left_humerus:shaft']),
    'sternocostal_part_of_left_pectoralis_major': (['manubrium', 'body_of_sternum'], [], ['left_humerus:shaft']),
    'abdominal_part_of_left_pectoralis_major': (['body_of_sternum', 'left_fifth_rib', 'left_sixth_rib'], [], ['left_humerus:shaft']),
    'left_teres_major': (['left_scapula'], [], ['left_humerus:shaft']),
    'left_coracobrachialis': (['coracoid'], [], ['left_humerus:shaft']),
    'left_supraspinatus': (['left_scapula'], [], ['left_humerus:tubercles']),
    'left_infraspinatus_muscle': (['left_scapula'], [], ['left_humerus:tubercles']),
    'left_subscapularis': (['left_scapula'], [], ['left_humerus:tubercles']),
    'left_teres_minor': (['left_scapula'], [], ['left_humerus:tubercles']),
    # широчайшая: от остистых отростков T7–L5 и подвздошного гребня, через нижний угол лопатки (мышца
    # лежит на нём) к гребню малого бугорка плечевой кости
    'left_latissimus_dorsi': (LOWER_BACK, ['belly_scapula'], ['left_humerus']),
    'long_head_of_left_biceps_brachii': (['left_scapula'], [], ['radial_tuberosity']),
    'short_head_of_left_biceps_brachii': (['coracoid'], [], ['radial_tuberosity']),
    'left_brachialis': (['left_humerus'], [], ['left_ulna:proximal']),
    'long_head_of_left_triceps_brachii': (['left_scapula'], [], ['left_ulna:proximal']),
    'lateral_head_of_left_triceps_brachii': (['left_humerus'], [], ['left_ulna:proximal']),
    'medial_head_of_left_triceps_brachii': (['left_humerus'], [], ['left_ulna:proximal']),
}
# к какому звену относится ориентир
LANDMARK_BONE = {'iliopubic': 'left_hip_bone', 'aiis': 'left_hip_bone', 'asis': 'left_hip_bone', 'coracoid': 'left_scapula',
                 'radial_tuberosity': 'left_radius',
                 'patella_apex': 'left_patella', 'tibial_tuberosity': 'left_tibia',
                 'calcaneal_tuber': 'left_calcaneus', 'belly_low': 'left_tibia', 'anterior_ankle': 'left_tibia',
                 'medial_malleolus': 'left_tibia', 'lateral_malleolus': 'left_fibula'}
# огибание у руки: сфера головки плечевой кости и цилиндр по оси локтя (обе — на плечевой кости),
# как поверхности огибания в моделях OpenSim; какие мышцы их огибают — как в arm26 (Holzbaur 2005)
# сторона огибания цилиндра у локтя — направление в осях плечевой кости (левая: X наружу, Y вверх,
# Z вперёд), как квадрант в OpenSim: трёхглавая — сзади, плечевая — спереди. Головку плечевой кости
# мышцы огибают кратчайшим путём, если отрезок её задевает (направление для неё не используется)
WRAPS = {
    'clavicular_part_of_left_deltoid': [('humeral_head', (1, 0, 1))],
    'acromial_part_of_left_deltoid': [('humeral_head', (1, 0, 0))],
    'spinal_part_of_left_deltoid': [('humeral_head', (1, 0, -1))],
    'left_supraspinatus': [('humeral_head', (0, 1, 0))],
    'left_infraspinatus_muscle': [('humeral_head', (0, 0, -1))],
    'left_teres_minor': [('humeral_head', (0, 0, -1))],
    'left_subscapularis': [('humeral_head', (0, 0, 1))],
    'long_head_of_left_biceps_brachii': [('humeral_head', (0, 0, 1))],
    'long_head_of_left_triceps_brachii': [('elbow', (0, 0, -1))],
    'lateral_head_of_left_triceps_brachii': [('elbow', (0, 0, -1))],
    'medial_head_of_left_triceps_brachii': [('elbow', (0, 0, -1))],
    'left_brachialis': [('elbow', (0, 0, 1))],
}
ARM_DOFS = {'shoulder_pitch', 'shoulder_roll', 'elbow_pitch'}


def circle_wrap(first, second, radius, side=None, force=True):
    """Путь между точками first и second (на плоскости, центр окружности — начало координат) в обход
    окружности radius: касательные и дуга. side — направление (на плоскости), с которой стороны
    огибать, как квадрант в OpenSim: если отрезок проходит по этой стороне, не задевая окружность,
    путь прямой; если задевает окружность или проходит по другой стороне — огибание с этой стороны.
    Без side — кратчайший обход, только если отрезок задевает окружность. force=False — огибание только
    если отрезок задевает окружность (side выбирает, с какой стороны). None — путь прямой."""
    first_distance, second_distance = numpy.linalg.norm(first), numpy.linalg.norm(second)
    if first_distance <= radius or second_distance <= radius:
        return None
    straight = second - first
    along = numpy.clip(-(first @ straight) / (straight @ straight), 0.0, 1.0)
    closest = first + along * straight
    touches = numpy.linalg.norm(closest) < radius
    if side is None or not force:
        if not touches:
            return None
    elif not touches and closest @ side >= 0:
        return None
    first_angle = math.atan2(first[1], first[0])
    second_angle = math.atan2(second[1], second[0])
    first_half = math.acos(radius / first_distance)
    second_half = math.acos(radius / second_distance)
    tangents = math.sqrt(first_distance ** 2 - radius ** 2) + math.sqrt(second_distance ** 2 - radius ** 2)
    candidates = []
    # против часовой стрелки и по часовой: точки касания и середина дуги
    arc = (second_angle - second_half - (first_angle + first_half)) % (2 * math.pi)
    candidates.append((tangents + radius * arc, first_angle + first_half + arc / 2))
    arc = (first_angle - first_half - (second_angle + second_half)) % (2 * math.pi)
    candidates.append((tangents + radius * arc, first_angle - first_half - arc / 2))
    if side is None:
        return min(candidates)[0]
    for length, middle in candidates:
        if math.cos(middle) * side[0] + math.sin(middle) * side[1] > 0:
            return length
    return min(candidates)[0]


def sphere_length(start, end, center, radius, side=None):
    """Длина пути от start до end в обход сферы (путь лежит в плоскости через центр и обе точки); огибание —
    только если отрезок задевает сферу, side выбирает сторону."""
    first, second = start - center, end - center
    base = first / numpy.linalg.norm(first)
    rest = second - base * (second @ base)
    if numpy.linalg.norm(rest) < 1e-12:
        return float(numpy.linalg.norm(end - start))
    other = rest / numpy.linalg.norm(rest)
    planar_side = None if side is None else numpy.array([side @ base, side @ other])
    if planar_side is not None and numpy.linalg.norm(planar_side) < 1e-6:
        planar_side = None
    wrapped = circle_wrap(numpy.array([first @ base, first @ other]), numpy.array([second @ base, second @ other]),
                          radius, planar_side, force=False)
    return float(numpy.linalg.norm(end - start)) if wrapped is None else wrapped


def cylinder_length(start, end, center, axis, radius, side=None):
    """Длина пути в обход бесконечного цилиндра: на развёртке — прямая (касательные и винтовая дуга)."""
    axis = numpy.array(axis, dtype=float) / numpy.linalg.norm(axis)
    helper = numpy.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else numpy.array([0.0, 1.0, 0.0])
    base = numpy.cross(axis, helper)
    base /= numpy.linalg.norm(base)
    other = numpy.cross(axis, base)
    first, second = start - center, end - center
    planar_side = None if side is None else numpy.array([side @ base, side @ other])
    planar = circle_wrap(numpy.array([first @ base, first @ other]), numpy.array([second @ base, second @ other]),
                         radius, planar_side)
    if planar is None:
        return float(numpy.linalg.norm(end - start))
    return math.sqrt(planar ** 2 + float((second - first) @ axis) ** 2)


class MuscleGeometry:
    """Пути мышц по местам крепления в skeleton26 и их плечи относительно осей схемы.

    Начало и прикрепление — центры участков сетки мышцы (слой BodyParts3D) у названных костей;
    где сухожилие огибает кость — промежуточные точки по костным ориентирам. Мышца действует на сустав
    отрезком пути, который переходит с одного звена на другое; сила приложена к точке этого отрезка
    на дистальном звене и направлена вдоль отрезка.
    """

    NEAR = 0.010		# участок крепления — вершины мышцы не дальше 10 мм от кости

    def __init__(self):
        self.scheme, self.skeleton, self.bones, self.bone_points, self.muscle_points = load()
        self.pivot = {key: numpy.array(bone['pivot']) for key, bone in self.bones.items()}
        foot = {key for key, bone in self.bones.items() if bone['side'] == 'left' and bone['group'] in FOOT_GROUPS}
        foot.add('left_talus')
        shank = {'left_tibia', 'left_fibula'}
        # дистальные звенья каждого сустава схемы (всё остальное — проксимальная сторона)
        self.distal = {
            'hip': {'left_femur', 'left_patella'} | shank | foot,
            'knee': shank | foot,
            'ankle': foot,
            'shoulder': {'left_humerus', 'left_ulna', 'left_radius'},
            'elbow': {'left_ulna', 'left_radius'},
        }
        self.trees = {}
        self.landmarks = self.find_landmarks()
        self.wraps = self.find_wraps()

    def find_wraps(self):
        """Сфера головки плечевой кости: центр — центр плечевого сустава, радиус — 90-й процентиль
        расстояния вершин плечевой кости в 4 см от центра (головка и бугорки). Цилиндр у локтя: ось —
        ось локтя схемы через центр сустава, радиус — медиана расстояния до оси вершин плечевой
        кости в полосе ±15 мм вдоль оси — радиус блока и головочки (медиана)."""
        humerus = self.bone_points('left_humerus')
        shoulder = self.pivot['left_humerus']
        distance = numpy.linalg.norm(humerus - shoulder, axis=1)
        head_radius = float(numpy.percentile(distance[distance < 0.04], 90))
        elbow = self.pivot['left_ulna']
        axis = numpy.array(AXES['elbow_pitch'][1], dtype=float)
        vectors = humerus - elbow
        along = vectors @ axis
        radial = numpy.linalg.norm(vectors - numpy.outer(along, axis), axis=1)
        band = (numpy.abs(along) < 0.015) & (radial < 0.03)
        elbow_radius = float(numpy.median(radial[band]))
        return {'humeral_head': {'kind': 'sphere', 'center': shoulder, 'radius': head_radius, 'bone': 'left_humerus'},
                'elbow': {'kind': 'cylinder', 'center': elbow, 'axis': axis, 'radius': elbow_radius,
                          'bone': 'left_humerus'}}

    def tree(self, bone_id):
        if bone_id not in self.trees:
            self.trees[bone_id] = cKDTree(self.bone_points(bone_id))
        return self.trees[bone_id]

    def find_landmarks(self):
        hip = self.pivot['left_femur']
        ankle = self.pivot['left_talus']
        pelvis = self.bone_points('left_hip_bone')
        # подвздошно-гребенчатое возвышение: передний край таза кнутри и чуть выше центра головки бедра
        region = pelvis[(pelvis[:, 1] > hip[1] - 0.01) & (pelvis[:, 1] < hip[1] + 0.03) &
                        (pelvis[:, 0] < hip[0] - 0.01) & (pelvis[:, 0] > hip[0] - 0.05)]
        iliopubic = region[numpy.argmax(region[:, 2])]
        tibia = self.bone_points('left_tibia')
        band = tibia[(tibia[:, 1] > 0.36) & (tibia[:, 1] < 0.43)]
        tuberosity = band[numpy.argmax(band[:, 2])]
        patella = self.bone_points('left_patella')
        apex = patella[numpy.argmin(patella[:, 1])]
        calcaneus = self.bone_points('left_calcaneus')
        tuber = calcaneus[numpy.argmin(calcaneus[:, 2])]
        # передние подвздошные ости: самые передние точки подвздошной кости в 2–7 см (нижняя) и
        # 8–14 см (верхняя) над центром головки бедра, снаружи от него
        above = pelvis[(pelvis[:, 0] > hip[0] - 0.03)]
        lower = above[(above[:, 1] > hip[1] + 0.02) & (above[:, 1] < hip[1] + 0.07)]
        upper = above[(above[:, 1] > hip[1] + 0.08) & (above[:, 1] < hip[1] + 0.14)]
        aiis = lower[numpy.argmax(lower[:, 2])]
        asis = upper[numpy.argmax(upper[:, 2])]
        # клювовидный отросток: самая передняя точка лопатки в 6 см от центра головки плечевой кости
        shoulder = self.pivot['left_humerus']
        scapula = self.bone_points('left_scapula')
        near = scapula[numpy.linalg.norm(scapula - shoulder, axis=1) < 0.06]
        coracoid = near[numpy.argmax(near[:, 2])]
        # бугристость лучевой кости: самая передняя точка лучевой кости в 2–5 см ниже центра локтя
        elbow = self.pivot['left_ulna']
        radius = self.bone_points('left_radius')
        neck = radius[(radius[:, 1] < elbow[1] - 0.02) & (radius[:, 1] > elbow[1] - 0.05)]
        radial_tuberosity = neck[numpy.argmax(neck[:, 2])]
        # передняя поверхность голеностопа (под удерживателем разгибателей): 2–5 см над центром сустава
        front = tibia[(tibia[:, 1] > ankle[1] + 0.02) & (tibia[:, 1] < ankle[1] + 0.05)]
        anterior = front[numpy.argmax(front[:, 2])] + [0.0, 0.0, 0.005]
        # лодыжки: концы большеберцовой и малоберцовой костей по оси блоковидного сустава (ось лодыжек
        # skeleton26); сухожилия проходят позади них — на 1 см кзади
        axis = numpy.array(next(dof for dof in self.bones['left_talus']['joint']['dofs'])['axis'])
        near = tibia[numpy.linalg.norm(tibia - ankle, axis=1) < 0.06]
        medial = near[numpy.argmax((near - ankle) @ axis)] + [0.0, 0.0, -0.01]
        fibula = self.bone_points('left_fibula')
        near = fibula[numpy.linalg.norm(fibula - ankle, axis=1) < 0.06]
        lateral = near[numpy.argmin((near - ankle) @ axis)] + [0.0, 0.0, -0.01]
        return {'iliopubic': iliopubic, 'aiis': aiis, 'asis': asis, 'coracoid': coracoid,
                'radial_tuberosity': radial_tuberosity,
                'tibial_tuberosity': tuberosity, 'patella_apex': apex,
                'calcaneal_tuber': tuber, 'anterior_ankle': anterior, 'medial_malleolus': medial,
                'lateral_malleolus': lateral}

    def area(self, points, bone_ids):
        """Центр участка мышцы у костей bone_ids: вершины не дальше NEAR от кости (если таких нет —
        не дальше 6 мм сверх ближайшей)."""
        distance = numpy.min([self.tree(bone).query(points)[0] for bone in bone_ids], axis=0)
        return points[distance <= max(self.NEAR, distance.min() + 0.006)].mean(axis=0)

    def restrict(self, points, bone, part):
        """Часть сетки мышцы у нужного участка кости: тело плечевой кости — ниже 4 см от центра головки;
        бугорки — в 4 см от него; лучевая и локтевая — в 6 см от центра локтя."""
        if part == 'shaft':
            return points[points[:, 1] < self.pivot['left_humerus'][1] - 0.04]
        if part == 'tubercles':
            return points[numpy.linalg.norm(points - self.pivot['left_humerus'], axis=1) < 0.04]
        if part == 'proximal':
            return points[numpy.linalg.norm(points - self.pivot['left_ulna'], axis=1) < 0.06]
        return points

    def path(self, muscle):
        """Точки пути от начала к прикреплению: [(точка, кость), ...]."""
        origin_bones, vias, insertion = PATHS[muscle]
        points = self.muscle_points(muscle)
        if origin_bones[0] in self.landmarks:
            result = [(self.landmarks[origin_bones[0]], LANDMARK_BONE[origin_bones[0]])]
        else:
            result = [(self.area(points, origin_bones), origin_bones[0])]
        for via in vias:
            if via == 'belly_low':
                result.append((points[points[:, 1] < points[:, 1].min() + 0.03].mean(axis=0), 'left_tibia'))
            elif via == 'belly_scapula':	# часть мышцы в 3 см от нижнего угла лопатки
                scapula = self.tree('left_scapula').data
                angle = scapula[scapula[:, 1].argmin()]
                result.append((points[numpy.linalg.norm(points - angle, axis=1) < 0.03].mean(axis=0), 'left_scapula'))
            else:
                result.append((self.landmarks[via], LANDMARK_BONE[via]))
        target = insertion[0]
        if ':' in target:
            bone, part = target.split(':')
            near_points = self.restrict(points, bone, part)
            if bone != 'left_femur':
                result.append((self.area(near_points, [bone]), bone))
                return result
        if target in self.landmarks:
            result.append((self.landmarks[target], LANDMARK_BONE[target]))
        elif target == 'left_femur:below_trochanter':
            # большая ягодичная: прикрепление к ягодичной бугристости, ниже большого вертела
            below = points[points[:, 1] < self.pivot['left_femur'][1] - 0.05]
            result.append((self.area(below, ['left_femur']), 'left_femur'))
        else:
            result.append((self.area(points, insertion), insertion[0]))
        return result

    def length(self, muscle, dof, angle):
        """Длина пути мышцы при повороте сустава dof на angle градусов (с огибанием)."""
        joint, axis = AXES[dof]
        center = self.pivot[JOINTS[joint]['center']]
        distal = self.distal[joint]
        points = [rotate(point[None], center, axis, angle)[0] if bone in distal else point
                  for point, bone in self.path(muscle)]
        total = 0.0
        for start, end in zip(points, points[1:]):
            best = float(numpy.linalg.norm(end - start))
            for name, side in WRAPS.get(muscle, []):
                wrap = self.wraps[name]
                moves = wrap['bone'] in distal
                side = numpy.array(side, dtype=float) / numpy.linalg.norm(side)

                def carried(vector):
                    return rotate(vector[None], numpy.zeros(3), axis, angle)[0] if moves else vector
                wrap_center = rotate(wrap['center'][None], center, axis, angle)[0] if moves else wrap['center']
                if wrap['kind'] == 'sphere':
                    # головка: кратчайший обход, если отрезок её задевает (выбор стороны по середине дуги
                    # уводил путь в длинный обход — проверено на передней части дельтовидной)
                    best = max(best, sphere_length(start, end, wrap_center, wrap['radius']))
                else:
                    best = max(best, cylinder_length(start, end, wrap_center, carried(wrap['axis']), wrap['radius'],
                                                     carried(side)))
            total += best
        return total

    def moment_arm(self, muscle, dof, angle):
        """Плечо мышцы, м, со знаком (+ — тянет в положительном направлении степени свободы) и отрезок
        пути через сустав; None, если мышца через этот сустав не проходит. У руки — по изменению длины
        пути с огибанием: плечо = −dL/dθ."""
        joint, axis = AXES[dof]
        if muscle not in JOINTS[joint]['muscles']:
            return None, None
        if dof in ARM_DOFS:
            step = 0.5
            change = (self.length(muscle, dof, angle + step) - self.length(muscle, dof, angle - step)) / math.radians(2 * step)
            return (-change if abs(change) > 1e-6 else None), ('длина пути' + (' с огибанием' if muscle in WRAPS else ''))
        center = self.pivot[JOINTS[joint]['center']]
        distal = self.distal[joint]
        points = []
        for point, bone in self.path(muscle):
            share = 0.0
            if bone in distal:
                share = 1.0
            elif joint == 'knee' and bone == 'left_patella':
                share = PATELLA_SHARE
            moved = rotate(point[None], center, axis, share * angle)[0] if share else point
            points.append((moved, bone in distal or (joint == 'knee' and bone == 'left_patella' and False)))
        for (first, first_distal), (second, second_distal) in zip(points, points[1:]):
            if first_distal != second_distal:
                point, other = (second, first) if second_distal else (first, second)
                pull = (other - point) / numpy.linalg.norm(other - point)
                value = float(numpy.cross(point - center, pull) @ numpy.array(axis, dtype=float))
                return value, [first.round(4).tolist(), second.round(4).tolist()]
        return None, None


def muscle_forces(geometry, dof, direction, torque):
    """Мышцы, дающие момент нужного знака, их плечи и силы при одинаковой доле от максимальной силы."""
    joint, _ = AXES[dof]
    angle = POSTURE.get((dof, direction), 0)
    sign = DIRECTION_SIGN[direction]
    rows = []
    for muscle, maximum in JOINTS[joint]['muscles'].items():
        arm, segment = geometry.moment_arm(muscle, dof, angle)
        if arm is None or arm * sign < 0.003:
            continue
        rows.append({'muscle': muscle, 'momentArmM': abs(arm), 'maxForceN': maximum, 'segment': segment,
                     'source': MUSCLE_SOURCE[muscle]})
    capacity = sum(row['maxForceN'] * row['momentArmM'] for row in rows)
    share = torque / capacity if capacity else float('inf')
    for row in rows:
        row['forceN'] = share * row['maxForceN']
    rows.sort(key=lambda row: -row['forceN'])
    return {'postureDeg': angle, 'capacityNm': capacity, 'activation': share, 'muscles': rows}


def main():
    geometry = MuscleGeometry()
    scheme = geometry.scheme
    mass = scheme['dynamics']['bodyMass']
    weight = mass * GRAVITY
    rows, scenarios = requirements(scheme, geometry.skeleton['height'])
    table = summary(rows)
    result = {'about': 'Требования к приводам робота skeleton26 при человеческих показателях и силы мышц '
                       '(tools/robot_dynamics.py). Моменты — Н·м на одну ногу / руку, масса тела '
                       f'{mass} кг; мышцы — левая сторона.',
              'sources': SOURCES, 'bodyMass': mass, 'scenarios': scenarios, 'rows': rows, 'joints': []}
    for (dof, direction), row in sorted(table.items()):
        entry = {'dof': dof, 'direction': direction, 'torqueNm': row['estimateNm'], 'task': row['task'],
                 'source': row['source'], 'speedRadS': row.get('speedRadS'), 'powerW': row.get('peakPowerW')}
        if (dof, direction) in POSTURE and dof not in SINGLE_LINE_UNRELIABLE:
            entry['muscles'] = muscle_forces(geometry, dof, direction, row['estimateNm'])
            forces = {item['muscle']: item['forceN'] for item in entry['muscles']['muscles']}
            if dof == 'ankle_pitch' and direction == 'plantarflexion':
                achilles = sum(forces.get(name, 0.0) for name in TRICEPS_SURAE)
                entry['tendon'] = {'name': 'ахиллово сухожилие', 'forceN': achilles, 'bodyWeights': achilles / weight}
            if dof == 'knee_pitch' and direction == 'extension':
                patellar = sum(forces.get(name, 0.0) for name in QUADRICEPS)
                entry['tendon'] = {'name': 'связка надколенника', 'forceN': patellar, 'bodyWeights': patellar / weight}
        result['joints'].append(entry)
    json.dump(result, open(os.path.join(REPO, 'data', 'robot_dynamics.json'), 'w'), indent=1, ensure_ascii=False,
              default=float)
    print('sprint vmax', [round(value, 2) for value in scenarios['sprint']['vmaxRange']])
    print('standing jump check', {key: round(value, 3) for key, value in scenarios['standingJump'].items()})
    print('high jump', round(scenarios['highJump']['takeoffHeight'], 3),
          [{key: round(value, 3) for key, value in case.items()} for case in scenarios['highJump']['cases']])
    print('arm swing', {key: round(value, 2) for key, value in scenarios['armSwing'].items()})
    print('hand loads', {key: round(value, 2) for key, value in scenarios['handLoads'].items()})
    for entry in result['joints']:
        line = (f"{entry['dof']:15} {entry['direction']:15} {entry['torqueNm']:7.1f} Н·м  "
                f"{entry['task'][:34]:34} ω≥{entry['speedRadS'] or 0:5.1f}  P {entry['powerW'] or 0:6.0f}")
        if 'muscles' in entry:
            muscles = entry['muscles']
            line += f"  | доля {muscles['activation']:.2f} при {muscles['postureDeg']}°, " + ', '.join(
                f"{item['muscle'].replace('left_', '').replace('_of_left', '')} {item['momentArmM'] * 1000:.0f}мм "
                f"{item['forceN']:.0f}Н" for item in muscles['muscles'][:6])
            if 'tendon' in entry:
                line += (f" | {entry['tendon']['name']} {entry['tendon']['forceN']:.0f} Н = "
                         f"{entry['tendon']['bodyWeights']:.1f} веса")
        print(line)


if __name__ == '__main__':
    main()
