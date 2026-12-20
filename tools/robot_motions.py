#!/usr/bin/env python3
"""
skeleton26: оценки для «свободного движения» робота — сальто, подтягивание, гимнастические фигуры,
удар по мячу, вращение, приземление, энергетика (docs/ROBOT_MOTIONS.md).

Использование: python3 tools/robot_motions.py
Нужен data/robot_minimal.json (звенья de Leva 1996, масса тела 70,15 кг). Выход: data/robot_motions.json.

Это оценки по плоской модели в сагиттальной плоскости (звенья схемы как твёрдые тела, центры масс и
моменты инерции — из data/robot_minimal.json, раздел dynamics) и по простой механике. Длительности
движений (группировка, мах руками, разгон корпуса) — допущения, они записаны рядом с каждым числом.
"""
import json
import math
import os

import numpy

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..')
GRAVITY = 9.81


def load():
    data = json.load(open(os.path.join(REPO, 'data', 'robot_minimal.json')))
    return data['geometry'], data['dynamics']


def rotate(vector, angle):
    """Поворот вектора (y, z) в сагиттальной плоскости: положительный угол переводит «вниз» во «вперёд»
    (сгибание бедра и плеча)."""
    cos, sin = math.cos(angle), math.sin(angle)
    return numpy.array([vector[0] * cos + vector[1] * sin, -vector[0] * sin + vector[1] * cos])


class Sagittal:
    """Плоская модель: корпус с головой, два бедра, две голени, две стопы, два плеча, два предплечья
    с кистью. Углы, градусы: trunk — наклон корпуса вперёд, hip / shoulder — сгибание, knee — сгибание
    (голень назад), elbow — сгибание. Обе стороны в одной позе."""

    def __init__(self, geometry, dynamics):
        self.geometry, self.bodies = geometry, dynamics['bodies']
        self.mass = dynamics['bodyMass']
        self.hip = numpy.array([geometry['hipHeight'], 0.0])
        self.knee = self.hip - [geometry['thigh'], 0.0]
        self.ankle = numpy.array([geometry['ankleHeight'], 0.0])
        self.shoulder = numpy.array([geometry['shoulder'][1], geometry['shoulder'][2]])
        self.elbow = self.shoulder - [geometry['upperArm'], 0.0]

    def part(self, name):
        body = self.bodies[name]
        return body['mass'], numpy.array([body['com'][1], body['com'][2]]), body['inertia'][0][0]

    def segments(self, trunk=0.0, hip=0.0, knee=0.0, shoulder=0.0, elbow=0.0):
        """[(масса, центр масс (y, z), момент инерции вокруг поперечной оси через свой центр масс), ...]."""
        trunk, hip, knee, shoulder, elbow = (math.radians(value) for value in (trunk, hip, knee, shoulder, elbow))
        result = []
        for name in ('trunk', 'head'):
            mass, com, inertia = self.part(name)
            result.append((mass, self.hip + rotate(com - self.hip, -trunk), inertia))
        # бедро: от тазобедренного; голень и стопа — от колена и голеностопа по цепи
        knee_point = self.hip + rotate(self.knee - self.hip, hip)
        thigh_mass, thigh_com, thigh_inertia = self.part('thigh')
        shank_mass, shank_com, shank_inertia = self.part('shank')
        foot_mass, foot_com, foot_inertia = self.part('foot')
        leg = [(thigh_mass, self.hip + rotate(thigh_com - self.hip, hip), thigh_inertia)]
        for mass, com, inertia in ((shank_mass, shank_com, shank_inertia), (foot_mass, foot_com, foot_inertia)):
            leg.append((mass, knee_point + rotate(com - self.knee, hip - knee), inertia))
        # рука: плечевой сустав поворачивается вместе с корпусом
        shoulder_point = self.hip + rotate(self.shoulder - self.hip, -trunk)
        arm_angle = shoulder - trunk
        elbow_point = shoulder_point + rotate(self.elbow - self.shoulder, arm_angle)
        upper_mass, upper_com, upper_inertia = self.part('upper_arm')
        fore_mass, fore_com, fore_inertia = self.part('forearm_hand')
        arm = [(upper_mass, shoulder_point + rotate(upper_com - self.shoulder, arm_angle), upper_inertia),
               (fore_mass, elbow_point + rotate(fore_com - self.elbow, arm_angle + elbow), fore_inertia)]
        return result + 2 * leg + 2 * arm

    def inertia(self, **pose):
        """Масса, центр масс, момент инерции всего тела вокруг поперечной оси через центр масс."""
        parts = self.segments(**pose)
        mass = sum(item[0] for item in parts)
        com = sum(item[0] * item[1] for item in parts) / mass
        inertia = sum(item[2] + item[0] * float(numpy.sum((item[1] - com) ** 2)) for item in parts)
        return mass, com, inertia


def backflip(model):
    """Сальто назад с места в группировке.

    Допущения: поворот в полёте — 310° (тело отрывается чуть откинутым назад и приземляется, не
    докрутив ~30°); 30 % полёта тело прямое с руками вверх, 70 % — в группировке; центр масс при
    приземлении на той же высоте, что при отрыве; отталкивание 0,25 с; группировка за 0,2–0,3 с."""
    layout = model.inertia(shoulder=180)[2]
    tuck_pose = dict(trunk=30, hip=120, knee=140, shoulder=60, elbow=60)
    tuck = model.inertia(**tuck_pose)[2]
    rotation = math.radians(310)
    rows = []
    for speed in (2.62, 3.0, 3.5):
        flight = 2 * speed / GRAVITY
        momentum = rotation / (0.3 * flight / layout + 0.7 * flight / tuck)
        weight = model.mass * GRAVITY
        contact = 0.25
        mean_force = weight + model.mass * speed / contact
        rows.append({'takeoffSpeed': speed, 'apexRise': speed ** 2 / (2 * GRAVITY), 'flightTime': flight,
                     'angularMomentum': momentum, 'tuckAngularVelocity': momentum / tuck,
                     'meanVerticalForceBW': mean_force / weight,
                     'meanLeverArm': momentum / (mean_force * contact)})
    # группировка в полёте: ноги и верхняя часть тела поворачиваются навстречу друг другу вокруг
    # тазобедренных; приведённый момент инерции I = I_ног·I_верха / (I_ног + I_верха) — оценка для прямых ног
    # (сгибание колена при группировке его уменьшает)
    parts = model.segments()
    legs = [item for item in parts if item[1][0] < model.hip[0] - 0.01]
    upper = [item for item in parts if item[1][0] >= model.hip[0] - 0.01]
    legs_inertia = sum(item[2] + item[0] * float(numpy.sum((item[1] - model.hip) ** 2)) for item in legs)
    upper_inertia = sum(item[2] + item[0] * float(numpy.sum((item[1] - model.hip) ** 2)) for item in upper)
    reduced = legs_inertia * upper_inertia / (legs_inertia + upper_inertia)
    tucking = []
    for duration in (0.2, 0.3):
        angle = math.radians(120)
        acceleration = 4 * angle / duration ** 2		# разгон половину времени, торможение — половину
        tucking.append({'duration': duration, 'peakSpeed': 2 * angle / duration,
                        'hipTorquePerSide': reduced * acceleration / 2})
    return {'inertiaLayoutArmsUp': layout, 'inertiaStanding': model.inertia()[2], 'inertiaTuck': tuck,
            'tuckPose': tuck_pose, 'flightRotationDeg': 310, 'cases': rows, 'legsInertiaAboutHip': legs_inertia,
            'upperInertiaAboutHip': upper_inertia, 'reducedInertia': reduced, 'tucking': tucking}


def arm_swing(model):
    """Мах прямыми руками перед отталкиванием (сальто, прыжок): 270° за 0,4–0,6 с, разгон половину
    времени. Момент — на одно плечо, с весом руки в горизонтальном положении."""
    upper = model.part('upper_arm')
    fore = model.part('forearm_hand')
    inertia = (upper[2] + upper[0] * (model.shoulder[0] - upper[1][0]) ** 2
               + fore[2] + fore[0] * (model.shoulder[0] - fore[1][0]) ** 2)
    gravity_torque = GRAVITY * (upper[0] * (model.shoulder[0] - upper[1][0]) + fore[0] * (model.shoulder[0] - fore[1][0]))
    rows = []
    for duration in (0.4, 0.5, 0.6):
        angle = math.radians(270)
        acceleration = 4 * angle / duration ** 2
        speed = 2 * angle / duration
        torque = inertia * acceleration + gravity_torque
        rows.append({'duration': duration, 'peakSpeed': speed, 'torque': torque, 'peakPower': torque * speed})
    return {'armInertiaAboutShoulder': inertia, 'gravityTorque': gravity_torque, 'cases': rows}


def statics(model):
    """Подтягивание, вис, упор, уголок, горизонтальные упор и вис — статика, на одну сторону."""
    weight = model.mass * GRAVITY
    per_hand = weight / 2
    upper, forearm = model.geometry['upperArm'], model.geometry['forearm'] + model.geometry['hand'] / 2
    # подтягивание: сила на кисти вертикальна; локоть отходит от вертикали «кисть — плечо»
    pull = []
    for distance in numpy.linspace(0.08, upper + forearm - 0.02, 40):	# расстояние кисть — плечо по вертикали
        # плечо прямо под кистью (узкий хват): вынос локтя от этой вертикали
        cos_upper = (upper ** 2 + distance ** 2 - forearm ** 2) / (2 * upper * distance)
        offset = upper * math.sqrt(max(0.0, 1 - min(1.0, cos_upper) ** 2))
        pull.append((float(distance), per_hand * offset))
    elbow_max = max(value for _, value in pull)
    wide = {offset: per_hand * offset for offset in (0.10, 0.20, 0.30)}	# хват шире плеч на столько с каждой стороны
    legs = [item for item in model.segments() if item[1][0] < model.hip[0] - 0.01]
    legs_mass = sum(item[0] for item in legs)
    legs_com = sum(item[0] * (model.hip[0] - item[1][0]) for item in legs) / legs_mass		# расстояние от тазобедренного
    l_sit = legs_mass * GRAVITY * legs_com / 2
    # горизонтальный упор (planche) и вис (front lever): тело прямое, горизонтально; плечевой сустав — опора
    whole_com_from_shoulder = model.shoulder[0] - model.inertia()[1][0]
    planche = weight * whole_com_from_shoulder / 2
    return {'perHandN': per_hand, 'pullUpElbowMaxNm': elbow_max,
            'pullUpShoulderAdductionNm': wide, 'legsMassBothKg': legs_mass, 'legsComFromHip': legs_com,
            'lSitHipFlexionPerSideNm': l_sit, 'comBelowShoulder': whole_com_from_shoulder,
            'plancheShoulderFlexionPerSideNm': planche, 'frontLeverShoulderExtensionPerSideNm': planche,
            'pullUpPowerPerArmW': {'rise': 0.5, 'time': 0.7, 'power': weight * 0.5 / 0.7 / 2}}


def trunk_yaw(model):
    """Поворот верхней части тела (корпус, голова, руки вдоль тела) вокруг продольной оси до 10 рад/с за
    0,2 с (замах при ударе, бросок, раскрутка) — допущение."""
    bodies = model.bodies
    inertia = bodies['trunk']['inertia'][1][1] + bodies['head']['inertia'][1][1]
    for name in ('upper_arm', 'forearm_hand'):
        body = bodies[name]
        radius = math.hypot(body['com'][0], body['com'][2])
        inertia += 2 * (body['inertia'][1][1] + body['mass'] * radius ** 2)
    speed, duration = 10.0, 0.2
    acceleration = 2 * speed / duration		# разгон половину времени до пика
    return {'inertia': inertia, 'peakSpeed': speed, 'duration': duration, 'torque': inertia * acceleration,
            'peakPower': inertia * acceleration * speed}


def landing(model, rise):
    """Приземление после подъёма центра масс на rise: гашение на пути 0,3 м сгибанием ног,
    синусоидальный профиль силы."""
    weight = model.mass * GRAVITY
    travel = 0.30
    speed = math.sqrt(2 * GRAVITY * rise)
    mean_net = model.mass * speed ** 2 / (2 * travel)
    return {'rise': rise, 'impactSpeed': speed, 'travel': travel, 'meanForceBW': 1 + mean_net / weight,
            'peakForceBW': 1 + math.pi / 2 * mean_net / weight, 'energyJ': weight * (rise + travel),
            'peakPowerW': (weight + math.pi / 2 * mean_net) * speed}


def energetics(mass):
    """Метаболическая мощность человека по MET (1 MET = 1 ккал/(кг·ч) = 1,163 Вт/кг) и электрическая
    мощность робота при коэффициенте k = электрическая / метаболическая человека (допущение 1…3) и
    батарее 2,3 кВт·ч (90 % используемой ёмкости)."""
    activities = {'футбол, игра': 10.0, 'танцы, общие': 7.8, 'лазание (по деревьям)': 8.0,
                  'игры на площадке': 5.0, 'гимнастика / акробатика': 3.8, 'ходьба 3,3 км/ч': 2.8}
    rows = []
    for name, met in activities.items():
        human = met * 1.163 * mass
        rows.append({'activity': name, 'met': met, 'humanW': human,
                     'robotW': {k: human * k for k in (1, 2, 3)},
                     'hoursOn2_3kWh': {k: 2300 * 0.9 / (human * k) for k in (1, 2, 3)}})
    return rows


def main():
    geometry, dynamics = load()
    model = Sagittal(geometry, dynamics)
    out = {'about': 'Оценки для свободного движения (tools/robot_motions.py, docs/ROBOT_MOTIONS.md); масса тела '
                    f'{model.mass} кг; моменты — Н·м, скорости — рад/с, мощности — Вт.',
           'backflip': backflip(model), 'armSwing': arm_swing(model), 'statics': statics(model),
           'trunkYaw': trunk_yaw(model),
           'landing': [landing(model, rise) for rise in (0.35, 0.50, 1.00)],
           'energetics': energetics(model.mass)}
    with open(os.path.join(REPO, 'data', 'robot_motions.json'), 'w') as target:
        json.dump(out, target, ensure_ascii=False, indent=1,
                  default=lambda value: float(value))
    print(json.dumps(out, ensure_ascii=False, indent=1, default=lambda value: round(float(value), 3)))


if __name__ == '__main__':
    main()
