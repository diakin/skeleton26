"""Примерная схема скелета робота с приводами на местах мышц и тягами на местах сухожилий.

Размеры — из data/robot_extended.json (33 степени свободы). Вид сбоку (левая сторона, поза с согнутыми
суставами) — приводы сгибания-разгибания; вид спереди — приводы отведения-приведения и наклона вбок.
Приводы поворота (вокруг продольной оси звена) — вращательные, в суставе.

Плечи тяг относительно осей суставов — условные проектные значения, близкие к человеческим
(docs/ROBOT_DYNAMICS.md); сила на тяге = момент / плечо. Контуры костей — условные.

Использование: python3 tools/robot_actuators_figure.py
Выход: docs/robot_actuators.svg
"""
import json
import math
import os

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SCALE = 520.0  # пикселей на метр
GROUND = 1040.0  # пол на рисунке, px
BONE = '#e9e4d8'
BONE_LINE = '#8a8170'
ACTUATOR = '#c8665a'
ACTUATOR_LINE = '#8e3b31'
TENDON = '#3b5b7a'
ROTARY = '#d98c1f'
TEXT = '#222222'

# номер, привод (аналог у человека), сустав, момент Н·м, плечо мм (условно)
LINEAR = [
    (1, 'сгибатель бедра (подвздошно-поясничная)', 'hip_pitch +', 317, 40),
    (2, 'разгибатель бедра (ягодичная, задняя группа)', 'hip_pitch −', 309, 60),
    (3, 'разгибатель колена (четырёхглавая)', 'knee_pitch −', 252, 45),
    (4, 'сгибатель колена (задняя группа бедра)', 'knee_pitch +', 130, 35),
    (5, 'подошвенное сгибание (икроножная, камбаловидная)', 'ankle_pitch −', 283, 45),
    (6, 'тыльное сгибание (передняя большеберцовая)', 'ankle_pitch +', 0, 35),
    (7, 'сгибатель пальцев стопы (длинный сгибатель)', 'toe_pitch +', 14, 30),
    (8, 'разгибатель корпуса (выпрямитель спины)', 'waist_pitch −', 250, 60),
    (9, 'сгибатель корпуса (прямая живота)', 'waist_pitch +', 150, 100),
    (10, 'разгибатель шеи', 'neck_pitch −', 10, 30),
    (11, 'сгибатель шеи (грудино-ключично-сосцевидная)', 'neck_pitch +', 10, 30),
    (12, 'сгибатель плеча (передняя дельтовидная, грудная)', 'shoulder_pitch +', 100, 40),
    (13, 'разгибатель плеча (широчайшая, задняя дельтовидная)', 'shoulder_pitch −', 100, 50),
    (14, 'сгибатель локтя (двуглавая, плечевая)', 'elbow_pitch +', 92, 35),
    (15, 'разгибатель локтя (трёхглавая)', 'elbow_pitch −', 40, 20),
    (16, 'сгибатель кисти (сгибатели запястья)', 'wrist_pitch +', 30, 20),
    (17, 'разгибатель кисти (разгибатели запястья)', 'wrist_pitch −', 30, 20),
    (18, 'хват (сгибатели пальцев), тяга через запястье', 'hand_grip +', 28, 15),
    (19, 'отведение бедра (средняя ягодичная)', 'hip_roll +', 233, 55),
    (20, 'приведение бедра (приводящие)', 'hip_roll −', 0, 60),
    (21, 'супинация стопы (задняя большеберцовая)', 'ankle_roll +', 44, 25),
    (22, 'пронация стопы (малоберцовые)', 'ankle_roll −', 44, 25),
    (23, 'наклон корпуса вбок (косые, квадратная поясницы)', 'waist_roll ±', 0, 100),
    (24, 'отведение плеча (средняя дельтовидная)', 'shoulder_roll +', 39, 30),
    (25, 'приведение плеча (широчайшая, большая грудная)', 'shoulder_roll −', 100, 50),
]
ROTARY_LIST = [
    ('R1', 'поворот бедра', 'hip_yaw', 72),
    ('R2', 'поворот корпуса', 'waist_yaw', 51),
    ('R3', 'поворот головы', 'neck_yaw', 10),
    ('R4', 'поворот плеча', 'shoulder_yaw', 35),
    ('R5', 'пронация предплечья', 'forearm_roll', 10),
]


class Svg:
    def __init__(self, width, height):
        self.width, self.height, self.items = width, height, []

    def add(self, text):
        self.items.append(text)

    def save(self, path):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
                f'viewBox="0 0 {self.width} {self.height}" font-family="DejaVu Sans, Arial, sans-serif">\n'
                f'<rect width="100%" height="100%" fill="white"/>\n')
        with open(path, 'w') as target:
            target.write(head + '\n'.join(self.items) + '\n</svg>\n')


def add(first, second):
    return (first[0] + second[0], first[1] + second[1])


def mul(vector, factor):
    return (vector[0] * factor, vector[1] * factor)


def direction(degrees):
    """Направление звена: угол от вертикали вниз, положительный — вперёд (вид сбоку) или наружу (спереди)."""
    angle = math.radians(degrees)
    return (math.sin(angle), -math.cos(angle))


def front_of(vector):
    """Перпендикуляр к звену в сторону «вперёд» (для вида сбоку) или «наружу» (для вида спереди, левая сторона)."""
    return (-vector[1], vector[0])


class Segment:
    def __init__(self, start, angle, length):
        self.start, self.dir, self.length = start, direction(angle), length
        self.end = add(start, mul(self.dir, length))

    def at(self, share, offset=0.0):
        """Точка на звене: доля длины от начала, смещение по перпендикуляру (м, + вперёд / наружу)."""
        return add(add(self.start, mul(self.dir, self.length * share)), mul(front_of(self.dir), offset))


class View:
    def __init__(self, svg, origin_x, flip=1):
        self.svg, self.origin_x, self.flip = svg, origin_x, flip

    def px(self, point):
        return (self.origin_x + self.flip * point[0] * SCALE, GROUND - point[1] * SCALE)

    def path(self, points, stroke, width, fill='none', close=False, dash=None, extra=''):
        coords = ' '.join(f'{x:.1f},{y:.1f}' for x, y in (self.px(point) for point in points))
        tag = 'polygon' if close else 'polyline'
        dash_text = f' stroke-dasharray="{dash}"' if dash else ''
        self.svg.add(f'<{tag} points="{coords}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" '
                     f'stroke-linejoin="round" stroke-linecap="round"{dash_text}{extra}/>')

    def circle(self, point, radius_px, fill, stroke, width=1.2):
        x, y = self.px(point)
        self.svg.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius_px:.1f}" fill="{fill}" stroke="{stroke}" '
                     f'stroke-width="{width}"/>')

    def text(self, point, text, size=11, anchor='middle', color=TEXT, weight='normal', dx=0, dy=0):
        x, y = self.px(point)
        self.svg.add(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" font-size="{size}" text-anchor="{anchor}" '
                     f'fill="{color}" font-weight="{weight}">{text}</text>')

    def bone(self, start, end, width_m):
        self.path([start, end], BONE_LINE, width_m * SCALE + 2)
        self.path([start, end], BONE, width_m * SCALE)

    def joint(self, point):
        self.circle(point, 4.5, 'white', '#333333', 1.4)

    def pulley(self, point, radius_m=0.012):
        self.circle(point, radius_m * SCALE, 'none', TENDON, 1.2)

    def actuator(self, start, end, number, width_m=0.032, label_side=0.0):
        """Линейный привод: корпус от start до end, номер посередине."""
        self.path([start, end], ACTUATOR_LINE, width_m * SCALE + 2)
        self.path([start, end], ACTUATOR, width_m * SCALE)
        if number:
            middle = mul(add(start, end), 0.5)
            self.circle(middle, 8, 'white', ACTUATOR_LINE, 1)
            self.text(middle, str(number), size=10, weight='bold', dy=3.6)

    def tendon(self, points):
        self.path(points, TENDON, 1.6)

    def anchor(self, point):
        self.circle(point, 2.4, TENDON, TENDON, 1)

    def rotary(self, point, label, offset=(0, 0)):
        center = add(point, offset)
        x, y = self.px(center)
        radius = 8
        self.svg.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{ROTARY}" fill-opacity="0.85" '
                     f'stroke="#8a5a10" stroke-width="1.2"/>')
        self.svg.add(f'<path d="M {x - 5:.1f} {y + 2.5:.1f} A 5.5 5.5 0 1 1 {x + 5:.1f} {y + 2.5:.1f}" fill="none" '
                     f'stroke="white" stroke-width="1.4"/>')
        self.svg.add(f'<path d="M {x + 5:.1f} {y + 2.5:.1f} l 0.5 -3.5 l 2.5 2.5 z" fill="white"/>')
        self.text(center, label, size=9.5, anchor='start', weight='bold', dx=10, dy=3.5)


def drive(view, number, origin, body_end, via, insertion, width_m=0.032):
    """Привод от origin до body_end, дальше тяга через блоки via к месту крепления insertion."""
    view.tendon([body_end] + via + [insertion])
    for point in via:
        view.pulley(point)
    view.anchor(origin)
    view.anchor(insertion)
    view.actuator(origin, body_end, number, width_m)


def side_view(svg, geometry, origin_x):
    """Вид сбоку, левая сторона; вперёд — вправо. Поза: бедро 15°, колено 30°, плечо 20°, локоть 50°."""
    view = View(svg, origin_x)
    hip_flex, knee_flex, shoulder_flex, elbow_flex, grip = 15, 30, 20, 50, 35
    thigh = Segment((0.0, 0.0), hip_flex, geometry['thigh'])
    shank = Segment(thigh.end, hip_flex - knee_flex, geometry['shank'])
    lift = geometry['ankleHeight'] - shank.end[1]  # подошва на полу
    hip = (0.0, lift)
    thigh = Segment(hip, hip_flex, geometry['thigh'])
    shank = Segment(thigh.end, hip_flex - knee_flex, geometry['shank'])
    ankle = shank.end
    sole = geometry['sole']
    mtp_z = geometry['mtp'][2]
    heel = (ankle[0] + sole['heel'], 0.0)
    ball = (ankle[0] + mtp_z, 0.0)
    toe_tip = (ankle[0] + sole['toe'], 0.0)

    def rel(height, forward=0.0):  # точка корпуса: высота над тазобедренным, смещение вперёд
        return (hip[0] + forward, hip[1] + height)
    hip_height = geometry['hipHeight']
    waist = rel(geometry['waist'][1] - hip_height, geometry['waist'][2])
    neck = rel(geometry['neck'][1] - hip_height, geometry['neck'][2])
    shoulder = rel(geometry['shoulder'][1] - hip_height, 0.0)
    upper_arm = Segment(shoulder, shoulder_flex, geometry['upperArm'])
    forearm = Segment(upper_arm.end, shoulder_flex + elbow_flex, geometry['forearm'])
    palm = Segment(forearm.end, shoulder_flex + elbow_flex, geometry['met3'])
    fingers = Segment(palm.end, shoulder_flex + elbow_flex + grip, geometry['fingers'])

    # --- кости ---
    pelvis = [rel(0.12, -0.075), rel(0.16, -0.02), rel(0.11, 0.055), rel(0.07, 0.06), rel(-0.03, 0.045),
              rel(-0.075, -0.02), rel(-0.02, -0.06), rel(0.05, -0.09)]
    view.path(pelvis, BONE_LINE, 1.5, fill=BONE, close=True)
    spine = [rel(0.05, -0.085), rel(0.12, -0.045), waist, rel(0.30, -0.035), rel(0.42, -0.065), rel(0.54, -0.065),
             rel(0.62, -0.045), neck]
    ribs = [rel(0.58, -0.06), rel(0.60, 0.02), rel(0.57, 0.085), rel(0.45, 0.115), rel(geometry['xiphoidHeight'] - hip_height, 0.105),
            rel(0.30, 0.08), rel(0.25, 0.02), rel(0.27, -0.04)]
    view.path(ribs, BONE_LINE, 1.5, fill=BONE, close=True)
    for share in [index / 7 for index in range(1, 7)]:  # рёбра
        height = 0.27 + share * 0.31
        view.path([rel(height + 0.01, -0.055), rel(height - 0.03, 0.03), rel(height - 0.06, 0.09)], BONE_LINE, 0.8)
    view.path(spine, BONE_LINE, 10)
    view.path(spine, BONE, 8)
    skull = [rel(0.66, -0.06), rel(0.74, -0.10), rel(0.81, -0.08), rel(0.835, 0.0), rel(0.815, 0.07), rel(0.76, 0.11),
             rel(0.71, 0.115), rel(0.665, 0.10), rel(0.64, 0.07), rel(0.66, 0.03), rel(0.665, -0.01)]
    view.path(skull, BONE_LINE, 1.5, fill=BONE, close=True)
    scapula = [rel(0.57, -0.075), rel(0.43, -0.085), rel(0.47, -0.035), rel(0.56, 0.005)]
    view.path(scapula, BONE_LINE, 1.2, fill='#ddd6c5', close=True)
    view.bone(thigh.start, thigh.end, 0.03)
    view.bone(shank.start, shank.end, 0.026)
    foot = [heel, (heel[0], 0.03), (ankle[0] - 0.02, ankle[1] + 0.005), (ankle[0] + 0.03, ankle[1] - 0.005), (ball[0], 0.025), ball]
    view.path(foot, BONE_LINE, 1.5, fill=BONE, close=True)
    view.path([ball, (ball[0], 0.02), (toe_tip[0], 0.008), toe_tip], BONE_LINE, 1.5, fill=BONE, close=True)
    view.bone(upper_arm.start, upper_arm.end, 0.022)
    view.bone(forearm.start, forearm.end, 0.02)
    view.bone(palm.start, palm.end, 0.018)
    view.bone(fingers.start, fingers.end, 0.012)

    # --- приводы сгибания-разгибания ---
    knee = thigh.end
    drive(view, 1, rel(0.17, 0.0), rel(0.06, 0.03), [rel(-0.02, 0.05)], thigh.at(0.13, 0.015))
    drive(view, 2, rel(0.10, -0.095), rel(-0.06, -0.095), [], thigh.at(0.22, -0.02))
    drive(view, 3, thigh.at(0.15, 0.045), thigh.at(0.78, 0.045), [thigh.at(1.0, 0.05)], shank.at(0.12, 0.028))
    drive(view, 4, thigh.at(0.2, -0.045), thigh.at(0.75, -0.045), [thigh.at(0.97, -0.04)], shank.at(0.12, -0.025))
    drive(view, 5, shank.at(0.08, -0.045), shank.at(0.55, -0.05), [], (heel[0] - 0.005, 0.03))
    drive(view, 6, shank.at(0.1, 0.03), shank.at(0.55, 0.032), [shank.at(0.93, 0.035)], (ankle[0] + 0.07, 0.045), 0.024)
    drive(view, 7, shank.at(0.4, -0.012), shank.at(0.78, -0.016), [shank.at(1.0, -0.035), (ankle[0] + 0.02, 0.012),
                                                                     (ball[0], 0.004)], (toe_tip[0] - 0.01, 0.004), 0.02)
    drive(view, 8, rel(0.06, -0.12), rel(0.30, -0.085), [], rel(0.44, -0.11), 0.036)
    drive(view, 9, rel(-0.02, 0.07), rel(0.20, 0.12), [], rel(0.32, 0.10), 0.03)
    drive(view, 10, rel(0.56, -0.105), rel(0.63, -0.095), [], rel(0.685, -0.075), 0.022)
    drive(view, 11, rel(0.565, 0.065), rel(0.63, 0.045), [], rel(0.675, 0.03), 0.02)
    drive(view, 12, rel(0.53, 0.09), rel(0.50, 0.06), [add(shoulder, (0.03, 0.02))], upper_arm.at(0.3, 0.012), 0.03)
    drive(view, 13, rel(0.32, -0.08), rel(0.44, -0.055), [add(shoulder, (-0.035, -0.01))], upper_arm.at(0.15, -0.012), 0.034)
    elbow = upper_arm.end
    drive(view, 14, upper_arm.at(0.15, 0.03), upper_arm.at(0.75, 0.032), [upper_arm.at(1.0, 0.032)], forearm.at(0.12, 0.016), 0.028)
    drive(view, 15, upper_arm.at(0.15, -0.03), upper_arm.at(0.7, -0.03), [upper_arm.at(1.0, -0.022)], forearm.at(-0.06, -0.012), 0.028)
    drive(view, 16, forearm.at(0.08, 0.022), forearm.at(0.5, 0.022), [forearm.at(1.0, 0.02)], palm.at(0.35, 0.01), 0.02)
    drive(view, 17, forearm.at(0.08, -0.022), forearm.at(0.5, -0.022), [forearm.at(1.0, -0.02)], palm.at(0.35, -0.01), 0.02)
    drive(view, 18, forearm.at(0.3, 0.006), forearm.at(0.75, 0.008), [forearm.at(1.0, 0.01), palm.at(1.0, 0.012)],
          fingers.at(0.9, 0.006), 0.016)

    # --- суставы и вращательные приводы ---
    for point in (hip, knee, ankle, ball, waist, neck, shoulder, elbow, forearm.end, palm.end):
        view.joint(point)
    view.rotary(hip, 'R1', (-0.03, -0.075))
    view.rotary(waist, 'R2', (-0.15, 0.0))
    view.rotary(neck, 'R3', (-0.15, 0.04))
    view.rotary(shoulder, 'R4', (-0.05, 0.075))
    view.rotary(elbow, 'R5', (-0.01, -0.06))
    view.path([(-0.35, 0.0), (0.45, 0.0)], '#999999', 1)
    view.text((0.05, 1.86), 'Вид сбоку (левая сторона, вперёд — вправо)', size=13, weight='bold')
    view.text((0.05, 1.82), 'приводы сгибания и разгибания', size=11, color='#555555')


def front_view(svg, geometry, origin_x):
    """Вид спереди; левая сторона робота — справа. Руки отведены на 15°."""
    view = View(svg, origin_x)
    hip_height, half = geometry['hipHeight'], geometry['pelvisHalfWidth']
    shoulder_x, shoulder_y = geometry['shoulder'][0], geometry['shoulder'][1]
    neck = (0.0, geometry['neck'][1])
    waist = (0.0, geometry['waist'][1])
    # кости, общие для сторон
    pelvis = [(-0.15, hip_height + 0.12), (-0.12, hip_height + 0.03), (-0.035, hip_height - 0.06), (0.035, hip_height - 0.06),
              (0.12, hip_height + 0.03), (0.15, hip_height + 0.12), (0.06, hip_height + 0.07), (0.0, hip_height + 0.1),
              (-0.06, hip_height + 0.07)]
    view.path(pelvis, BONE_LINE, 1.5, fill=BONE, close=True)
    ribs = [(-0.125, 1.11), (-0.145, 1.25), (-0.12, 1.38), (-0.05, 1.43), (0.05, 1.43), (0.12, 1.38), (0.145, 1.25),
            (0.125, 1.11), (0.05, geometry['xiphoidHeight'] - 0.02), (-0.05, geometry['xiphoidHeight'] - 0.02)]
    view.path(ribs, BONE_LINE, 1.5, fill=BONE, close=True)
    for height in (1.16, 1.22, 1.28, 1.34, 1.39):
        for sign in (-1, 1):
            view.path([(sign * 0.02, height + 0.02), (sign * 0.11, height - 0.01), (sign * 0.135, height - 0.05)], BONE_LINE, 0.8)
    view.path([(0.0, hip_height + 0.06), waist, neck], BONE_LINE, 10)
    view.path([(0.0, hip_height + 0.06), waist, neck], BONE, 8)
    for sign in (-1, 1):
        view.bone((sign * 0.02, 1.43), (sign * 0.175, 1.435), 0.012)  # ключица
    skull = [(-0.075, 1.63), (-0.085, 1.70), (-0.065, 1.77), (0.0, 1.795), (0.065, 1.77), (0.085, 1.70), (0.075, 1.63),
             (0.045, 1.575), (0.0, 1.56), (-0.045, 1.575)]
    view.path(skull, BONE_LINE, 1.5, fill=BONE, close=True)

    for sign in (-1, 1):
        hip = (sign * half, hip_height)
        thigh = Segment(hip, 0, geometry['thigh'])
        shank = Segment(thigh.end, 0, geometry['shank'])
        ankle = shank.end
        shoulder = (sign * shoulder_x, shoulder_y)
        upper_arm = Segment(shoulder, sign * 15, geometry['upperArm'])
        forearm = Segment(upper_arm.end, sign * 15, geometry['forearm'])
        hand = Segment(forearm.end, sign * 15, geometry['hand'])
        view.bone(thigh.start, thigh.end, 0.03)
        view.bone(shank.start, shank.end, 0.026)
        view.bone(upper_arm.start, upper_arm.end, 0.022)
        view.bone(forearm.start, forearm.end, 0.02)
        view.bone(hand.start, hand.end, 0.03)
        foot = [(ankle[0] - 0.035, 0.0), (ankle[0] - 0.03, 0.03), (ankle[0], ankle[1] + 0.005), (ankle[0] + 0.03, 0.03),
                (ankle[0] + 0.04, 0.0)]
        view.path(foot, BONE_LINE, 1.5, fill=BONE, close=True)
        view.path([(sign * half, hip_height), (sign * (half + 0.05), hip_height - 0.015)], BONE_LINE, 7)  # шейка бедра
        # приводы во фронтальной плоскости; out — наружу от средней линии
        out = sign
        label = sign > 0  # номера — только на левой стороне робота
        drive(view, 19 if label else 0, (out * 0.14, hip_height + 0.11), (out * 0.15, hip_height + 0.03),
              [(out * (half + 0.065), hip_height - 0.015)], (out * (half + 0.045), hip_height - 0.06), 0.034)
        drive(view, 20 if label else 0, (out * 0.03, hip_height - 0.055), (out * (half - 0.03), hip_height - 0.24), [],
              (out * (half - 0.018), hip_height - 0.30), 0.03)
        drive(view, 21 if label else 0, (ankle[0] - out * 0.022, ankle[1] + 0.30), (ankle[0] - out * 0.024, ankle[1] + 0.10),
              [(ankle[0] - out * 0.03, ankle[1] - 0.005)], (ankle[0] - out * 0.03, 0.02), 0.018)
        drive(view, 22 if label else 0, (ankle[0] + out * 0.03, ankle[1] + 0.30), (ankle[0] + out * 0.032, ankle[1] + 0.10),
              [(ankle[0] + out * 0.035, ankle[1] - 0.005)], (ankle[0] + out * 0.04, 0.015), 0.018)
        drive(view, 23 if label else 0, (out * 0.13, hip_height + 0.13), (out * 0.125, 1.08), [], (out * 0.13, 1.13), 0.03)
        drive(view, 24 if label else 0, (out * 0.175, 1.44), (out * 0.20, 1.39), [(out * (shoulder_x + 0.04), shoulder_y)],
              upper_arm.at(0.45, 0.012), 0.032)
        drive(view, 25 if label else 0, (out * 0.10, 1.11), (out * 0.12, 1.28), [(out * (shoulder_x - 0.03), shoulder_y - 0.05)],
              upper_arm.at(0.15, -0.012), 0.032)
        for point in (hip, thigh.end, ankle, shoulder, upper_arm.end, forearm.end):
            view.joint(point)
        if sign > 0:
            view.rotary(hip, 'R1', (0.005, -0.09))
            view.rotary(shoulder, 'R4', (0.0, 0.06))
            view.rotary(upper_arm.end, 'R5', (0.04, 0.0))
    view.joint(waist)
    view.joint(neck)
    view.rotary(waist, 'R2', (0.0, -0.07))
    view.rotary(neck, 'R3', (0.0, 0.06))
    view.path([(-0.33, 0.0), (0.33, 0.0)], '#999999', 1)
    view.text((0.0, 1.86), 'Вид спереди (левая сторона робота — справа)', size=13, weight='bold')
    view.text((0.0, 1.82), 'отведение, приведение, наклон вбок', size=11, color='#555555')


def legend(svg, left, top):
    lines = []
    y = top

    def row(text, size=11, weight='normal', color=TEXT, step=16, x_shift=0):
        nonlocal y
        lines.append(f'<text x="{left + x_shift}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{text}</text>')
        y += step
    row('Условные обозначения', 13, 'bold', step=20)
    symbols = [
        (f'<rect x="{left}" y="{{y}}" width="26" height="10" rx="3" fill="{ACTUATOR}" stroke="{ACTUATOR_LINE}"/>',
         'линейный привод на месте мышцы (корпус привода)'),
        (f'<line x1="{left}" y1="{{y5}}" x2="{left + 26}" y2="{{y5}}" stroke="{TENDON}" stroke-width="1.6"/>'
         f'<circle cx="{left + 26}" cy="{{y5}}" r="2.4" fill="{TENDON}"/>', 'тяга на месте сухожилия, точка крепления'),
        (f'<circle cx="{left + 13}" cy="{{y5}}" r="5" fill="none" stroke="{TENDON}" stroke-width="1.2"/>',
         'блок: тяга огибает сустав (надколенник, локоть, лодыжки)'),
        (f'<circle cx="{left + 13}" cy="{{y5}}" r="7" fill="{ROTARY}" stroke="#8a5a10"/>',
         'вращательный привод в суставе (повороты вокруг оси звена)'),
        (f'<circle cx="{left + 13}" cy="{{y5}}" r="4.5" fill="white" stroke="#333333" stroke-width="1.4"/>', 'ось сустава'),
    ]
    for symbol, text in symbols:
        lines.append(symbol.replace('{y}', str(y - 9)).replace('{y5}', str(y - 4)))
        lines.append(f'<text x="{left + 36}" y="{y}" font-size="12" fill="{TEXT}">{text}</text>')
        y += 18
    y += 8
    row('Линейные приводы (на одну сторону)', 13, 'bold', step=18)
    columns = [0, 26, 392, 500, 548, 606]
    headers = ['№', 'привод (мышцы-аналоги)', 'сустав', 'Н·м', 'плечо', 'тяга, кН']
    for column, header in zip(columns, headers):
        lines.append(f'<text x="{left + column}" y="{y}" font-size="11.5" font-weight="bold" fill="#555555">{header}</text>')
    y += 15
    for number, name, joint, torque, arm in LINEAR:
        force = f'{torque / arm:.1f}'.replace('.', ',') if torque else '—'
        values = [str(number), name, joint, str(torque) if torque else '—', f'{arm} мм', force]
        for column, value in zip(columns, values):
            lines.append(f'<text x="{left + column}" y="{y}" font-size="11.5" fill="{TEXT}">{value}</text>')
        y += 16.5
    y += 10
    row('Вращательные приводы', 13, 'bold', step=18)
    for label, name, joint, torque in ROTARY_LIST:
        lines.append(f'<text x="{left}" y="{y}" font-size="11.5" font-weight="bold" fill="{TEXT}">{label}</text>')
        lines.append(f'<text x="{left + 24}" y="{y}" font-size="11.5" fill="{TEXT}">{name}</text>')
        lines.append(f'<text x="{left + 392}" y="{y}" font-size="11.5" fill="{TEXT}">{joint}</text>')
        lines.append(f'<text x="{left + 500}" y="{y}" font-size="11.5" fill="{TEXT}">{torque}</text>')
        y += 16.5
    y += 10
    notes = [
        'Момент — требование к суставу (ROBOT_DYNAMICS.md, ROBOT_MOTIONS.md); «—» — не определено.',
        'Плечо тяги — условное проектное значение, близкое к человеческому; тяга = момент / плечо.',
        'Хват: 28 Н·м на пальцы II–V при плече 15 мм — около 1,9 кН на тягу. Привод хвата и кисти',
        'стоит на предплечье, как мышцы у человека: кисть остаётся лёгкой.',
        'Не показаны: большой палец кисти, лопатка, межрёберные и мелкие мышцы. Контуры костей условные.',
    ]
    for note in notes:
        row(note, 11.5, color='#444444', step=16.5)
    svg.add('\n'.join(lines))


def main():
    geometry = json.load(open(os.path.join(REPO, 'data', 'robot_extended.json')))['geometry']
    svg = Svg(1660, 1090)
    side_view(svg, geometry, 235)
    front_view(svg, geometry, 730)
    legend(svg, 960, 70)
    svg.add('<text x="20" y="1078" font-size="11" fill="#777777">skeleton26, расширенная схема робота '
            '(33 степени свободы), размеры из data/robot_extended.json. Примерная схема.</text>')
    svg.save(os.path.join(REPO, 'docs', 'robot_actuators.svg'))


if __name__ == '__main__':
    main()
