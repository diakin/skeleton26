"""Движения расширенной схемы робота (33 степени свободы): кинематика и обратная динамика.

Ходьба: углы ног стремятся к шаблону нормальной походки человека, стопа в опоре не скользит, центр масс
идёт по модели перевёрнутого маятника (наименьшие квадраты для каждого кадра). Приседания и бег: следы стоп и
поза таза заданы, суставы ног — обратной кинематикой, остальные суставы — функциями фазы. Обратная динамика (Pinocchio, RNEA) даёт моменты
во всех суставах; реакция опоры распределена между стопами по фазе шага (в двойной опоре — плавная
передача веса), точка приложения на стопе — из условия равновесия. Если центр давления уходит вперёд
головок плюсневых костей, реакция приложена к пальцам — тогда работает привод пальцев.

Движения: ходьба 0,93 м/с, приседания, бег 3,0 м/с.

Использование: python3 tools/robot_motion.py
Выход: data/robot_motion.json (для страницы web/dist/robot_motion.html)
"""
import json
import math
import os
import sys

import numpy
import pinocchio as pin

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..')
sys.path.insert(0, HERE)
from robot_actuators_figure import LINEAR  # noqa: E402

SIDES = ('left', 'right')
VISUAL_LINKS = ['pelvis', 'torso', 'head'] + [f'{side}_{name}' for side in SIDES for name in
                                               ('thigh', 'shank', 'foot', 'toes', 'upper_arm', 'forearm', 'palm', 'fingers')]
ROS_TO_SKELETON = numpy.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])  # (x вперёд, y влево, z вверх) -> (X, Y, Z)


def smooth(value):
    """Плавный переход 0 -> 1 с нулевыми первой и второй производными на концах."""
    value = min(max(value, 0.0), 1.0)
    return value ** 3 * (10 - 15 * value + 6 * value ** 2)


def rotation_rpy(roll, pitch, yaw):
    return pin.rpy.rpyToMatrix(roll, pitch, yaw)


# ---------------------------------------------------------------- тело для рисования

def body_geometry(scheme):
    """Примитивы костей и точки приводов в нулевой позе (оси skeleton26, левая сторона; правая — отражение X)."""
    geometry = scheme['geometry']
    half, hip_y = geometry['pelvisHalfWidth'], geometry['hipHeight']
    knee_y = geometry['ankleHeight'] + geometry['shank']
    ankle_y = geometry['ankleHeight']
    shoulder_x, shoulder_y = geometry['shoulder'][0], geometry['shoulder'][1]
    elbow_y = shoulder_y - geometry['upperArm']
    wrist_y = elbow_y - geometry['forearm']
    mcp_y = wrist_y - geometry['met3']
    tip_y = mcp_y - geometry['fingers']
    mtp = geometry['mtp']
    heel_z = geometry['sole']['heel']
    toe_z = geometry['sole']['toe']
    waist = geometry['waist']
    neck = geometry['neck']
    hip = [half, hip_y, 0.0]
    knee = [half, knee_y, 0.0]
    ankle = [half, ankle_y, 0.0]
    shoulder = [shoulder_x, shoulder_y, 0.0]
    elbow = [shoulder_x, elbow_y, 0.0]
    wrist = [shoulder_x, wrist_y, 0.0]
    # примитивы: ('capsule', a, b, радиус) | ('ellipsoid', центр, радиусы) | ('box', центр, размеры) | ('sphere', центр, r)
    center = {
        'pelvis': [('capsule', [0.14, hip_y + 0.12, -0.01], [0.045, hip_y + 0.10, -0.085], 0.012),
                   ('capsule', [0.14, hip_y + 0.12, -0.01], [0.12, hip_y + 0.06, 0.05], 0.012),
                   ('capsule', [0.12, hip_y + 0.06, 0.05], [0.02, hip_y - 0.05, 0.05], 0.011),
                   ('capsule', [0.02, hip_y - 0.05, 0.05], [0.06, hip_y - 0.08, -0.03], 0.011),
                   ('capsule', [0.06, hip_y - 0.08, -0.03], [half, hip_y - 0.02, -0.01], 0.012),
                   ('sphere', [half, hip_y, 0.0], 0.026)],
        'torso': [('capsule', waist, [0.0, 1.20, -0.05], 0.02), ('capsule', [0.0, 1.20, -0.05], [0.0, 1.38, -0.06], 0.018),
                  ('capsule', [0.0, 1.38, -0.06], neck, 0.014),
                  ('ellipsoid', [0.0, 1.275, 0.015], [0.135, 0.165, 0.105]),
                  ('capsule', [0.02, 1.43, 0.06], [0.175, 1.435, 0.0], 0.008),
                  ('box', [0.09, 1.33, -0.085], [0.09, 0.13, 0.012]),
                  ('sphere', shoulder, 0.024)],
        'head': [('ellipsoid', [0.0, neck[1] + 0.1, 0.02], [0.075, 0.105, 0.095]),
                 ('capsule', [0.0, neck[1] + 0.03, 0.06], [0.0, neck[1] + 0.03, 0.10], 0.025)],
    }
    limbs = {
        'thigh': [('capsule', hip, knee, 0.017), ('capsule', hip, [half + 0.05, hip_y - 0.015, 0.0], 0.013),
                  ('sphere', [half, knee_y + 0.005, 0.045], 0.018)],
        'shank': [('capsule', knee, ankle, 0.015), ('capsule', [half + 0.035, knee_y - 0.02, -0.01],
                                                     [half + 0.035, ankle_y - 0.005, -0.01], 0.007)],
        'foot': [('capsule', [half, ankle_y, 0.0], [half - 0.005, 0.025, heel_z + 0.02], 0.022),
                 ('capsule', [half - 0.005, 0.025, heel_z + 0.02], [mtp[0] - 0.01, 0.018, mtp[2]], 0.02),
                 ('capsule', [half, ankle_y, 0.0], [mtp[0] - 0.01, 0.018, mtp[2]], 0.02),
                 ('capsule', [half - 0.03, 0.02, mtp[2] - 0.01], [half + 0.04, 0.018, mtp[2] - 0.01], 0.014)],
        'toes': [('capsule', [half - 0.025, 0.012, mtp[2] + 0.005], [half - 0.025, 0.010, toe_z - 0.012], 0.012),
                 ('capsule', [half + 0.035, 0.010, mtp[2] + 0.002], [half + 0.035, 0.008, toe_z - 0.04], 0.009)],
        'upper_arm': [('capsule', shoulder, elbow, 0.015)],
        'forearm': [('capsule', elbow, wrist, 0.012), ('capsule', [shoulder_x - 0.02, elbow_y, -0.01],
                                                         [shoulder_x - 0.018, wrist_y, 0.0], 0.008)],
        'palm': [('box', [shoulder_x, (wrist_y + mcp_y) / 2, 0.0], [0.072, geometry['met3'], 0.022])],
        'fingers': [('box', [shoulder_x, (mcp_y + tip_y) / 2, 0.0], [0.068, geometry['fingers'], 0.016])],
    }
    # приводы: (номер, сустав без стороны, знак момента, сторона или 'both', [(звено, точка)...]):
    # точки — начало корпуса, конец корпуса, блоки..., место крепления
    lin = {number: (number, name, joint) for number, name, joint, _, _ in LINEAR}
    def pt(link, xyz):
        return [link, list(xyz)]
    leg = [
        (1, 'hip_pitch', 1, [pt('pelvis', [0.06, hip_y + 0.15, -0.01]), pt('pelvis', [0.08, hip_y + 0.05, 0.04]),
                             pt('pelvis', [0.085, hip_y - 0.02, 0.055]), pt('thigh', [0.09, hip_y - 0.055, 0.015])]),
        (2, 'hip_pitch', -1, [pt('pelvis', [0.07, hip_y + 0.10, -0.10]), pt('pelvis', [0.09, hip_y - 0.03, -0.095]),
                              pt('thigh', [0.10, hip_y - 0.09, -0.02])]),
        (3, 'knee_pitch', -1, [pt('thigh', [half, hip_y - 0.06, 0.045]), pt('thigh', [half, knee_y + 0.09, 0.045]),
                               pt('thigh', [half, knee_y + 0.005, 0.05]), pt('shank', [half, knee_y - 0.05, 0.028])]),
        (4, 'knee_pitch', 1, [pt('thigh', [half, hip_y - 0.08, -0.045]), pt('thigh', [half, knee_y + 0.10, -0.045]),
                              pt('thigh', [half, knee_y + 0.01, -0.04]), pt('shank', [half, knee_y - 0.05, -0.025])]),
        (5, 'ankle_pitch', -1, [pt('shank', [half, knee_y - 0.03, -0.045]), pt('shank', [half, ankle_y + 0.19, -0.05]),
                                pt('foot', [half, 0.03, heel_z - 0.004])]),
        (6, 'ankle_pitch', 1, [pt('shank', [half, knee_y - 0.04, 0.03]), pt('shank', [half, ankle_y + 0.18, 0.032]),
                               pt('shank', [half, ankle_y + 0.03, 0.035]), pt('foot', [half, 0.045, 0.07])]),
        (7, 'toe_pitch', 1, [pt('shank', [half - 0.008, ankle_y + 0.24, -0.012]), pt('shank', [half - 0.008, ankle_y + 0.09, -0.016]),
                             pt('shank', [half - 0.012, ankle_y - 0.005, -0.035]), pt('foot', [half + 0.005, 0.012, 0.02]),
                             pt('foot', [mtp[0] - 0.01, 0.004, mtp[2]]), pt('toes', [mtp[0] - 0.01, 0.004, toe_z - 0.015])]),
        (21, 'ankle_roll', 1, [pt('shank', [half - 0.018, ankle_y + 0.30, -0.01]), pt('shank', [half - 0.022, ankle_y + 0.10, -0.01]),
                               pt('shank', [half - 0.028, ankle_y - 0.005, -0.01]), pt('foot', [half - 0.03, 0.022, 0.04])]),
        (22, 'ankle_roll', -1, [pt('shank', [half + 0.03, ankle_y + 0.30, -0.012]), pt('shank', [half + 0.033, ankle_y + 0.10, -0.015]),
                                pt('shank', [half + 0.036, ankle_y - 0.005, -0.02]), pt('foot', [half + 0.042, 0.015, 0.05])]),
        (19, 'hip_roll', 1, [pt('pelvis', [0.14, hip_y + 0.11, -0.01]), pt('pelvis', [0.15, hip_y + 0.03, -0.01]),
                             pt('thigh', [half + 0.065, hip_y - 0.015, 0.0]), pt('thigh', [half + 0.045, hip_y - 0.06, 0.0])]),
        (20, 'hip_roll', -1, [pt('pelvis', [0.03, hip_y - 0.055, 0.02]), pt('thigh', [half - 0.03, hip_y - 0.24, 0.01]),
                              pt('thigh', [half - 0.018, hip_y - 0.30, 0.0])]),
        (12, 'shoulder_pitch', 1, [pt('torso', [0.07, 1.41, 0.09]), pt('torso', [0.12, 1.385, 0.06]),
                                   pt('torso', [shoulder_x, shoulder_y + 0.02, 0.035]), pt('upper_arm', [shoulder_x + 0.004, shoulder_y - 0.08, 0.014])]),
        (13, 'shoulder_pitch', -1, [pt('torso', [0.08, 1.19, -0.08]), pt('torso', [0.12, 1.32, -0.06]),
                                    pt('torso', [shoulder_x, shoulder_y - 0.01, -0.035]), pt('upper_arm', [shoulder_x, shoulder_y - 0.04, -0.014])]),
        (24, 'shoulder_roll', 1, [pt('torso', [0.175, 1.445, 0.0]), pt('torso', [0.20, 1.40, 0.0]),
                                  pt('upper_arm', [shoulder_x + 0.038, shoulder_y - 0.01, 0.0]), pt('upper_arm', [shoulder_x + 0.014, shoulder_y - 0.12, 0.0])]),
        (25, 'shoulder_roll', -1, [pt('torso', [0.10, 1.11, 0.02]), pt('torso', [0.12, 1.27, 0.02]),
                                   pt('torso', [shoulder_x - 0.03, shoulder_y - 0.05, 0.0]), pt('upper_arm', [shoulder_x - 0.012, shoulder_y - 0.04, 0.0])]),
        (14, 'elbow_pitch', 1, [pt('upper_arm', [shoulder_x, shoulder_y - 0.04, 0.03]), pt('upper_arm', [shoulder_x, elbow_y + 0.065, 0.032]),
                                pt('upper_arm', [shoulder_x, elbow_y, 0.032]), pt('forearm', [shoulder_x, elbow_y - 0.03, 0.016])]),
        (15, 'elbow_pitch', -1, [pt('upper_arm', [shoulder_x, shoulder_y - 0.04, -0.03]), pt('upper_arm', [shoulder_x, elbow_y + 0.08, -0.03]),
                                 pt('upper_arm', [shoulder_x, elbow_y, -0.022]), pt('forearm', [shoulder_x, elbow_y + 0.015, -0.012])]),
        (16, 'wrist_pitch', 1, [pt('forearm', [shoulder_x + 0.01, elbow_y - 0.02, 0.022]), pt('forearm', [shoulder_x + 0.01, elbow_y - 0.125, 0.022]),
                                pt('forearm', [shoulder_x + 0.01, wrist_y, 0.02]), pt('palm', [shoulder_x + 0.01, wrist_y - 0.032, 0.01])]),
        (17, 'wrist_pitch', -1, [pt('forearm', [shoulder_x + 0.01, elbow_y - 0.02, -0.022]), pt('forearm', [shoulder_x + 0.01, elbow_y - 0.125, -0.022]),
                                 pt('forearm', [shoulder_x + 0.01, wrist_y, -0.02]), pt('palm', [shoulder_x + 0.01, wrist_y - 0.032, -0.01])]),
        (18, 'hand_grip', 1, [pt('forearm', [shoulder_x - 0.008, elbow_y - 0.075, 0.008]), pt('forearm', [shoulder_x - 0.008, elbow_y - 0.19, 0.01]),
                              pt('forearm', [shoulder_x - 0.008, wrist_y, 0.012]), pt('palm', [shoulder_x - 0.008, mcp_y, 0.013]),
                              pt('fingers', [shoulder_x - 0.008, tip_y + 0.008, 0.007])]),
        # корпус и шея: по приводу на каждой стороне
        (8, 'waist_pitch', -1, [pt('pelvis', [0.035, hip_y + 0.06, -0.095]), pt('torso', [0.035, 1.18, -0.088]),
                                pt('torso', [0.035, 1.32, -0.11])]),
        (9, 'waist_pitch', 1, [pt('pelvis', [0.03, hip_y - 0.02, 0.07]), pt('torso', [0.035, 1.08, 0.12]),
                               pt('torso', [0.04, 1.20, 0.105])]),
        (23, 'waist_roll', 1, [pt('pelvis', [0.13, hip_y + 0.13, 0.0]), pt('torso', [0.125, 1.08, 0.0]),
                               pt('torso', [0.13, 1.13, 0.0])]),
        (10, 'neck_pitch', -1, [pt('torso', [0.02, 1.44, -0.105]), pt('torso', [0.02, 1.51, -0.095]),
                                pt('head', [0.02, neck[1] + 0.017, -0.075])]),
        (11, 'neck_pitch', 1, [pt('torso', [0.025, 1.445, 0.07]), pt('torso', [0.025, 1.51, 0.05]),
                               pt('head', [0.03, neck[1] + 0.007, 0.03])]),
    ]
    rotary = [
        ('R1', 'hip_yaw', 'pelvis', hip, 0.03),
        ('R2', 'waist_yaw', 'pelvis', [0.0, waist[1] - 0.035, waist[2] - 0.03], 0.034),
        ('R3', 'neck_yaw', 'torso', [0.0, neck[1] - 0.035, neck[2] - 0.02], 0.022),
        ('R4', 'shoulder_yaw', 'upper_arm', [shoulder_x, shoulder_y - 0.05, 0.0], 0.024),
        ('R5', 'forearm_roll', 'forearm', [shoulder_x, elbow_y - 0.04, 0.0], 0.02),
    ]
    actuators = []
    center_joints = ('waist_pitch', 'waist_roll', 'neck_pitch')
    for number, joint, sign, points in leg:
        for side in SIDES:
            mirror = 1.0 if side == 'left' else -1.0
            moved = [[link if link in center else f'{side}_{link}', [mirror * xyz[0], xyz[1], xyz[2]]] for link, xyz in points]
            joint_name = joint if joint in center_joints else f'{side}_{joint}'
            actuator_sign = sign
            if joint == 'waist_roll' and side == 'right':
                actuator_sign = -1  # наклон вправо — правый привод
            actuators.append({'id': f'{number}{"L" if side == "left" else "R"}', 'number': number, 'name': lin[number][1],
                              'joint': joint_name, 'sign': actuator_sign, 'side': side, 'points': moved})
    rotaries = []
    for label, joint, link, point, radius in rotary:
        sides = ('center',) if joint in ('waist_yaw', 'neck_yaw') else SIDES
        for side in sides:
            mirror = -1.0 if side == 'right' else 1.0
            rotaries.append({'id': label + ('' if side == 'center' else ('L' if side == 'left' else 'R')), 'label': label,
                             'joint': joint if side == 'center' else f'{side}_{joint}', 'side': side,
                             'link': link if link in center else f'{side}_{link}',
                             'point': [mirror * point[0], point[1], point[2]], 'radius': radius})
    visuals = dict(center)
    for side_name in SIDES:
        mirror = 1.0 if side_name == 'left' else -1.0
        for link, items in limbs.items():
            visuals[f'{side_name}_{link}'] = [mirror_item(item, mirror) for item in items]
    return visuals, actuators, rotaries


def mirror_item(item, mirror):
    def flip(xyz):
        return [mirror * xyz[0], xyz[1], xyz[2]]
    kind = item[0]
    if kind == 'capsule':
        return (kind, flip(item[1]), flip(item[2]), item[3])
    if kind in ('ellipsoid', 'box'):
        return (kind, flip(item[1]), item[2])
    return (kind, flip(item[1]), item[2])


# ---------------------------------------------------------------- модель

class Robot:
    def __init__(self):
        self.scheme = json.load(open(os.path.join(REPO, 'data', 'robot_extended.json')))
        self.model = pin.buildModelFromUrdf(os.path.join(REPO, 'data', 'robot_extended.urdf'), pin.JointModelFreeFlyer())
        self.data = self.model.createData()
        self.geometry = self.scheme['geometry']
        self.hip_height = self.geometry['hipHeight']
        self.joint_names = [self.model.names[index] for index in range(2, self.model.njoints)]
        self.index_q = {name: self.model.joints[self.model.getJointId(name)].idx_q for name in self.joint_names}
        self.index_v = {name: self.model.joints[self.model.getJointId(name)].idx_v for name in self.joint_names}
        self.frame = {frame.name: index for index, frame in enumerate(self.model.frames)}
        self.leg_joints = {side: [f'{side}_{name}' for name in ('hip_yaw', 'hip_roll', 'hip_pitch', 'knee_pitch',
                                                                  'ankle_pitch', 'ankle_roll')] for side in SIDES}
        limits = {joint['name']: joint['limitsDeg'] for joint in self.scheme['joints']}
        self.limits = limits
        self.effort = {joint['name']: joint['requirement']['torqueNm'] for joint in self.scheme['joints']}
        q = self.neutral()
        pin.framesForwardKinematics(self.model, self.data, q)
        # начала звеньев в нулевой позе, оси skeleton26
        self.origin = {name: ROS_TO_SKELETON @ self.data.oMf[self.frame[name]].translation for name in VISUAL_LINKS}

    def neutral(self):
        q = pin.neutral(self.model)
        q[2] = self.hip_height
        return q

    def set_joint(self, q, name, degrees):
        q[self.index_q[name]] = math.radians(degrees)

    def solve_leg(self, q, side, target, iterations=400):
        """Суставы ноги: рамка стопы (голеностоп) в заданную позу target (SE3, мир ROS)."""
        frame = self.frame[f'{side}_foot']
        columns = [self.index_v[name] for name in self.leg_joints[side]]
        rows = [self.index_q[name] for name in self.leg_joints[side]]
        for _ in range(iterations):
            pin.forwardKinematics(self.model, self.data, q)
            pin.updateFramePlacement(self.model, self.data, frame)
            error = pin.log6(self.data.oMf[frame].actInv(target)).vector
            if numpy.linalg.norm(error) < 1e-9:
                break
            jacobian = pin.computeFrameJacobian(self.model, self.data, q, frame, pin.LOCAL)[:, columns]
            step = jacobian.T @ numpy.linalg.solve(jacobian @ jacobian.T + 1e-6 * numpy.eye(6), error)
            length = numpy.linalg.norm(step)
            if length > 0.2:
                step *= 0.2 / length
            q[rows] += step
            q[rows] = numpy.arctan2(numpy.sin(q[rows]), numpy.cos(q[rows]))
            knee = self.index_q[f'{side}_knee_pitch']
            q[knee] = max(q[knee], math.radians(0.5))  # колено не переразгибается
        return float(numpy.linalg.norm(error))

    def solve_leg_point(self, q, side, point, iterations=200):
        """Голеностоп в точку point (мир ROS) отведением, сгибанием бедра и коленом; остальные суставы ноги заданы."""
        frame = self.frame[f'{side}_foot']
        names = [f'{side}_hip_roll', f'{side}_hip_pitch', f'{side}_knee_pitch']
        columns = [self.index_v[name] for name in names]
        rows = [self.index_q[name] for name in names]
        for _ in range(iterations):
            pin.forwardKinematics(self.model, self.data, q)
            pin.updateFramePlacement(self.model, self.data, frame)
            error = point - self.data.oMf[frame].translation
            if numpy.linalg.norm(error) < 1e-10:
                break
            jacobian = pin.computeFrameJacobian(self.model, self.data, q, frame, pin.LOCAL_WORLD_ALIGNED)[:3, columns]
            step = jacobian.T @ numpy.linalg.solve(jacobian @ jacobian.T + 1e-6 * numpy.eye(3), error)
            length = numpy.linalg.norm(step)
            if length > 0.2:
                step *= 0.2 / length
            q[rows] += step
            knee = self.index_q[f'{side}_knee_pitch']
            q[knee] = max(q[knee], math.radians(0.5))
        return float(numpy.linalg.norm(error))


# ---------------------------------------------------------------- ходьба

# Углы суставов ноги по её фазе шага (0 — касание пяткой), °, — шаблон, к которому решение стремится, но не
# обязано совпадать: стопа в опоре не скользит, центр масс идёт по модели маятника над центром давления.
# Точки — по нормативным описаниям походки (Perry; docs/ROBOT_WALK.md), бедро — угол бедра к тазу робота.
# Таз робота не наклонён вперёд, как у человека при ходьбе, поэтому угол бедра здесь ближе к «видимому» углу
# бедра к вертикали (у человека при обычной скорости до 20° разгибания в конце опоры), чем к клиническому углу
# бедра к тазу (до 10–15°). Скорость 0,93 м/с ниже обычной, размах бедра взят меньше: −14…+24°.
GAIT_TEMPLATE = {
    'hip_pitch': [(0.00, 21), (0.06, 20.5), (0.12, 18), (0.31, 1), (0.50, -12), (0.54, -13.5), (0.62, -6),
                  (0.75, 13), (0.85, 24), (0.92, 24), (1.00, 21)],
    'knee_pitch': [(0.00, 4), (0.06, 10), (0.13, 15), (0.20, 13), (0.31, 7), (0.42, 5), (0.50, 12), (0.55, 20),
                   (0.62, 38), (0.72, 60), (0.80, 50), (0.87, 28), (0.95, 6), (1.00, 4)],
    'ankle_pitch': [(0.00, 0), (0.06, -5), (0.12, -1), (0.31, 6), (0.45, 10), (0.50, 8), (0.55, 0), (0.62, -15),
                    (0.70, -10), (0.80, -2), (0.87, 0), (1.00, 0)],
}

WALK = {
    'speed': 0.93,      # м/с (3,35 км/ч)
    'cycle': 1.20,      # с, двойной шаг (100 шагов в минуту)
    'stance': 0.62,     # доля опоры
    'heelContact': 0.08,  # до этой фазы ноги — опора на пятку (перекат через пятку)
    'heelOff': 0.35,    # с этой фазы пятка может подниматься: опора на головки плюсневых костей, пальцы на полу
    'heelRocker': 0.12,  # двойная опора: вес переходит на ногу, коснувшуюся опоры
    'landingStart': 0.97,  # с этой фазы переноса пятка подводится к точке касания
    'toeRelease': 0.12,  # за эту долю цикла после отрыва пальцы возвращаются в нейтраль
    'clearance': 0.012,  # м: пятка и кончики пальцев в переносе не ниже
    'minKneeDeg': 4.0,
    'maxDorsiDeg': 18.0,  # тыльное сгибание голеностопа не больше (предел схемы 20°)
    'comWeight': 60.0,  # вес условия «центр масс по модели маятника» относительно отклонений углов от шаблона
    'comHeight': 0.95,  # высота центра масс для модели маятника, м
    # центр давления по стопе (доля опоры, м от пятки): пятка, перенос на всю стопу, к головкам плюсневых костей
    # (0,157 м от пятки) к 61 % опоры, далее под ними и на пальцах к отрыву. Доли фаз — по PubMed 22824680
    'copProfile': [(0.0, 0.03), (0.07, 0.045), (0.118, 0.06), (0.606, 0.147), (0.9, 0.152), (1.0, 0.162)],
    'copLateral': 0.95,  # центр давления чуть ближе к средней линии, чем голеностоп
    'balanceRounds': 3,  # проходов уточнения центра масс по центру давления из обратной динамики
    'pelvisYawDeg': 4.0,
    'pelvisRollDeg': 3.0,
    'trunkLeanDeg': 0.0,
    'armSwingDeg': 15.0,
    'armMeanDeg': -3.0,
    'elbowDeg': (22.0, 10.0),  # среднее и размах сгибания локтя
}


def walk_weights(phase, params):
    """Доля веса на каждой стопе: в двойной опоре вес плавно переходит на ногу, коснувшуюся опоры."""
    rocker = params['heelRocker']
    if phase < rocker:
        right = smooth(phase / rocker)
    elif phase < 0.5:
        right = 1.0
    elif phase < 0.5 + rocker:
        right = 1.0 - smooth((phase - 0.5) / rocker)
    else:
        right = 0.0
    return {'right': right, 'left': 1.0 - right}


class WalkBuilder:
    """Кинематика ходьбы: для каждого кадра — наименьшие квадраты по суставам ног и положению таза.
    Жёсткие (большой вес) условия: опорная стопа не скользит (пятка, вся стопа, головки плюсневых костей с пальцами
    на полу), стопа в переносе не задевает пол и в конце переноса приходит в точку касания. Мягкие: углы бедра, колена
    и голеностопа — по шаблону, центр масс — по модели маятника. Высота таза получается из этих условий."""

    def __init__(self, robot, params, template, frames):
        from scipy.interpolate import CubicSpline
        self.robot, self.params, self.frames = robot, params, frames
        self.splines = {}
        for name, points in template.items():
            shares, values = zip(*points)
            self.splines[name] = CubicSpline(shares, numpy.radians(values), bc_type='periodic')
        geometry = robot.geometry
        sole_z = -geometry['ankleHeight']
        self.heel_local = numpy.array([geometry['sole']['heel'], 0.0, sole_z])
        self.ball_local = numpy.array([geometry['mtp'][2], 0.0, sole_z])
        self.tip_local = numpy.array([geometry['sole']['toe'] - geometry['mtp'][2], 0.0, -geometry['mtp'][1]])
        self.offsets = {'right': 0.0, 'left': 0.5}
        half = params.get('footLateral', geometry['pelvisHalfWidth'])
        self.lateral = {'right': -half, 'left': half}
        self.foot_frame = {side: robot.frame[f'{side}_foot'] for side in SIDES}
        self.toes_frame = {side: robot.frame[f'{side}_toes'] for side in SIDES}
        names = ('hip_yaw', 'hip_roll', 'hip_pitch', 'knee_pitch', 'ankle_pitch', 'ankle_roll', 'toe_pitch')
        self.rows = [0, 1, 2] + [robot.index_q[f'{side}_{name}'] for side in ('right', 'left') for name in names]
        self.phases = numpy.arange(frames) / frames
        self.cycle = params['cycle']
        self.stride = params['speed'] * self.cycle

    def angle(self, name, share):
        return float(self.splines[name](share % 1.0))

    def state(self, leg_phase):
        params = self.params
        if leg_phase < params['heelContact']:
            return 'heel'
        if leg_phase < params['heelOff']:
            return 'flat'
        if leg_phase < params['stance']:
            return 'ball'
        return 'swing'

    def strike_x(self, side, phase):
        """x точки касания пяткой для текущей (или последней) опоры ноги; правая касается в 0."""
        offset = self.offsets[side]
        return offset * self.stride if phase >= offset else (offset - 1.0) * self.stride

    def anchors(self, phase):
        result = {}
        for side in SIDES:
            heel = numpy.array([self.strike_x(side, phase), self.lateral[side], 0.0])
            if (phase - self.offsets[side]) % 1.0 >= self.params['stance']:
                result[side] = {'next': heel + numpy.array([self.stride, 0.0, 0.0])}
            else:
                ankle = heel - self.heel_local
                result[side] = {'heel': heel, 'ankle': ankle, 'ball': ankle + self.ball_local}
        return result

    def pressure_path(self):
        """Центр давления вдоль хода: от пятки к пальцам опорной стопы, в двойной опоре — между стопами по весам."""
        params, profile = self.params, self.params['copProfile']
        path = numpy.zeros((self.frames, 2))
        for index, phase in enumerate(self.phases):
            weights = walk_weights(phase, params)
            for side in SIDES:
                share = min((phase - self.offsets[side]) % 1.0, params['stance']) / params['stance']
                along = float(numpy.interp(share, [point[0] for point in profile], [point[1] for point in profile]))
                path[index] += weights[side] * numpy.array([self.strike_x(side, phase) + along,
                                                            self.lateral[side] * params['copLateral']])
        return path

    def pendulum(self, values, trend):
        """Центр масс перевёрнутого маятника над периодическим центром давления (по гармоникам)."""
        omega2 = 9.81 / self.params['comHeight']
        spectrum = numpy.fft.rfft(values - trend)
        frequency = 2 * math.pi * numpy.arange(len(spectrum)) / self.cycle
        return numpy.fft.irfft(spectrum * omega2 / (frequency ** 2 + omega2), self.frames) + trend

    def set_upper(self, q, phase):
        robot, params = self.robot, self.params
        yaw = math.radians(params['pelvisYawDeg']) * math.cos(2 * math.pi * phase)
        roll = -math.radians(params['pelvisRollDeg']) * math.sin(2 * math.pi * phase)
        q[3:7] = pin.Quaternion(rotation_rpy(roll, 0.0, yaw)).coeffs()
        yaw_deg, roll_deg = math.degrees(yaw), math.degrees(roll)
        waist_yaw = -1.6 * yaw_deg  # корпус поворачивается навстречу тазу
        robot.set_joint(q, 'waist_yaw', waist_yaw)
        robot.set_joint(q, 'waist_roll', -roll_deg)
        robot.set_joint(q, 'waist_pitch', params['trunkLeanDeg'])
        robot.set_joint(q, 'neck_yaw', -(yaw_deg + waist_yaw))
        robot.set_joint(q, 'neck_pitch', -params['trunkLeanDeg'])
        swing = math.cos(2 * math.pi * phase)  # 1 — правая нога впереди
        elbow_mean, elbow_range = params['elbowDeg']
        for side, sign in (('left', 1.0), ('right', -1.0)):
            robot.set_joint(q, f'{side}_shoulder_pitch', params['armMeanDeg'] + sign * params['armSwingDeg'] * swing)
            robot.set_joint(q, f'{side}_shoulder_roll', 6.0)
            robot.set_joint(q, f'{side}_elbow_pitch', elbow_mean + sign * elbow_range / 2 * swing)
            robot.set_joint(q, f'{side}_forearm_roll', 85.0)
            robot.set_joint(q, f'{side}_hand_grip', 20.0)

    def residuals(self, q, phase, anchors, center_target, toe_start):
        robot, params, data = self.robot, self.params, self.robot.data
        pin.framesForwardKinematics(robot.model, data, q)
        index_q = robot.index_q
        values = []
        for side in SIDES:
            leg_phase = (phase - self.offsets[side]) % 1.0
            kind = self.state(leg_phase)
            foot = data.oMf[self.foot_frame[side]]
            for name in ('hip_pitch', 'knee_pitch', 'ankle_pitch'):
                values.append(q[index_q[f'{side}_{name}']] - self.angle(name, leg_phase))
            twist = params.get('swingTwistWeight', 0.3) if kind == 'swing' else 0.3
            for name in ('hip_yaw', 'hip_roll', 'ankle_roll'):
                values.append(twist * q[index_q[f'{side}_{name}']])
            values.append(30.0 * max(math.radians(params['minKneeDeg']) - q[index_q[f'{side}_knee_pitch']], 0.0))
            values.append(30.0 * max(q[index_q[f'{side}_ankle_pitch']] - math.radians(params['maxDorsiDeg']), 0.0))
            if kind == 'swing':
                values.append(100.0 * (foot.translation[1] - self.lateral[side]))
                share = (leg_phase - params['stance']) / params['toeRelease']
                values.append(3.0 * (q[index_q[f'{side}_toe_pitch']] - toe_start[side] * (1 - smooth(min(share, 1.0)))))
                late = max((leg_phase - params['landingStart']) / (1.0 - params['landingStart']), 0.0)
                heel = foot.act(self.heel_local)
                values.extend(300.0 * late ** 2 * (heel - anchors[side]['next']))
                tip = data.oMf[self.toes_frame[side]].act(self.tip_local)
                rise = params.get('clearanceRamp', 0.0)
                lift = min((leg_phase - params['stance']) / rise, 1.0) if rise else 1.0  # после отрыва — постепенно
                for point in (heel[2], tip[2]):
                    values.append(300.0 * max(params['clearance'] * lift * (1 - late) - point, 0.0))
                continue
            values.extend(20.0 * (foot.rotation[:, 1] - numpy.array([0.0, 1.0, 0.0])))  # стопа без крена и поворота
            if kind == 'heel':
                values.extend(300.0 * (foot.act(self.heel_local) - anchors[side]['heel']))
                values.append(3.0 * q[index_q[f'{side}_toe_pitch']])
            elif kind == 'flat':
                values.extend(300.0 * (foot.translation - anchors[side]['ankle']))
                values.append(20.0 * foot.rotation[2, 0])
                values.append(3.0 * q[index_q[f'{side}_toe_pitch']])
            else:
                values.extend(300.0 * (foot.act(self.ball_local) - anchors[side]['ball']))
                values.append(20.0 * data.oMf[self.toes_frame[side]].rotation[2, 0])  # пальцы лежат на полу
                if 'minToeDeg' in params:  # разгибание пальцев не больше заданного: тогда пятка поднимается меньше
                    values.append(30.0 * max(math.radians(params['minToeDeg']) - q[index_q[f'{side}_toe_pitch']], 0.0))
        if params.get('trackBase'):  # центр масс = таз + смещение из прошлого решения: конечности его не подгоняют
            center = q[0:3] + self.offset[int(round(phase * self.frames)) % self.frames]
        else:
            center = pin.centerOfMass(robot.model, data, q)
        values.append(100.0 * (center[1] - center_target[1]))
        values.append(params['comWeight'] * (center[0] - center_target[0]))
        if len(center_target) > 2 and params.get('comHeightWeight'):
            values.append(params['comHeightWeight'] * (center[2] - center_target[2]))
        return numpy.array(values)

    def solve(self, q, *args):
        """Гаусс — Ньютон с численной матрицей Якоби по положению таза и суставам ног."""
        rows = self.rows
        for _ in range(40):
            base = self.residuals(q, *args)
            jacobian = numpy.zeros((len(base), len(rows)))
            for column, row in enumerate(rows):
                saved = q[row]
                q[row] = saved + 1e-7
                jacobian[:, column] = (self.residuals(q, *args) - base) / 1e-7
                q[row] = saved
            step = numpy.linalg.solve(jacobian.T @ jacobian + 1e-8 * numpy.eye(len(rows)), -jacobian.T @ base)
            length = numpy.linalg.norm(step)
            if length > 0.2:
                step *= 0.2 / length
            q[rows] += step
            if length < 1e-8:
                break
        return q

    def contact_error(self, q, phase, anchors):
        """Наибольшее отклонение опорной точки стопы от следа, м."""
        data = self.robot.data
        pin.framesForwardKinematics(self.robot.model, data, q)
        worst = 0.0
        for side in SIDES:
            kind = self.state((phase - self.offsets[side]) % 1.0)
            foot = data.oMf[self.foot_frame[side]]
            if kind == 'heel':
                worst = max(worst, numpy.linalg.norm(foot.act(self.heel_local) - anchors[side]['heel']))
            elif kind == 'flat':
                worst = max(worst, numpy.linalg.norm(foot.translation - anchors[side]['ankle']))
            elif kind == 'ball':
                worst = max(worst, numpy.linalg.norm(foot.act(self.ball_local) - anchors[side]['ball']))
        return worst

    def build(self, correction):
        """Кадры цикла. correction — добавка к x центра масс маятника (уточнение по обратной динамике)."""
        path = self.pressure_path()
        trend = self.stride * self.phases
        center = numpy.stack([self.pendulum(path[:, 0], trend) + correction, self.pendulum(path[:, 1], 0.0)], axis=1)
        configurations, worst = self.solve_frames(center)
        return configurations, path, worst

    def solve_frames(self, center):
        """Кадры цикла при заданном пути центра масс (по кадрам: x, y и, если задано, z)."""
        robot, params, frames = self.robot, self.params, self.frames
        q = robot.neutral()
        q[2] = robot.geometry['hipHeight'] - 0.03
        for side in SIDES:
            for name in ('hip_pitch', 'knee_pitch', 'ankle_pitch'):
                q[robot.index_q[f'{side}_{name}']] = self.angle(name, -self.offsets[side])
        toe_start = {side: 0.0 for side in SIDES}
        configurations, worst = [], 0.0
        for repeat in range(2):  # первый проход цикла — выход на установившееся решение
            for index, phase in enumerate(self.phases):
                q = q.copy()
                self.set_upper(q, phase)
                anchors = self.anchors(phase)
                q = self.solve(q, phase, anchors, center[index], toe_start)
                for side in SIDES:  # угол пальцев при отрыве — начало их возврата в переносе
                    leg_phase = (phase - self.offsets[side]) % 1.0
                    if params['stance'] - 1.0 / frames <= leg_phase < params['stance']:
                        toe_start[side] = q[robot.index_q[f'{side}_toe_pitch']]
                if repeat == 1:
                    configurations.append(q.copy())
                    worst = max(worst, self.contact_error(q, phase, anchors))
        return configurations, worst


def walk(robot, frames=200, template=None):
    params = WALK
    builder = WalkBuilder(robot, params, template or GAIT_TEMPLATE, frames)
    cycle, stride = builder.cycle, builder.stride
    contacts = [walk_weights(phase, params) for phase in builder.phases]
    phases = []
    for phase in builder.phases:
        if phase < params['heelRocker']:
            phases.append('двойная опора, вес на правую')
        elif phase < 0.5:
            phases.append('опора на правую, левая в переносе')
        elif phase < 0.5 + params['heelRocker']:
            phases.append('двойная опора, вес на левую')
        else:
            phases.append('опора на левую, правая в переносе')
    note = (f'Скорость {params["speed"]:.2f} м/с, двойной шаг {stride:.2f} м за {cycle:.2f} с '
            f'({120 / cycle:.0f} шагов в минуту)').replace('.', ',') + '.'
    method = [
        'Стопа в опоре не скользит: касание пяткой, перекат на всю стопу, подъём пятки с поворотом вокруг головок '
        'плюсневых костей, пальцы стопы остаются на опоре.',
        'Углы бедра, колена и голеностопа стремятся к шаблону нормальной походки человека; положение таза и суставы '
        'ног находятся для каждого кадра наименьшими квадратами вместе с условиями опоры и положением центра масс.',
        'Центр масс идёт по модели перевёрнутого маятника над центром давления (от пятки к пальцам опорной стопы, в '
        'двойной опоре — между стопами); затем путь центра масс уточняется так, чтобы центр давления из обратной '
        'динамики совпал с заданным. Высота таза не задана — она следует из углов ног и следов стоп.',
        'Корпус поворачивается навстречу тазу, руки машут в противофазе ногам, голова смотрит вперёд.',
        'Моменты — обратная динамика (Pinocchio). Кинематика сглажена до 6 гармоник цикла, как фильтр 6 Гц в анализе '
        'походки. Полная реакция опоры — из изменения количества движения; в двойной опоре сила делится между стопами '
        'плавно по фазе шага.',
    ]
    correction = numpy.zeros(frames)
    omega2 = 9.81 / params['comHeight']
    for round_index in range(params['balanceRounds']):
        configurations, path, worst = builder.build(correction)
        motion = {'name': 'walk', 'title': 'Ходьба 0,93 м/с (3,35 км/ч)', 'note': note, 'method': method,
                  'cycle': cycle, 'advance': stride, 'configurations': configurations, 'contacts': contacts,
                  'phases': phases, 'ikError': worst, 'params': params}
        if round_index == params['balanceRounds'] - 1:
            break
        # центр давления из обратной динамики против заданного: сдвиг центра масс по уравнению маятника
        results = dynamics(robot, motion)
        actual = numpy.zeros(frames)
        for index, result in enumerate(results):
            vertical = {side: wrench[2] for side, wrench in result['wrenches'].items()}
            actual[index] = sum(vertical[side] * result['cops'][side][0] for side in vertical) / sum(vertical.values())
        spectrum = numpy.fft.rfft(actual - path[:, 0])
        spectrum[HARMONICS + 1:] = 0
        frequency = 2 * math.pi * numpy.arange(len(spectrum)) / cycle
        correction = correction - numpy.fft.irfft(spectrum * omega2 / (omega2 + frequency ** 2), frames)
    return motion


# ---------------------------------------------------------------- общее для приседаний и бега

def set_upper(robot, q, angles):
    """Корпус, шея и руки: angles — {имя сустава без стороны или с ней: градусы}; руки симметричны, если без стороны."""
    for name, value in angles.items():
        if name in robot.index_q:
            robot.set_joint(q, name, value)
        else:
            for side in SIDES:
                robot.set_joint(q, f'{side}_{name}', value)


def center_of_mass(robot, q):
    return pin.centerOfMass(robot.model, robot.data, q).copy()


# ---------------------------------------------------------------- приседания

SQUAT = {
    'cycle': 3.2,          # с: стоит 0,3 — вниз 1,2 — внизу 0,2 — вверх 1,2 — стоит 0,3
    'pelvisPitchDeg': 50.0,  # наклон таза вперёд внизу
    'waistPitchDeg': 15.0,   # наклон корпуса в пояснице внизу
    'armDeg': 85.0,          # руки вперёд внизу (сгибание плеча)
    'comForward': 0.045,     # центр масс над стопой: впереди голеностопа, м
    'maxDorsiDeg': 19.0,     # тыльное сгибание в нижней точке (предел схемы 20°, запас на подбор таза)
    'standKneeDeg': 3.0,
}


def squat_profile(time, params):
    """Глубина приседа 0…1 по времени."""
    cycle = params['cycle']
    marks = [0.3, 1.5, 1.7, 2.9]
    if time < marks[0] or time >= marks[3]:
        return 0.0
    if time < marks[1]:
        return smooth((time - marks[0]) / (marks[1] - marks[0]))
    if time < marks[2]:
        return 1.0
    return 1.0 - smooth((time - marks[2]) / (marks[3] - marks[2])) if cycle else 0.0


def squat_pose(robot, params, depth, height, guess):
    """Поза при глубине depth и высоте таза height: таз по x подбирается так, чтобы центр масс был над стопой."""
    half = robot.geometry['pelvisHalfWidth']
    ankle_z = robot.geometry['ankleHeight']
    q = guess.copy()
    pitch = params['pelvisPitchDeg'] * depth
    waist = params['waistPitchDeg'] * depth
    lean = pitch + waist
    q[3:7] = pin.Quaternion(rotation_rpy(0.0, math.radians(pitch), 0.0)).coeffs()
    set_upper(robot, q, {'waist_pitch': waist, 'neck_pitch': -0.6 * lean, 'shoulder_pitch': params['armDeg'] * depth,
                         'shoulder_roll': 4.0, 'elbow_pitch': 10.0, 'forearm_roll': 85.0 * (1 - depth),
                         'hand_grip': 20.0})
    q[1], q[2] = 0.0, height
    error = 0.0
    for _ in range(5):
        for side, lateral in (('left', half), ('right', -half)):
            error = max(error, robot.solve_leg(q, side, pin.SE3(numpy.eye(3), numpy.array([0.0, lateral, ankle_z]))))
        shift = params['comForward'] - center_of_mass(robot, q)[0]
        q[0] += shift
        if abs(shift) < 1e-5:
            break
    for side, lateral in (('left', half), ('right', -half)):
        error = max(error, robot.solve_leg(q, side, pin.SE3(numpy.eye(3), numpy.array([0.0, lateral, ankle_z]))))
    return q, error


def squat(robot, frames=200):
    params = SQUAT
    thigh, shank = robot.geometry['thigh'], robot.geometry['shank']
    knee = math.radians(params['standKneeDeg'])
    top = robot.geometry['ankleHeight'] + math.sqrt(thigh ** 2 + shank ** 2 + 2 * thigh * shank * math.cos(knee)) - 0.003
    guess = robot.neutral()
    for side in SIDES:
        robot.set_joint(guess, f'{side}_knee_pitch', 10.0)
        robot.set_joint(guess, f'{side}_hip_pitch', 5.0)
    # нижняя точка: таз так низко, как позволяет тыльное сгибание голеностопа
    low, high = 0.35, top
    bottom_guess = guess.copy()
    for side in SIDES:
        robot.set_joint(bottom_guess, f'{side}_knee_pitch', 100.0)
        robot.set_joint(bottom_guess, f'{side}_hip_pitch', 90.0)
        robot.set_joint(bottom_guess, f'{side}_ankle_pitch', 15.0)
    for _ in range(30):
        middle = (low + high) / 2
        q, _ = squat_pose(robot, params, 1.0, middle, bottom_guess)
        if math.degrees(q[robot.index_q['right_ankle_pitch']]) > params['maxDorsiDeg']:
            low = middle
        else:
            high = middle
            bottom_guess = q
    bottom = high
    configurations, phases, worst = [], [], 0.0
    previous = guess
    for index in range(frames):
        time = index / frames * params['cycle']
        depth = squat_profile(time, params)
        q, error = squat_pose(robot, params, depth, top + (bottom - top) * depth, previous)
        worst = max(worst, error)
        configurations.append(q)
        previous = q
        if depth <= 1e-6:
            phases.append('стоит')
        elif depth >= 1 - 1e-6:
            phases.append('нижняя точка')
        else:
            phases.append('приседает' if time < 1.5 else 'встаёт')
    note = (f'Присед за {1.2:.1f} с и подъём за {1.2:.1f} с; таз опускается с {top:.2f} до {bottom:.2f} м. '
            'Глубину ограничивает тыльное сгибание голеностопа (предел схемы 20°).').replace('.', ',', 4)
    method = [
        'Стопы стоят на месте на ширине таза. Глубина приседа меняется плавно; таз наклоняется вперёд до 50°, '
        'корпус в пояснице ещё на 15°, руки уходят вперёд для равновесия.',
        'Таз по горизонтали подобран так, чтобы центр масс был над серединой стопы (4,5 см впереди голеностопа). '
        'Нижняя точка — самая низкая, при которой голеностоп не выходит за 19° тыльного сгибания (предел схемы 20°).',
        'Моменты — обратная динамика (Pinocchio); вес делится между стопами поровну.',
    ]
    return {'name': 'squat', 'title': 'Приседания', 'note': note, 'method': method, 'cycle': params['cycle'], 'advance': 0.0,
            'configurations': configurations, 'contacts': [{'left': 0.5, 'right': 0.5} for _ in range(frames)],
            'phases': phases, 'ikError': worst, 'params': params, 'harmonics': 8,
            'extra': {'pelvisTop': round(top, 4), 'pelvisBottom': round(bottom, 4)}}


# ---------------------------------------------------------------- бег

# Углы ноги при беге по фазе её шага (0 — касание пяткой), °, — шаблон, как у ходьбы. Опорные точки — по
# описаниям бега трусцой (docs/ROBOT_SQUAT_RUN.md): колено при касании около 13°, в опоре сгибается ещё на
# 25–30°, в переносе — до 90°; бедро — угол к тазу робота (таз не наклонён вперёд), то есть ближе к углу
# бедра к вертикали.
RUN_TEMPLATE = {
    'hip_pitch': [(0.00, 28), (0.06, 25), (0.17, 8), (0.30, -14), (0.36, -18), (0.42, -15), (0.55, 0), (0.70, 22),
                  (0.82, 34), (0.92, 32), (1.00, 28)],
    'knee_pitch': [(0.00, 12), (0.07, 30), (0.15, 40), (0.25, 30), (0.35, 18), (0.42, 40), (0.50, 70), (0.62, 90),
                   (0.75, 75), (0.88, 30), (0.96, 12), (1.00, 12)],
    'ankle_pitch': [(0.00, 6), (0.04, 2), (0.10, 12), (0.18, 16), (0.26, 10), (0.35, -20), (0.42, -18), (0.55, -2),
                    (0.75, 6), (0.90, 6), (1.00, 6)],
}

RUN = {
    'speed': 3.0,         # м/с (10,8 км/ч)
    'cycle': 0.72,        # с, двойной шаг (167 шагов в минуту)
    'contact': 0.25,      # с, опора одной ноги
    'comMid': 0.92,       # м, центр масс в середине опоры — начальное значение, уточняется по шаблону
    # центр давления по стопе (доля опоры, м от пятки): касание пяткой, перекат, к головкам плюсневых костей
    # (0,157 м от пятки) к отрыву
    'copProfile': [(0.0, 0.03), (0.15, 0.07), (0.50, 0.125), (0.80, 0.145), (1.0, 0.152)],
    'forceShape': 0.7,    # вертикальная сила ∝ sin^0,7: нарастает быстрее полусинуса
    'forceSkew': 0.75,    # пик силы на 40 % опоры, а не в середине
    'heelContactShare': 0.12,  # доля опоры: стопа поворачивается вокруг пятки
    'heelOffShare': 0.45,      # доля опоры: с этого момента пятка может подниматься
    'landingStart': 0.92,  # фаза ноги: с неё пятка подводится к точке касания
    'swingTwistWeight': 1.0,  # нога в переносе не поворачивается и не отводится без нужды
    'toeRelease': 0.10,
    'clearance': 0.015,
    'clearanceRamp': 0.08,  # фаза ноги: за это время после отрыва стопа поднимается до просвета
    'minKneeDeg': 4.0,
    'maxDorsiDeg': 18.0,  # с запасом до предела 20°: сглаживание добавляет 2–3°
    'minToeDeg': -55.0,   # разгибание пальцев при отрыве
    'footLateral': 0.06,  # м: стопы ближе к средней линии, чем тазобедренные
    'comWeight': 100.0,
    'comHeightWeight': 100.0,
    'sway': 0.008,
    'pelvisYawDeg': 6.0,
    'pelvisRollDeg': 4.0,
    'trunkLeanDeg': 4.0,
    'trunkInertia': 3.0,  # кг·м², верхняя часть тела относительно поясницы (для уравновешивания)
    'trunkRollInertia': 3.0,  # то же для наклона вбок
    'sideBalance': True,  # уравновешивать и вбок (наклон корпуса в сторону)
    'armBalance': True,   # мах рук гасит момент вокруг вертикали (свободный момент на стопе)
    'armHarmonics': 8,    # до какой гармоники цикла меняется мах рук
    'armAbductionDeg': 8.0,  # отведение рук в среднем
    'sideBand': 0.015,    # м: центр давления поперёк может отходить от середины стопы на столько без поправки
    'balanceGain': 0.7,
    'balanceRounds': 4,
    'levelRounds': 2,
    'trackBase': True,
    'trackRounds': 2,
    'armSwingDeg': 30.0,  # начальный размах; уравновешивание его меняет
    'armMeanDeg': -5.0,   # среднее положение плеча: с размахом рук около ±53° не выходит за предел −60°
    'elbowDeg': (85.0, 20.0),
}


def cop_profile(params, share):
    profile = params['copProfile']
    return float(numpy.interp(share, [point[0] for point in profile], [point[1] for point in profile]))


def spring_step(params, mass_total, step_time, contact, start_velocity):
    """Центр масс за один шаг: в опоре вертикальная сила ∝ sin^power(π·u), u = (t/contact)^skew (при skew < 1
    пик раньше середины опоры), горизонтальная — вдоль линии от центра давления к центру масс; затем полёт.
    Интегрирование — от момента, где вертикальная скорость равна нулю; он подбирается так, чтобы за шаг
    (опора и полёт) высота центра масс вернулась к исходной. Возвращает функцию времени от касания."""
    gravity = 9.81
    power = params.get('forceShape', 1.0)
    skew = params.get('forceSkew', 1.0)
    samples = numpy.linspace(0.0, 1.0, 2001)
    shape = numpy.sin(math.pi * samples ** skew) ** power
    peak = mass_total * gravity * step_time / (contact * float(numpy.trapezoid(shape, samples)))

    def force_at(time):
        share = min(max(time / contact, 0.0), 1.0)
        return peak * math.sin(math.pi * share ** skew) ** power

    def derivative(time, state):
        x, z, vx, vz = state
        cop = cop_profile(params, min(max(time / contact, 0.0), 1.0))
        force = force_at(time)
        return numpy.array([vx, vz, force / mass_total * (x - cop) / z, force / mass_total - gravity])

    def integrate(middle):
        track = {}
        for direction, span in ((1, contact - middle), (-1, middle)):
            steps = max(int(400 * span / (contact / 2)), 10)
            dt = span / steps
            state = numpy.array([cop_profile(params, middle / contact), params['comMid'], start_velocity, 0.0])
            time = middle
            track[round(time, 9)] = state.copy()
            for _ in range(steps):
                h = direction * dt
                k1 = derivative(time, state)
                k2 = derivative(time + h / 2, state + h / 2 * k1)
                k3 = derivative(time + h / 2, state + h / 2 * k2)
                k4 = derivative(time + h, state + h * k3)
                state = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                time += h
                track[round(time, 9)] = state.copy()
        times = numpy.array(sorted(track))
        return times, numpy.array([track[time] for time in times])
    flight = step_time - contact

    def closure(middle):  # за шаг (опора + полёт) высота центра масс должна вернуться к исходной
        times, states = integrate(middle)
        return states[-1][1] - states[0][1] + states[-1][3] * flight - gravity * flight ** 2 / 2
    low, high = 0.2 * contact, 0.8 * contact
    low_value = closure(low)
    for _ in range(40):
        middle = (low + high) / 2
        value = closure(middle)
        if (value > 0) == (low_value > 0):
            low, low_value = middle, value
        else:
            high = middle
    times, states = integrate((low + high) / 2)
    takeoff = states[-1]

    def at(time):
        """Положение центра масс (x от пятки опорной стопы, z) за шаг, time от касания, 0…step_time."""
        if time <= contact:
            return numpy.array([numpy.interp(time, times, states[:, 0]), numpy.interp(time, times, states[:, 1])])
        late = time - contact
        return numpy.array([takeoff[0] + takeoff[2] * late, takeoff[1] + takeoff[3] * late - gravity * late ** 2 / 2])
    advance = takeoff[0] - states[0][0] + takeoff[2] * flight
    return at, advance, states[0], takeoff, peak


class RunBuilder(WalkBuilder):
    """Бег: те же условия, что у ходьбы (шаблон углов, стопа в опоре не скользит), но центр масс задан по
    x и по высоте моделью «пружинной ноги» с полётом, а корпус наклоняется для равновесия момента количества
    движения."""

    def __init__(self, robot, params, template, frames):
        super().__init__(robot, params, template, frames)
        self.trunk = numpy.zeros(frames)  # добавка к наклону корпуса вперёд, °
        self.trunk_roll = numpy.zeros(frames)  # добавка к наклону корпуса вбок (угол waist_roll), °
        self.arm_swing = numpy.zeros(frames)  # добавка к маху рук в плече: левая вперёд, правая назад, °
        self.offset = numpy.tile([0.0, 0.0, 0.08], (frames, 1))  # центр масс относительно таза

    def solve_tracked(self, targets):
        """Кадры, у которых центр масс идёт по targets; смещение центра масс от таза уточняется повторами."""
        for _ in range(self.params['trackRounds']):
            configurations, worst = self.solve_frames(targets)
            for index, q in enumerate(configurations):
                self.offset[index] = center_of_mass(self.robot, q) - q[0:3]
        return self.solve_frames(targets)

    def set_upper(self, q, phase):
        robot, params = self.robot, self.params
        index = int(round(phase * self.frames)) % self.frames
        stance = params['stance']
        yaw = math.radians(params['pelvisYawDeg']) * math.cos(2 * math.pi * (phase - stance / 2 + 0.25))
        roll = -math.radians(params['pelvisRollDeg']) * math.sin(2 * math.pi * (phase - stance / 2 + 0.25))
        q[3:7] = pin.Quaternion(rotation_rpy(roll, 0.0, yaw)).coeffs()
        lean = params['trunkLeanDeg'] + self.trunk[index]
        set_upper(robot, q, {'waist_yaw': -1.6 * math.degrees(yaw), 'waist_roll': -math.degrees(roll) + self.trunk_roll[index],
                             'waist_pitch': lean, 'neck_yaw': 0.6 * math.degrees(yaw), 'neck_pitch': -lean,
                             'forearm_roll': 70.0, 'hand_grip': 40.0})
        elbow_mean, elbow_range = params['elbowDeg']
        swing = math.sin(2 * math.pi * (phase - stance / 2))
        for side, sign in (('left', 1.0), ('right', -1.0)):  # рука вперёд вместе с противоположной ногой
            robot.set_joint(q, f'{side}_shoulder_pitch',
                            params['armMeanDeg'] - sign * params['armSwingDeg'] * swing + sign * self.arm_swing[index])
            robot.set_joint(q, f'{side}_elbow_pitch', elbow_mean - sign * elbow_range / 2 * swing)
            robot.set_joint(q, f'{side}_shoulder_roll', params['armAbductionDeg'])


def run(robot, frames=200, template=None):
    params = dict(RUN)
    params['stance'] = params['contact'] / params['cycle']
    params['heelContact'] = params['heelContactShare'] * params['stance']
    params['heelOff'] = params['heelOffShare'] * params['stance']
    mass_total = pin.computeTotalMass(robot.model)
    cycle, speed, contact = params['cycle'], params['speed'], params['contact']
    step_time, stance = cycle / 2, params['stance']
    stride = speed * cycle
    step = stride / 2
    builder = RunBuilder(robot, params, template or RUN_TEMPLATE, frames)
    times = builder.phases * cycle

    def spring_targets():
        # скорость в середине опоры, при которой шаг равен step
        low, high = speed * 0.7, speed * 1.3
        for _ in range(50):
            middle = (low + high) / 2
            if spring_step(params, mass_total, step_time, contact, middle)[1] < step:
                low = middle
            else:
                high = middle
        at, advance, touchdown, takeoff, peak = spring_step(params, mass_total, step_time, contact, (low + high) / 2)
        targets = numpy.zeros((frames, 3))
        for index, time in enumerate(times):  # пятка правой при касании в x = 0, левой — в x = step
            heel_x, local = (0.0, time) if time < step_time else (step, time - step_time)
            x, z = at(local)
            phase = time / cycle
            targets[index] = [heel_x + x, -params['sway'] * math.cos(2 * math.pi * (phase - stance / 2)), z]
        return targets, peak, touchdown
    # высота центра масс: сначала без условия на высоту (её даёт шаблон углов), затем модель сдвигается к ней
    height_weight = params['comHeightWeight']
    for _ in range(params['levelRounds']):
        targets, peak, touchdown = spring_targets()
        params['comHeightWeight'] = 0.0
        configurations, worst = builder.solve_tracked(targets)
        params['comHeightWeight'] = height_weight
        level = numpy.mean([center_of_mass(robot, q)[2] for q in configurations])
        params['comMid'] += level - float(targets[:, 2].mean())
    targets, peak, touchdown = spring_targets()

    contacts, phases = [], []
    for phase in builder.phases:
        right = 1.0 if phase < stance else 0.0
        left = 1.0 if 0.5 <= phase < 0.5 + stance else 0.0
        contacts.append({'right': right, 'left': left})
        phases.append('опора на правую' if right else ('опора на левую' if left else 'полёт'))
    pressure = numpy.full(frames, numpy.nan)  # центр давления, заложенный в модель центра масс (мир ROS, x)
    pressure_side = numpy.full(frames, numpy.nan)  # поперёк: под серединой опорной стопы (y)
    for index, time in enumerate(times):
        local = time if time < step_time else time - step_time
        if local < contact:
            pressure[index] = (0.0 if time < step_time else step) + cop_profile(params, local / contact)
            pressure_side[index] = builder.lateral['right' if time < step_time else 'left']
    balance, balance_side, balance_yaw = [], [], []
    arm_columns = {f'{side}_shoulder_pitch': robot.index_v[f'{side}_shoulder_pitch'] for side in SIDES}
    motion = {'configurations': None, 'cycle': cycle, 'advance': stride, 'harmonics': 8}
    # путь центра масс без высоких гармоник — тот, что увидит обратная динамика после сглаживания
    smooth_targets = targets.copy()
    for axis, trend in ((0, stride * builder.phases), (2, 0.0)):
        spectrum = numpy.fft.rfft(targets[:, axis] - trend)
        spectrum[motion['harmonics'] + 1:] = 0
        smooth_targets[:, axis] = numpy.fft.irfft(spectrum, frames) + trend

    def snapped(configurations):
        """Сглаженные кадры, в которых таз сдвинут так, что центр масс точно идёт по сглаженному пути: иначе
        миллиметровые расхождения на высоких гармониках дают ложные скачки реакции опоры."""
        result = configurations
        for _ in range(3):
            motion['configurations'] = result
            result = filtered(robot, motion)
            for index, q in enumerate(result):
                center = center_of_mass(robot, q)
                q[0] += smooth_targets[index, 0] - center[0]
                q[2] += smooth_targets[index, 2] - center[2]
        return result
    for round_index in range(params['balanceRounds'] + 1):
        configurations, worst = builder.solve_tracked(targets)
        configurations = snapped(configurations)
        if round_index == params['balanceRounds']:
            break
        # корпус наклоняется так, чтобы момент количества движения (ось поперёк) менялся, как требует
        # заложенный центр давления; в полёте — не менялся
        motion['configurations'] = configurations
        smoothed = filtered(robot, motion)
        velocities, accelerations = derivatives(robot, motion, smoothed)
        error = numpy.zeros(frames)  # вокруг поперечной оси (наклон вперёд-назад)
        error_side = numpy.zeros(frames)  # вокруг продольной оси (наклон вбок)
        error_yaw = numpy.zeros(frames)  # вокруг вертикали: свободный момент, который должна дать стопа
        swing_effect = []
        for index, (q, v, a) in enumerate(zip(smoothed, velocities, accelerations)):
            # момент количества движения вокруг вертикали от маха рук (на 1 рад/с) — по центроидальной матрице
            centroidal = pin.computeCentroidalMap(robot.model, robot.data, q)
            swing_effect.append(centroidal[5, arm_columns['left_shoulder_pitch']]
                                - centroidal[5, arm_columns['right_shoulder_pitch']])
            pin.computeCentroidalMomentumTimeVariation(robot.model, robot.data, q, v, a)
            center = robot.data.com[0]
            force = robot.data.dhg.linear + mass_total * numpy.array([0.0, 0.0, 9.81])
            wanted = wanted_side = wanted_yaw = 0.0
            if not numpy.isnan(pressure[index]):  # момент реакции относительно центра масс, центр давления на полу
                wanted = -center[2] * force[0] - (pressure[index] - center[0]) * force[2]
                # поперёк центр давления может гулять по ширине стопы ±sideBand; поправляется только выход за это
                actual = center[1] + (robot.data.dhg.angular[0] - center[2] * force[1]) / force[2]
                band = params['sideBand']
                target = min(max(actual, pressure_side[index] - band), pressure_side[index] + band)
                wanted_side = (target - center[1]) * force[2] + center[2] * force[1]
                # вокруг вертикали — только момент силы, приложенной в центре давления, без свободного момента
                wanted_yaw = (pressure[index] - center[0]) * force[1] - (target - center[1]) * force[0]
            error[index] = robot.data.dhg.angular[1] - wanted
            error_side[index] = robot.data.dhg.angular[0] - wanted_side
            error_yaw[index] = robot.data.dhg.angular[2] - wanted_yaw
        balance.append(float(numpy.abs(error).max()))
        balance_side.append(float(numpy.abs(error_side).max()))
        balance_yaw.append(float(numpy.abs(error_yaw).max()))
        frequency = 2 * math.pi * numpy.arange(frames // 2 + 1) / cycle

        def trunk_step(values, inertia, last=8):
            """Добавка к углу (корпуса или рук), при которой изменение момента количества движения гасит ошибку;
            inertia — момент количества движения на 1 рад/с со знаком."""
            spectrum = numpy.fft.rfft(values)
            spectrum[0] = 0.0
            spectrum[1:] = spectrum[1:] / (inertia * frequency[1:] ** 2)
            spectrum[last + 1:] = 0.0
            return math.degrees(1.0) * params['balanceGain'] * numpy.fft.irfft(spectrum, frames)
        builder.trunk += trunk_step(error, params['trunkInertia'])
        if params['sideBalance']:  # ось waist_roll направлена назад (−x), поэтому знак обратный
            builder.trunk_roll -= trunk_step(error_side, params['trunkRollInertia'])
        if params['armBalance']:  # мах рук вперёд-назад гасит момент вокруг вертикали
            builder.arm_swing += trunk_step(error_yaw, float(numpy.mean(swing_effect)), params['armHarmonics'])
    centers = numpy.array([center_of_mass(robot, q) for q in configurations])
    note = (f'Скорость {speed:.1f} м/с ({speed * 3.6:.1f} км/ч), двойной шаг {stride:.2f} м за {cycle:.2f} с '
            f'({120 / cycle:.0f} шагов в минуту), опора {contact:.2f} с, полёт {step_time - contact:.2f} с'.replace('.', ',') + '.')
    method = [
        'Углы бедра, колена и голеностопа стремятся к шаблону бега человека; положение таза и суставы ног '
        'находятся для каждого кадра наименьшими квадратами вместе с условиями опоры и путём центра масс.',
        'Путь центра масс — модель «пружинной ноги»: в опоре вертикальная сила растёт и спадает полусинусом (пик '
        f'{peak / (mass_total * 9.81):.2f} веса тела), горизонтальная направлена вдоль линии от центра давления к центру '
        'масс; в полёте центр масс летит по параболе. Средняя высота центра масс — та, что даёт шаблон углов.'
        .replace('.', ',', 1),
        'Стопа касается опоры пяткой, перекатывается на всю стопу, затем поднимается пятка — стопа поворачивается '
        'вокруг головок плюсневых костей, пальцы на опоре. Центр давления идёт от пятки к пальцам.',
        'Таз поворачивается на ±6°, корпус наклонён вперёд на 4° и дополнительно наклоняется так, чтобы '
        'уравновесить момент количества движения; руки согнуты в локтях около 85° и машут на ±30°.',
        'Моменты — обратная динамика (Pinocchio). В полёте реакций нет: моменты в суставах посчитаны для свободно '
        'летящего тела (ускорение таза — из уравнений движения, а не из кинематики). Кинематика сглажена до 8 '
        'гармоник цикла (11 Гц).',
    ]
    return {'name': 'run', 'title': 'Бег 3,0 м/с (10,8 км/ч)', 'note': note, 'method': method, 'cycle': cycle,
            'advance': stride, 'configurations': configurations, 'contacts': contacts, 'phases': phases,
            'ikError': worst, 'params': params, 'harmonics': 8,
            'extra': {'balanceErrorNm': [round(value, 1) for value in balance],
                      'trunkPitchDeg': [round(float(builder.trunk.min()), 1), round(float(builder.trunk.max()), 1)],
                      'balanceSideErrorNm': [round(value, 1) for value in balance_side],
                      'balanceYawErrorNm': [round(value, 1) for value in balance_yaw],
                      'armSwingDeg': [round(float(builder.arm_swing.min()), 1), round(float(builder.arm_swing.max()), 1)],
                      'trunkRollDeg': [round(float(builder.trunk_roll.min()), 1), round(float(builder.trunk_roll.max()), 1)],
                      'peakForceBW': round(peak / (mass_total * 9.81), 3), 'touchdownSpeed': round(float(touchdown[2]), 3),
                      'comMid': round(float(params['comMid']), 4),
                      'comTarget': [round(float(targets[:, 2].min()), 4), round(float(targets[:, 2].max()), 4)],
                      'comError': round(float(numpy.abs(centers - targets)[:, [0, 2]].max()), 4)}}


# ---------------------------------------------------------------- динамика

HARMONICS = 6  # фильтр кинематики перед обратной динамикой: 6 гармоник цикла (6 Гц при цикле 1 с)


def filtered(robot, motion):
    """Углы суставов и положение таза без высоких гармоник (как фильтр 6–10 Гц в анализе походки)."""
    configurations = numpy.array(motion['configurations'])
    count = len(configurations)
    trend = numpy.arange(count) / count * motion['advance']
    result = configurations.copy()
    columns = [0, 1, 2] + [robot.index_q[name] for name in robot.joint_names]
    for column in columns:
        values = configurations[:, column] - (trend if column == 0 else 0.0)
        spectrum = numpy.fft.rfft(values)
        spectrum[motion.get('harmonics', HARMONICS) + 1:] = 0
        result[:, column] = numpy.fft.irfft(spectrum, count) + (trend if column == 0 else 0.0)
    return [row for row in result]


def derivatives(robot, motion, configurations=None):
    configurations = configurations if configurations is not None else motion['configurations']
    count = len(configurations)
    step = motion['cycle'] / count

    def at(index):
        q = configurations[index % count].copy()
        q[0] += motion['advance'] * (index // count)
        return q
    velocities, accelerations = [], []
    for index in range(count):
        before, now, after = at(index - 1), at(index), at(index + 1)
        forward = pin.difference(robot.model, now, after)
        backward = pin.difference(robot.model, before, now)
        velocities.append((forward + backward) / (2 * step))
        accelerations.append((forward - backward) / step ** 2)
    return velocities, accelerations


def dynamics(robot, motion):
    """Обратная динамика. Полная реакция опоры — из изменения количества движения; сила делится между стопами
    по весам фазы, центры давления — ближайшие к опорным точкам стоп при равновесии моментов."""
    model, data = robot.model, robot.data
    smoothed = filtered(robot, motion)
    velocities, accelerations = derivatives(robot, motion, smoothed)
    mtp_forward = robot.geometry['mtp'][2]
    heel_back = robot.geometry['sole']['heel']
    mass = pin.computeTotalMass(model)
    gravity = numpy.array([0.0, 0.0, -9.81])
    result = []
    for q, v, a, weights in zip(smoothed, velocities, accelerations, motion['contacts']):
        loaded = [side for side in SIDES if weights[side] > 1e-6]
        if not loaded:  # полёт: таз движется по уравнениям свободного тела, реакций нет
            inertia = pin.crba(model, data, q)
            inertia = numpy.triu(inertia) + numpy.triu(inertia, 1).T
            bias = pin.nonLinearEffects(model, data, q, v)
            base = -numpy.linalg.solve(inertia[:6, :6], inertia[:6, 6:] @ a[6:] + bias[:6])
            joint_tau = inertia[6:, :6] @ base + inertia[6:, 6:] @ a[6:] + bias[6:]
            result.append({'tau': joint_tau, 'wrenches': {}, 'cops': {}, 'frames': {}, 'v': v, 'residual': 0.0,
                           'flightBaseError': float(numpy.linalg.norm(base[:3] - a[:3]))})
            continue
        tau = pin.rnea(model, data, q, v, a).copy()
        pin.computeCentroidalMomentumTimeVariation(model, data, q, v, a)
        pin.framesForwardKinematics(model, data, q)
        pin.computeJointJacobians(model, data, q)
        center = data.com[0].copy()
        force_total = data.dhg.linear - mass * gravity
        moment_total = data.dhg.angular.copy()  # о центре масс
        forces = {side: weights[side] * force_total for side in loaded}
        # опорная точка стопы: середина между пяткой и головками плюсневых, на полу
        nominal = {}
        for side in loaded:
            foot = data.oMf[robot.frame[f'{side}_foot']]
            point = foot.act(numpy.array([(heel_back + mtp_forward) / 2, 0.0, -robot.geometry['ankleHeight']]))
            point[2] = 0.0
            nominal[side] = point
        rest = moment_total - sum(numpy.cross(nominal[side] - center, forces[side]) for side in loaded)
        # смещения центров давления δ: Σ δy·Fz = rest_x, Σ −δx·Fz = rest_y; минимум Σ |δ|²/w
        matrix = numpy.zeros((2, 2 * len(loaded)))
        scale = numpy.zeros(2 * len(loaded))
        for index, side in enumerate(loaded):
            vertical = forces[side][2]
            matrix[0, 2 * index + 1] = vertical
            matrix[1, 2 * index] = -vertical
            scale[2 * index: 2 * index + 2] = math.sqrt(weights[side])
        scaled = matrix * scale
        shift = scale * (scaled.T @ numpy.linalg.solve(scaled @ scaled.T + 1e-9 * numpy.eye(2), rest[:2]))
        cops, wrenches, frames, jacobians = {}, {}, {}, {}
        twist = rest[2]
        for index, side in enumerate(loaded):
            delta = numpy.array([shift[2 * index], shift[2 * index + 1], 0.0])
            cops[side] = nominal[side] + delta
            twist -= (numpy.cross(delta, forces[side]))[2]
        for side in loaded:
            foot = data.oMf[robot.frame[f'{side}_foot']]
            along = (foot.rotation.T @ (cops[side] - foot.translation))[0]
            frames[side] = 'toes' if along > mtp_forward else 'foot'
            link = data.oMf[robot.frame[f'{side}_{frames[side]}']]
            moment = numpy.array([0.0, 0.0, weights[side] * twist]) + numpy.cross(cops[side] - link.translation, forces[side])
            wrenches[side] = numpy.concatenate([forces[side], moment])
            jacobians[side] = pin.getFrameJacobian(model, data, robot.frame[f'{side}_{frames[side]}'], pin.LOCAL_WORLD_ALIGNED)
        residual = tau[:6].copy()
        joint_tau = tau[6:].copy()
        for side in loaded:
            residual -= jacobians[side][:, :6].T @ wrenches[side]
            joint_tau -= jacobians[side][:, 6:].T @ wrenches[side]
        result.append({'tau': joint_tau, 'wrenches': wrenches, 'cops': cops, 'frames': frames, 'v': v,
                       'residual': float(numpy.abs(residual).max())})
    return result


# ---------------------------------------------------------------- вывод

def skeleton_pose(placement):
    rotation = ROS_TO_SKELETON @ placement.rotation @ ROS_TO_SKELETON.T
    position = ROS_TO_SKELETON @ placement.translation
    quaternion = pin.Quaternion(rotation)
    return [round(float(value), 5) for value in (*position, quaternion.x, quaternion.y, quaternion.z, quaternion.w)]


def export(robot, motion, results, visuals, actuators, rotaries):
    model, data = robot.model, robot.data
    joint_names = robot.joint_names
    frames_out = []
    for q, result, weights, phase in zip(motion['configurations'], results, motion['contacts'], motion['phases']):
        pin.framesForwardKinematics(model, data, q)
        links = [skeleton_pose(data.oMf[robot.frame[name]]) for name in VISUAL_LINKS]
        angles = [round(math.degrees(q[robot.index_q[name]]), 2) for name in joint_names]
        torques = [round(float(result['tau'][robot.index_v[name] - 6]), 2) for name in joint_names]
        powers = [round(float(result['tau'][robot.index_v[name] - 6] * result['v'][robot.index_v[name]]), 1)
                  for name in joint_names]
        ground = {}
        for side in SIDES:
            wrench = result['wrenches'].get(side)
            cop = result['cops'].get(side)
            if wrench is None or cop is None:
                ground[side] = None
                continue
            ground[side] = {'force': [round(float(value), 1) for value in ROS_TO_SKELETON @ wrench[:3]],
                            'cop': [round(float(value), 4) for value in ROS_TO_SKELETON @ cop],
                            'onToes': result['frames'][side] == 'toes'}
        frames_out.append({'links': links, 'angles': angles, 'torques': torques, 'powers': powers, 'ground': ground,
                           'phase': phase})

    def local(link, xyz):
        return [round(float(value), 5) for value in numpy.array(xyz) - robot.origin[link]]
    visuals_out = {}
    for link, items in visuals.items():
        converted = []
        for item in items:
            if item[0] == 'capsule':
                converted.append({'type': 'capsule', 'a': local(link, item[1]), 'b': local(link, item[2]), 'radius': item[3]})
            elif item[0] == 'sphere':
                converted.append({'type': 'sphere', 'center': local(link, item[1]), 'radius': item[2]})
            else:
                converted.append({'type': item[0], 'center': local(link, item[1]), 'size': list(item[2])})
        visuals_out[link] = converted
    actuators_out = []
    for actuator in actuators:
        points = [[link, local(link, xyz)] for link, xyz in actuator['points']]
        actuators_out.append(dict(actuator, points=points, effort=robot.effort[actuator['joint']]))
    rotaries_out = [dict(item, point=local(item['link'], item['point']), effort=robot.effort[item['joint']]) for item in rotaries]
    return {'title': motion['title'], 'name': motion['name'], 'note': motion['note'], 'method': motion['method'],
            'cycle': motion['cycle'], 'advance': motion['advance'],
            'links': VISUAL_LINKS, 'joints': joint_names, 'effort': [robot.effort[name] for name in joint_names],
            'limits': [robot.limits[name] for name in joint_names], 'frames': frames_out}, visuals_out, actuators_out, rotaries_out


def check(robot, motion, results):
    """Проверки: скольжение стопы в опоре, пределы суставов, реакция опоры, центр давления."""
    model, data = robot.model, robot.data
    mass = pin.computeTotalMass(model)
    report = {'ikErrorMax': motion['ikError']}
    # скольжение: точка под головками плюсневых костей у ноги в опоре (вес > 0,5)
    positions = {side: [] for side in SIDES}
    for q, weights in zip(motion['configurations'], motion['contacts']):
        pin.framesForwardKinematics(model, data, q)
        for side in SIDES:
            positions[side].append((weights[side], data.oMf[robot.frame[f'{side}_sole']].translation.copy(),
                                    data.oMf[robot.frame[f'{side}_toes']].translation.copy()))
    lowest = min(min(item[1][2], item[2][2]) for side in SIDES for item in positions[side])
    report['lowestContactFrameZ'] = round(float(lowest), 4)
    out_of_range = []
    for name in robot.joint_names:
        low, high = robot.limits[name]
        values = [math.degrees(q[robot.index_q[name]]) for q in motion['configurations']]
        if min(values) < low - 0.5 or max(values) > high + 0.5:
            out_of_range.append((name, round(min(values), 1), round(max(values), 1), [low, high]))
    report['outOfLimits'] = out_of_range
    vertical = numpy.array([sum(result['wrenches'][side][2] for side in result['wrenches']) for result in results])
    report['verticalForceBW'] = [round(float(vertical.min() / (mass * 9.81)), 3), round(float(vertical.max() / (mass * 9.81)), 3)]
    negative = sum(1 for result in results for side, wrench in result['wrenches'].items() if wrench[2] < 0)
    report['negativeNormalForce'] = negative
    # центр давления в пределах подошвы (вдоль стопы от пятки до кончика пальцев, поперёк ±ширины)
    sole = robot.geometry['sole']
    outside = 0
    for q, result in zip(motion['configurations'], results):
        pin.framesForwardKinematics(model, data, q)
        for side, cop in result['cops'].items():
            if cop is None:
                continue
            foot = data.oMf[robot.frame[f'{side}_foot']]
            local = foot.rotation.T @ (cop - foot.translation)
            if not (sole['heel'] - 0.01 <= local[0] <= sole['toe'] + 0.01 and abs(local[1]) <= sole['width']):
                outside += 1
    report['copOutsideFoot'] = outside
    report['baseResidualMax'] = round(max(result['residual'] for result in results), 6)
    peaks = {}
    for name in robot.joint_names:
        values = [float(result['tau'][robot.index_v[name] - 6]) for result in results]
        powers = [float(result['tau'][robot.index_v[name] - 6] * result['v'][robot.index_v[name]]) for result in results]
        peaks[name] = {'min': round(min(values), 1), 'max': round(max(values), 1), 'powerMax': round(max(powers), 1),
                       'powerMin': round(min(powers), 1)}
    report['torques'] = peaks
    angles = {}
    for name in ('right_hip_pitch', 'right_knee_pitch', 'right_ankle_pitch', 'right_toe_pitch'):
        values = [math.degrees(q[robot.index_q[name]]) for q in motion['configurations']]
        angles[name] = [round(min(values), 1), round(max(values), 1)]
    report['angles'] = angles
    heights = [q[2] for q in motion['configurations']]
    report['pelvisHeight'] = [round(min(heights), 4), round(max(heights), 4)]
    # средняя положительная механическая мощность всех суставов
    positive = [sum(max(0.0, float(result['tau'][index] * result['v'][index + 6])) for index in range(len(robot.joint_names)))
                for result in results]
    report['positivePowerMeanW'] = round(float(numpy.mean(positive)), 1)
    return report


def main():
    robot = Robot()
    visuals, actuators, rotaries = body_geometry(robot.scheme)
    payload = {'about': 'Движения расширенной схемы робота skeleton26 (tools/robot_motion.py). Оси skeleton26: X — влево, '
                        'Y — вверх, Z — вперёд, метры. links: положение и кватернион (x, y, z, qx, qy, qz, qw) звеньев; '
                        'angles — углы суставов, °; torques — моменты, Н·м; powers — мощности, Вт; ground — реакция опоры, Н, '
                        'и центр давления.',
               'mass': round(pin.computeTotalMass(robot.model), 3), 'motions': []}
    names = sys.argv[1:] or ['walk', 'squat', 'run']
    makers = {'walk': walk, 'squat': squat, 'run': run}
    for name in names:
        motion = makers[name](robot)
        results = dynamics(robot, motion)
        report = check(robot, motion, results)
        report.update(motion.get('extra', {}))
        flight = [result['flightBaseError'] for result in results if 'flightBaseError' in result]
        if flight:
            report['flightFrames'] = len(flight)
        motion_out, visuals_out, actuators_out, rotaries_out = export(robot, motion, results, visuals, actuators, rotaries)
        for key in ('links', 'joints', 'effort', 'limits'):
            payload[key] = motion_out.pop(key)
        payload.update({'visuals': visuals_out, 'actuators': actuators_out, 'rotaries': rotaries_out})
        payload['motions'].append(dict(motion_out, check=report))
        printable = dict(report)
        torques = printable.pop('torques')
        print(name, json.dumps(printable, ensure_ascii=False))
        for joint, value in torques.items():
            if not joint.startswith('left'):
                print(f'  {joint:22} {value}')
    if len(names) == 3:
        with open(os.path.join(REPO, 'data', 'robot_motion.json'), 'w') as target:
            json.dump(payload, target, ensure_ascii=False, separators=(',', ':'))


if __name__ == '__main__':
    main()
