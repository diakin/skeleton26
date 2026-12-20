"""Проверка центра масс туловища в схемах робота (docs/TRUNK_COM.md).

До исправления 20.12.2026 в tools/robot_minimal.py центр масс туловища de Leva был взят на отрезке SUPR → MIDH,
где SUPR — точка яремной вырезки на передней поверхности грудины; в tools/robot_extended.py так же были взяты
XYPH и OMPH. Теперь ось вертикальна, и вариант «как в схеме» совпадает с вариантом «ось через MIDH». У de Leva (1996)
концы отрезков — проекции ориентиров на продольную ось звена, а положение центра масс дано только вдоль оси.
Скрипт сравнивает три варианта: как в схеме; ось вертикальна и проходит через середину тазобедренных (MIDH);
туловище по Dumas et al. (2007): центр масс в точке [-3,6 %; -42 %] длины от C7/T1 к L5/S1.

Использование: python3 tools/trunk_com_check.py
"""
import json
import math
import os
import sys

import numpy
import pinocchio as pin

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import robot_minimal  # noqa: E402
import robot_motion  # noqa: E402

DUMAS_TORSO = (-0.036, -0.42)  # доли длины C7/T1 – L5/S1: вперёд, вдоль оси вниз


def anatomy():
    skeleton, bones, points = robot_minimal.load()
    pivot = {key: numpy.array(bone['pivot']) for key, bone in bones.items()}
    cervical = pivot['seventh_cervical_vertebra']  # сустав C7/T1
    lumbar = pivot['fifth_lumbar_vertebra']  # сустав L5/S1
    length = float(numpy.linalg.norm(cervical - lumbar))
    axis = (cervical - lumbar) / length
    anterior = numpy.array([0.0, -axis[2], axis[1]])
    dumas = cervical + DUMAS_TORSO[1] * length * axis + DUMAS_TORSO[0] * length * anterior
    rows = {'C7/T1': cervical, 'L5/S1': lumbar, 'Dumas torso CoM': dumas}
    for name in ('manubrium', 'ninth_thoracic_vertebra', 'twelfth_thoracic_vertebra'):
        rows[name] = points(name).mean(axis=0)
    return rows, length


def variant(torso_shift, pelvis_shift):
    robot = robot_motion.Robot()
    for joint, shift in (('waist_pitch', torso_shift), ('root_joint', pelvis_shift)):
        index = robot.model.getJointId(joint)
        inertia = robot.model.inertias[index]
        lever = inertia.lever.copy()
        lever[0] += shift  # ROS x — вперёд
        robot.model.inertias[index] = pin.Inertia(inertia.mass, lever, inertia.inertia)
    robot.data = robot.model.createData()
    return robot


def main():
    rows, length = anatomy()
    print('anatomy (skeleton26 axes: Y up, Z forward), m; C7/T1–L5/S1 length', round(length, 4))
    for name, point in rows.items():
        print(f'  {name:28} y {point[1]:.3f}  z {point[2]:+.3f}')
    extended = json.load(open(os.path.join(HERE, '..', 'data', 'robot_extended.json')))['dynamics']['bodies']
    torso_z, pelvis_z = extended['torso']['com'][2], extended['pelvis']['com'][2]
    dumas_z = rows['Dumas torso CoM'][2]
    variants = [('scheme', 0.0, 0.0), ('axis through MIDH (de Leva)', -torso_z, -pelvis_z),
                ('torso by Dumas 2007', dumas_z - torso_z, -pelvis_z)]
    for label, torso_shift, pelvis_shift in variants:
        robot = variant(torso_shift, pelvis_shift)
        neutral = robot.neutral()
        forward = (pin.centerOfMass(robot.model, robot.data, neutral)[0] - neutral[0]) * 1000
        print(f'{label}: torso CoM z {torso_z + torso_shift:+.4f} m, standing whole-body CoM ahead of hips {forward:.1f} mm')
        for name, maker in (('walk', robot_motion.walk), ('run', robot_motion.run)):
            motion = maker(robot)
            results = robot_motion.dynamics(robot, motion)
            report = robot_motion.check(robot, motion, results)
            knee = [math.degrees(q[robot.index_q['right_knee_pitch']]) for q in motion['configurations']]
            hip = [math.degrees(q[robot.index_q['right_hip_pitch']]) for q in motion['configurations']]
            count = len(knee)
            marks = (0.25, 0.45) if name == 'walk' else (0.139, 0.27)
            torques = report['torques']
            print(f'  {name}: knee mid-stance {knee[int(marks[0] * count)]:.0f}°, late stance {knee[int(marks[1] * count)]:.0f}°, '
                  f'hip {min(hip):.0f}…{max(hip):.0f}°; torque hip {torques["right_hip_pitch"]["min"]:.0f}…'
                  f'{torques["right_hip_pitch"]["max"]:.0f}, knee {torques["right_knee_pitch"]["min"]:.0f}…'
                  f'{torques["right_knee_pitch"]["max"]:.0f}, ankle {torques["right_ankle_pitch"]["min"]:.0f} N·m; '
                  f'COP outside {report["copOutsideFoot"]}')


if __name__ == '__main__':
    main()
