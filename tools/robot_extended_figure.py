"""Рисунок расширенной схемы: нулевая поза и поза с новыми суставами, виды спереди и сбоку.

Использование: python3 tools/robot_extended_figure.py   (нужны pinocchio и matplotlib)
Выход: docs/robot_extended.png
"""
import json
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy  # noqa: E402
import pinocchio as pin  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
POSE = {'waist_pitch': 25, 'waist_yaw': 15, 'neck_pitch': -15, 'left_shoulder_pitch': 150, 'left_shoulder_yaw': 30,
        'left_elbow_pitch': 30, 'left_wrist_pitch': 40, 'left_hand_grip': 70, 'right_shoulder_roll': 40,
        'right_forearm_roll': 90, 'right_elbow_pitch': 60, 'right_hip_pitch': 40, 'right_knee_pitch': 70,
        'right_ankle_pitch': -30, 'right_toe_pitch': -40, 'left_toe_pitch': -20}
CENTER_JOINTS = ('waist', 'neck')


def main():
    scheme = json.load(open(os.path.join(REPO, 'data', 'robot_extended.json')))
    hip = scheme['geometry']['hipHeight']
    model = pin.buildModelFromUrdf(os.path.join(REPO, 'data', 'robot_extended.urdf'))
    data = model.createData()
    tips = {'head': numpy.array([0, 0, scheme['geometry']['headTop'] - scheme['geometry']['neck'][1]])}
    for side in ('left', 'right'):
        tips[f'{side}_hand_tip'] = numpy.zeros(3)
        tips[f'{side}_toes'] = numpy.array([scheme['geometry']['toes'], 0, 0])
        tips[f'{side}_foot'] = numpy.array([scheme['geometry']['sole']['heel'], 0, -scheme['geometry']['ankleHeight']])

    def skeleton_axes(point):
        return numpy.array([point[1], point[2] + hip, point[0]])  # ROS -> оси skeleton26

    def placements(pose):
        q = pin.neutral(model)
        for name, value in pose.items():
            q[model.joints[model.getJointId(name)].idx_q] = math.radians(value)
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        segments = []
        for joint_id in range(1, model.njoints):
            parent = model.parents[joint_id]
            start = skeleton_axes(data.oMi[parent].translation) if parent > 0 else skeleton_axes(numpy.zeros(3))
            segments.append((start, skeleton_axes(data.oMi[joint_id].translation)))
        points = [(model.names[joint_id], skeleton_axes(data.oMi[joint_id].translation)) for joint_id in range(1, model.njoints)]
        for frame, local in tips.items():
            frame_id = model.getFrameId(frame)
            parent = model.frames[frame_id].parentJoint
            segments.append((skeleton_axes(data.oMi[parent].translation), skeleton_axes(data.oMf[frame_id].act(local))))
        return segments, points

    figure, axes = plt.subplots(1, 4, figsize=(16, 7.5))
    titles = ['нулевая поза, вид спереди', 'нулевая поза, вид сбоку (вперёд — вправо)',
              'поза с новыми суставами, вид спереди', 'поза с новыми суставами, вид сбоку']
    for index, pose in enumerate(({}, {}, POSE, POSE)):
        segments, points = placements(pose)
        axis = axes[index]
        horizontal = 0 if index % 2 == 0 else 2  # спереди — X, сбоку — Z
        sign = 1  # вид спереди: левая сторона робота (+X) справа на рисунке
        for start, end in segments:
            axis.plot([sign * start[horizontal], sign * end[horizontal]], [start[1], end[1]], color='0.35', linewidth=2)
        # сначала новые суставы (крупнее), сверху — суставы минимальной схемы в той же точке
        for new_first in (True, False):
            for name, point in points:
                new = any(word in name for word in ('waist', 'neck', 'shoulder_yaw', 'forearm', 'wrist', 'grip', 'toe'))
                if new == new_first:
                    axis.plot(sign * point[horizontal], point[1], 'o', markersize=7 if new else 4,
                              color='#d2691e' if new else '#2f6fb0')
        axis.axhline(0, color='0.75', linewidth=1)
        axis.set_aspect('equal')
        axis.set_xlim(-0.6, 0.6)
        axis.set_ylim(-0.05, 1.85)
        axis.set_title(titles[index], fontsize=10)
        axis.tick_params(labelsize=8)
    axes[0].plot([], [], 'o', color='#2f6fb0', label='суставы минимальной схемы')
    axes[0].plot([], [], 'o', color='#d2691e', label='новые суставы')
    axes[0].legend(loc='upper left', fontsize=8)
    figure.tight_layout()
    figure.savefig(os.path.join(REPO, 'docs', 'robot_extended.png'), dpi=80)


if __name__ == '__main__':
    main()
