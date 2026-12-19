"""Сверка огибания у локтя: плечи мышц локтя по модели arm26 (OpenSim, параметры Holzbaur 2005) тем же
расчётом огибания, что в tools/robot_dynamics.py, и плечи по местам крепления skeleton26.

Использование: python3 tools/check_arm_wrap.py <arm26.osim>
(файл — Models/Arm26/arm26.osim из github.com/opensim-org/opensim-models)
В arm26 у локтя один цилиндр огибания (TRI, на плечевой кости), его огибают трёхглавая и плечевая.
"""
import math
import os
import sys
import xml.etree.ElementTree

import numpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_dynamics	# noqa: E402

ANGLES = (0, 30, 60, 90, 120)
PAIRS = {'TRIlong': 'long_head_of_left_triceps_brachii', 'TRIlat': 'lateral_head_of_left_triceps_brachii',
         'TRImed': 'medial_head_of_left_triceps_brachii', 'BIClong': 'long_head_of_left_biceps_brachii',
         'BICshort': 'short_head_of_left_biceps_brachii', 'BRA': 'left_brachialis'}


def vector(text):
    return numpy.array([float(value) for value in text.split()])


def rotation(axis, angle):
    cross = numpy.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return numpy.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


def euler_xyz(angles):
    first, second, third = angles
    rx = numpy.array([[1, 0, 0], [0, math.cos(first), -math.sin(first)], [0, math.sin(first), math.cos(first)]])
    ry = numpy.array([[math.cos(second), 0, math.sin(second)], [0, 1, 0], [-math.sin(second), 0, math.cos(second)]])
    rz = numpy.array([[math.cos(third), -math.sin(third), 0], [math.sin(third), math.cos(third), 0], [0, 0, 1]])
    return rx @ ry @ rz


def arm26(path):
    root = xml.etree.ElementTree.parse(path).getroot()
    elbow = [joint for joint in root.iter('CustomJoint') if joint.get('name') == 'r_elbow'][0]
    axis = vector(elbow.find('SpatialTransform').find('TransformAxis').find('axis').text)
    axis /= numpy.linalg.norm(axis)
    center = vector([frame for frame in elbow.iter('PhysicalOffsetFrame')
                     if frame.get('name') == 'r_humerus_offset'][0].find('translation').text)
    wrap = [item for item in root.iter('WrapCylinder') if item.get('name') == 'TRI'][0]
    wrap_center = vector(wrap.find('translation').text)
    wrap_axis = euler_xyz(vector(wrap.find('xyz_body_rotation').text)) @ numpy.array([0.0, 0.0, 1.0])
    radius = float(wrap.find('radius').text)
    muscles = {}
    for muscle in root.iter():
        if muscle.tag.endswith('Muscle') and muscle.get('name') in PAIRS:
            points = [(point.find('socket_parent_frame').text.split('/')[-1], vector(point.find('location').text))
                      for point in muscle.iter() if point.tag.endswith('PathPoint')]
            wrapped = 'TRI' in [item.find('wrap_object').text for item in muscle.iter('PathWrap')]
            muscles[muscle.get('name')] = (points, wrapped)

    def length(name, angle):
        points, wrapped = muscles[name]
        placed = []
        for body, point in points:
            if body == 'r_ulna_radius_hand':
                placed.append(center + rotation(axis, angle) @ point)
            elif body == 'r_humerus':
                placed.append(point)
            else:
                placed.append(None)	# плечевой пояс: от угла локтя не зависит
        total = 0.0
        for start, end in zip(placed, placed[1:]):
            if start is None or end is None:
                continue
            total += (robot_dynamics.cylinder_length(start, end, wrap_center, wrap_axis, radius) if wrapped
                      else float(numpy.linalg.norm(end - start)))
        return total

    step = math.radians(0.5)
    return {name: [-(length(name, math.radians(angle) + step) - length(name, math.radians(angle) - step)) / (2 * step)
                   for angle in ANGLES] for name in muscles}, radius


def main():
    reference, radius = arm26(sys.argv[1])
    geometry = robot_dynamics.MuscleGeometry()
    print(f'цилиндр у локтя: arm26 {radius * 1000:.1f} мм, skeleton26 {geometry.wraps["elbow"]["radius"] * 1000:.1f} мм')
    print('плечо сгибания локтя, мм, при', ANGLES, '° (+ — сгибатель)')
    for name, muscle in PAIRS.items():
        ours = [geometry.moment_arm(muscle, 'elbow_pitch', angle)[0] * 1000 for angle in ANGLES]
        print(f'{name:9} arm26 {[round(value * 1000, 1) for value in reference[name]]}')
        print(f'{"":9} skel  {[round(value, 1) for value in ours]}')


if __name__ == '__main__':
    main()
