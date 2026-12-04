// skeleton26 — готовые позы (CC0 1.0 или MIT). Углы в градусах; поза — значения степеней
// свободы ("кость.степень") и органов управления. Позы приблизительные, для показа.

const SIDES = ['left', 'right'];
const FINGERS = ['index_finger', 'middle_finger', 'ring_finger', 'little_finger'];
const TOES = ['second_toe', 'third_toe', 'fourth_toe', 'little_toe'];

function hand(dofs, side, { mcp = 0, pip = 0, dip = 0, spread = 0, thumbCmc = [0, 0, 0], thumbMcp = 0, thumbIp = 0 }) {
  for (const finger of FINGERS) {
    dofs[`proximal_phalanx_of_${side}_${finger}.flexio`] = mcp;
    dofs[`proximal_phalanx_of_${side}_${finger}.abductio`] = finger === 'middle_finger' ? 0 : spread;
    dofs[`middle_phalanx_of_${side}_${finger}.flexio`] = pip;
    dofs[`distal_phalanx_of_${side}_${finger}.flexio`] = dip;
  }
  dofs[`${side}_first_metacarpal_bone.flexio`] = thumbCmc[0];
  dofs[`${side}_first_metacarpal_bone.abductio`] = thumbCmc[1];
  dofs[`${side}_first_metacarpal_bone.rotatio`] = thumbCmc[2];
  dofs[`proximal_phalanx_of_${side}_thumb.flexio`] = thumbMcp;
  dofs[`distal_phalanx_of_${side}_thumb.flexio`] = thumbIp;
}

function relaxedArms(dofs) {
  for (const side of SIDES) {
    dofs[`${side}_radius.pronatio`] = 80;
    dofs[`${side}_ulna.flexio`] = 10;
    hand(dofs, side, { mcp: 15, pip: 20, dip: 10, thumbCmc: [10, 10, 5], thumbMcp: 10, thumbIp: 10 });
  }
}

export const POSES = [
  { id: 'anatomica', label: 'Positio anatomica', build: () => ({}) },
  {
    id: 'statio', label: 'Statio (стоя свободно)',
    build: () => { const dofs = {}; relaxedArms(dofs); return { dofs }; },
  },
  {
    id: 'sessio', label: 'Sessio (сидя)',
    build: () => {
      const dofs = {};
      relaxedArms(dofs);
      for (const side of SIDES) {
        dofs[`${side}_femur.flexio`] = 90;
        dofs[`${side}_tibia.flexio`] = 90;
        dofs[`${side}_humerus.flexio`] = 15;
        dofs[`${side}_ulna.flexio`] = 75;
      }
      return { dofs, controls: { 'columna_lumbalis.flexio': 10 } };
    },
  },
  {
    id: 'incessus', label: 'Incessus (шаг)',
    build: () => {
      const dofs = {};
      relaxedArms(dofs);
      Object.assign(dofs, {
        'left_femur.flexio': 25, 'left_tibia.flexio': 5,
        'right_femur.flexio': -12, 'right_tibia.flexio': 25, 'right_talus.dorsiflexio': -15,
        'proximal_phalanx_of_right_big_toe.flexio': -35,
        'right_humerus.flexio': 20, 'right_ulna.flexio': 25, 'left_humerus.flexio': -15, 'left_ulna.flexio': 10,
      });
      for (const toe of TOES) dofs[`proximal_phalanx_of_right_${toe}.flexio`] = -30;
      return { dofs, controls: { 'columna_thoracica.rotatio': 6 } };
    },
  },
  {
    id: 'pugnus', label: 'Pugnus (кулак)',
    build: () => {
      const dofs = {};
      for (const side of SIDES) hand(dofs, side, { mcp: 88, pip: 100, dip: 60, thumbCmc: [15, 15, 30], thumbMcp: 35, thumbIp: 45 });
      return { dofs };
    },
  },
  {
    id: 'aperta', label: 'Manus aperta (раскрытая кисть)',
    build: () => {
      const dofs = {};
      for (const side of SIDES) hand(dofs, side, { mcp: -10, spread: 15, thumbCmc: [-10, 40, 0] });
      return { dofs };
    },
  },
  {
    id: 'prehensio', label: 'Prehensio cylindrica (хват)',
    build: () => {
      const dofs = {};
      for (const side of SIDES) hand(dofs, side, { mcp: 55, pip: 65, dip: 35, thumbCmc: [15, 40, 20], thumbMcp: 25, thumbIp: 25 });
      return { dofs };
    },
  },
  {
    id: 'tennis', label: 'Ludus tennisianus (подача, «трофей»)',
    build: () => {
      const dofs = {
        'right_humerus.abductio': 100, 'right_humerus.rotatio': -80, 'right_ulna.flexio': 105, 'right_radius.pronatio': 60,
        'left_humerus.flexio': 160, 'left_ulna.flexio': 5, 'left_radius.pronatio': 80,
        'left_femur.flexio': 25, 'left_tibia.flexio': 35, 'left_talus.dorsiflexio': 10,
        'right_femur.flexio': 10, 'right_femur.abductio': 10, 'right_tibia.flexio': 35, 'right_talus.dorsiflexio': 5,
      };
      hand(dofs, 'right', { mcp: 60, pip: 70, dip: 40, thumbCmc: [15, 35, 20], thumbMcp: 25, thumbIp: 25 });
      hand(dofs, 'left', { mcp: 20, pip: 25, dip: 15, thumbCmc: [5, 30, 10], thumbMcp: 10, thumbIp: 10 });
      return {
        dofs,
        controls: { 'columna_lumbalis.flexio': -10, 'columna_thoracica.flexio': -8, 'columna_thoracica.rotatio': -20,
          'columna_lumbalis.inclinatio': 8, 'caput.flexio': -10 },
      };
    },
  },
];
