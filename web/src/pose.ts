// A stick figure that does push-ups or squats, right or with one mistake. Same body model as the
// synthetic athletes of the Python tests (tests/synth.py): angles in, joints out, y points down.

import type { ExerciseName, Point } from "./protocol";

export interface Limb {
  from: Point;
  to: Point;
  group: string; // the body parts of the live skeleton: arm, torso, thigh, shin
}

export interface Pose {
  limbs: Limb[];
  head: Point;
}

const SHIN = 100;
const THIGH = 100;
const TORSO = 120;
const UPPER_ARM = 90;
const FOREARM = 80;
const HEAD_DISTANCE = 42;
export const HEAD_RADIUS = 19;
export const FLOOR = 0;
const ANKLE_HEIGHT = 12;

const radians = (degrees: number) => (degrees * Math.PI) / 180;
const add = (p: Point, length: number, angle: number): Point => [
  p[0] + length * Math.sin(angle),
  p[1] - length * Math.cos(angle),
]; // `angle` from straight up, positive towards +x

interface PushupShape {
  top: number; // elbow angle at the top
  bottom: number; // elbow angle at the bottom
  bend: number; // at the hips: > 0 sagging, < 0 too high
}

function pushup(shape: PushupShape, depth: number): Pose {
  const elbowAngle = shape.top + (shape.bottom - shape.top) * depth;
  const wrist: Point = [0, FLOOR];
  const elbow: Point = [0, FLOOR - FOREARM];
  const shoulder = add(elbow, UPPER_ARM, radians(180 - elbowAngle));

  // Shoulders to ankles, bent at the hips; the ankles stay just above the floor.
  const legs = THIGH + SHIN;
  const bend = radians(Math.abs(shape.bend));
  const chord = Math.sqrt(TORSO ** 2 + legs ** 2 + 2 * TORSO * legs * Math.cos(bend));
  const drop = FLOOR - ANKLE_HEIGHT - shoulder[1];
  const ankle: Point = [shoulder[0] - Math.sqrt(chord ** 2 - drop ** 2), FLOOR - ANKLE_HEIGHT];
  const along: Point = [(ankle[0] - shoulder[0]) / chord, (ankle[1] - shoulder[1]) / chord];
  const cosine = (TORSO ** 2 + chord ** 2 - legs ** 2) / (2 * TORSO * chord);
  const turn = Math.acos(Math.min(1, cosine)) * (shape.bend > 0 ? -1 : 1);
  const hip: Point = [
    shoulder[0] + TORSO * (along[0] * Math.cos(turn) - along[1] * Math.sin(turn)),
    shoulder[1] + TORSO * (along[0] * Math.sin(turn) + along[1] * Math.cos(turn)),
  ];
  const knee: Point = [(hip[0] + ankle[0]) / 2, (hip[1] + ankle[1]) / 2];
  return {
    limbs: [
      { from: wrist, to: elbow, group: "arm" },
      { from: elbow, to: shoulder, group: "arm" },
      { from: shoulder, to: hip, group: "torso" },
      { from: hip, to: knee, group: "thigh" },
      { from: knee, to: ankle, group: "shin" },
      { from: ankle, to: [ankle[0] + 8, FLOOR], group: "foot" },
    ],
    head: [shoulder[0] + HEAD_DISTANCE, shoulder[1] - 10],
  };
}

interface SquatShape {
  thigh: number; // angles from vertical at the bottom
  shin: number;
  trunk: number;
  heel: number; // heels rise by this much
}

function squatFromSide(shape: SquatShape, depth: number): Pose {
  const shin = radians(shape.shin * depth);
  const thigh = radians(shape.thigh * depth);
  const trunk = radians(shape.trunk * depth);
  const ankle: Point = [0, FLOOR - ANKLE_HEIGHT - shape.heel * depth];
  const knee = add(ankle, SHIN, shin);
  const hip = add(knee, THIGH, -thigh);
  const shoulder = add(hip, TORSO, trunk);
  const elbow: Point = [shoulder[0] + 70, shoulder[1] + 14];
  return {
    limbs: [
      { from: ankle, to: [38, FLOOR], group: "foot" },
      { from: ankle, to: knee, group: "shin" },
      { from: knee, to: hip, group: "thigh" },
      { from: hip, to: shoulder, group: "torso" },
      { from: shoulder, to: elbow, group: "arm" },
      { from: elbow, to: [elbow[0] + 62, elbow[1] - 6], group: "arm" },
    ],
    head: add(shoulder, HEAD_DISTANCE, trunk * 0.7),
  };
}

/** Seen from the front; `inward` is how far the knees fall in at the bottom. */
function squatFromFront(inward: number, depth: number): Pose {
  const knees = 45 + (8 - inward) * depth;
  const kneeY = FLOOR - ANKLE_HEIGHT - SHIN * Math.cos(radians(35 * depth));
  const hipY = kneeY - THIGH * Math.cos(radians(66 * depth)); // not too deep: thighs stay visible
  const shoulderY = hipY - TORSO * Math.cos(radians(40 * depth));
  const limbs: Limb[] = [
    { from: [-32, hipY], to: [32, hipY], group: "torso" },
    { from: [-42, shoulderY], to: [42, shoulderY], group: "torso" },
  ];
  for (const side of [-1, 1]) {
    const ankle: Point = [side * 45, FLOOR - ANKLE_HEIGHT];
    const knee: Point = [side * knees, kneeY];
    const hip: Point = [side * 32, hipY];
    const shoulder: Point = [side * 42, shoulderY];
    const elbow: Point = [side * 66, shoulderY + 44];
    limbs.push(
      { from: ankle, to: [side * 58, FLOOR], group: "foot" },
      { from: ankle, to: knee, group: "shin" },
      { from: knee, to: hip, group: "thigh" },
      { from: hip, to: shoulder, group: "torso" },
      { from: shoulder, to: elbow, group: "arm" },
      { from: elbow, to: [side * 30, shoulderY + 62], group: "arm" },
    );
  }
  return { limbs, head: [0, shoulderY - HEAD_DISTANCE] };
}

const GOOD_PUSHUP: PushupShape = { top: 176, bottom: 78, bend: 0 };
const PUSHUP_MISTAKES: Record<string, Partial<PushupShape>> = {
  insufficient_depth: { bottom: 138 },
  hip_sag: { bend: 20 },
  hip_pike: { bend: -46 },
  incomplete_lockout: { top: 128 },
};

const GOOD_SQUAT: SquatShape = { thigh: 98, shin: 34, trunk: 38, heel: 0 };
const SQUAT_MISTAKES: Record<string, Partial<SquatShape>> = {
  insufficient_depth: { thigh: 58, shin: 22, trunk: 28 },
  excessive_forward_lean: { trunk: 76, shin: 18 },
  heel_lift: { heel: 24, shin: 46 },
};

/** The body parts to colour in the figure when they are not the ones marked in the live picture. */
export const FIGURE_PARTS: Record<string, string[]> = {
  knee_valgus: ["thigh", "shin"],
  heel_lift: ["shin", "foot"],
  incomplete_lockout: ["arm"],
};

/** `depth` goes from 0 (top) to 1 (bottom). `mistake` is a form label, or null for a good rep;
 * `like` is the mistake a good rep is shown next to, which decides the camera side. */
export function figurePose(
  exercise: ExerciseName,
  depth: number,
  mistake: string | null = null,
  like: string | null = mistake,
): Pose {
  if (exercise === "pushup") {
    return pushup({ ...GOOD_PUSHUP, ...(mistake ? PUSHUP_MISTAKES[mistake] : {}) }, depth);
  }
  if (like === "knee_valgus") return squatFromFront(mistake ? 40 : 0, depth);
  return squatFromSide({ ...GOOD_SQUAT, ...(mistake ? SQUAT_MISTAKES[mistake] : {}) }, depth);
}

/** The part of the drawing plane one exercise needs: x, y, width, height. */
export function figureFrame(
  exercise: ExerciseName,
  like: string | null = null,
): [number, number, number, number] {
  if (exercise === "pushup") return [-345, -215, 510, 232];
  if (like === "knee_valgus") return [-190, -395, 380, 412];
  return [-150, -395, 380, 412];
}
