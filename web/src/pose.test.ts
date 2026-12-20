import { describe, expect, it } from "vitest";
import { figureFrame, figurePose, HEAD_RADIUS } from "./pose";
import type { ExerciseName, Point } from "./protocol";

const MISTAKES: Record<ExerciseName, string[]> = {
  pushup: ["insufficient_depth", "hip_sag", "hip_pike", "incomplete_lockout"],
  squat: ["insufficient_depth", "excessive_forward_lean", "knee_valgus", "heel_lift"],
};
const DEPTHS = [0, 0.25, 0.5, 0.75, 1];
const joint = (exercise: ExerciseName, mistake: string | null, depth: number, group: string) =>
  figurePose(exercise, depth, mistake).limbs.find((limb) => limb.group === group)!;

describe("figurePose", () => {
  for (const exercise of ["pushup", "squat"] as const) {
    for (const mistake of [null, ...MISTAKES[exercise]]) {
      it(`keeps ${exercise} (${mistake ?? "good"}) inside its frame and looks different`, () => {
        const [x, y, width, height] = figureFrame(exercise, mistake);
        for (const depth of DEPTHS) {
          const pose = figurePose(exercise, depth, mistake);
          const points: Point[] = pose.limbs.flatMap((limb) => [limb.from, limb.to]);
          points.push([pose.head[0], pose.head[1] - HEAD_RADIUS]);
          points.push([pose.head[0] + HEAD_RADIUS, pose.head[1]]);
          for (const [px, py] of points) {
            expect(px).toBeGreaterThan(x);
            expect(px).toBeLessThan(x + width);
            expect(py).toBeGreaterThan(y);
            expect(py).toBeLessThanOrEqual(y + height);
          }
        }
        if (mistake) {
          const shown = DEPTHS.map((d) => figurePose(exercise, d, mistake));
          const right = DEPTHS.map((d) => figurePose(exercise, d, null, mistake));
          expect(shown).not.toEqual(right);
        }
      });
    }
  }

  it("shows sagging hips below the straight line and high hips above it", () => {
    const hip = (mistake: string | null) => joint("pushup", mistake, 0, "torso").to[1];
    expect(hip("hip_sag")).toBeGreaterThan(hip(null) + 10); // y points down
    expect(hip("hip_pike")).toBeLessThan(hip(null) - 10);
  });
});
