import { useEffect, useState } from "react";
import { FLOOR, figureFrame, figurePose, HEAD_RADIUS } from "./pose";
import type { ExerciseName } from "./protocol";

const REP_SECONDS = 2.6;

function useDepth(still: number): number {
  const [depth, setDepth] = useState(still);
  useEffect(() => {
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)");
    let request = 0;
    const step = (now: number) => {
      const turn = ((now / 1000 / REP_SECONDS) % 1) * 2 * Math.PI;
      setDepth((1 - Math.cos(turn)) / 2);
      request = requestAnimationFrame(step);
    };
    const update = () => {
      cancelAnimationFrame(request);
      if (calm.matches) setDepth(still);
      else request = requestAnimationFrame(step);
    };
    update();
    calm.addEventListener("change", update);
    return () => {
      cancelAnimationFrame(request);
      calm.removeEventListener("change", update);
    };
  }, [still]);
  return depth;
}

interface Props {
  exercise: ExerciseName;
  mistake?: string | null; // show the rep with this mistake
  like?: string | null; // the mistake this good rep is compared with
  marked?: string[]; // body parts to colour
  label: string; // what the picture shows, for screen readers
}

/** The skeleton doing one rep after the other. */
export function Figure({ exercise, mistake = null, like = mistake, marked = [], label }: Props) {
  // Without motion: the moment the mistake is visible.
  const depth = useDepth(like === "incomplete_lockout" ? 0 : 1);
  const pose = figurePose(exercise, depth, mistake, like);
  const [x, y, width, height] = figureFrame(exercise, like);
  const tone = mistake ? "bad" : "good";
  return (
    <svg
      className="figure"
      viewBox={`${x} ${y} ${width} ${height}`}
      preserveAspectRatio="xMidYMax meet"
      role="img"
      aria-label={label}
    >
      <line className="figure-floor" x1={x} x2={x + width} y1={FLOOR + 8} y2={FLOOR + 8} />
      {pose.limbs.map((limb, i) => (
        <line
          key={i}
          className={marked.includes(limb.group) ? `limb ${tone}` : "limb"}
          x1={limb.from[0]}
          y1={limb.from[1]}
          x2={limb.to[0]}
          y2={limb.to[1]}
        />
      ))}
      <circle className="figure-head" cx={pose.head[0]} cy={pose.head[1]} r={HEAD_RADIUS} />
    </svg>
  );
}
