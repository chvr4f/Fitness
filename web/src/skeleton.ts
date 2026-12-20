// Draws the detected skeleton on the canvas that lies over the video.

import type { FrameMessage, Settings } from "./protocol";

const COLORS = {
  line: "#f3f6f1",
  other: "rgba(243, 246, 241, 0.45)",
  joint: "#ffd43b",
  good: "#3ddc97",
  bad: "#ff6a3d",
  outline: "rgba(11, 31, 51, 0.75)",
};

export function drawSkeleton(
  canvas: HTMLCanvasElement,
  frame: FrameMessage | null,
  skeleton: Settings["skeleton"],
  activeGroups: string[],
): void {
  const ratio = window.devicePixelRatio || 1;
  const width = Math.round(canvas.clientWidth * ratio);
  const height = Math.round(canvas.clientHeight * ratio);
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const context = canvas.getContext("2d");
  if (context === null) return;
  context.clearRect(0, 0, width, height);
  const points = frame?.keypoints;
  if (!frame || !points) return;

  const thickness = Math.max(4, width / 190);
  context.lineCap = "round";
  const color = (group: string) => {
    if (frame.bad.includes(group)) return COLORS.bad;
    if (frame.good.includes(group)) return COLORS.good;
    return activeGroups.includes(group) ? COLORS.line : COLORS.other;
  };
  const stroke = (outline: boolean) => {
    for (const [a, b, group] of skeleton) {
      const from = points[a];
      const to = points[b];
      if (!from || !to) continue;
      context.strokeStyle = outline ? COLORS.outline : color(group);
      context.lineWidth = outline ? thickness * 1.8 : thickness;
      context.beginPath();
      context.moveTo(from[0] * width, from[1] * height);
      context.lineTo(to[0] * width, to[1] * height);
      context.stroke();
    }
  };
  stroke(true);
  stroke(false);
  points.forEach((point, joint) => {
    if (!point) return;
    context.fillStyle = frame.badJoints.includes(joint) ? COLORS.bad : COLORS.joint;
    context.beginPath();
    context.arc(point[0] * width, point[1] * height, thickness * 0.95, 0, 2 * Math.PI);
    context.fill();
  });
}
