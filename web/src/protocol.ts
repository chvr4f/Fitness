// The messages between this page and the server. Mirrors src/formguard/api/messages.py and the
// settings built in src/formguard/api/app.py.

export type ExerciseName = "squat" | "pushup";
export type CheckName = "body" | "view" | "still";
export type Point = [number, number];

export interface CheckText {
  label: string;
  help: string;
}

export interface ExerciseInfo {
  name: ExerciseName;
  title: string;
  unit: string;
  camera: string;
  checks: Record<CheckName, CheckText>;
  faults: Record<string, string>; // form label -> short advice
  activeGroups: string[];
  faultGroups: Record<string, string[]>; // form label -> body parts to mark
}

export interface VoiceSettings {
  enabled: boolean;
  name: string;
  wordsPerMinute: number;
  maxDelaySeconds: number;
}

export interface Settings {
  exercises: ExerciseInfo[];
  goals: number[];
  skeleton: [number, number, string][];
  frames: { maxSide: number; jpegQuality: number; inFlight: number };
  camera: { width: number; height: number };
  mirror: boolean;
  feedbackSeconds: number;
  voice: VoiceSettings;
}

export interface Cue {
  kind: string;
  text: string;
  priority: number;
  interrupts: boolean;
  urgent: boolean;
}

export interface RepInfo {
  index: number;
  score: number;
  faults: string[];
  feedback: string;
}

export interface FrameMessage {
  type: "frame";
  keypoints: (Point | null)[] | null;
  bad: string[];
  good: string[];
  badJoints: number[];
  person: boolean;
  checks: Record<CheckName, boolean>;
  ready: boolean;
  depth: number | null;
  warning: string | null;
  count: number;
  average: number | null;
  rep: RepInfo | null;
  cues: Cue[];
  inferenceMs: number | null;
}

export interface Summary {
  type: "summary";
  exercise: ExerciseName;
  goal: number | null;
  reps: RepInfo[];
  average: number | null;
  mistake: { label: string; count: number; title: string; text: string } | null;
  spoken: string | null;
}

export type ServerMessage = FrameMessage | Summary | { type: "error"; message: string };
