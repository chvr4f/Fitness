import { useCallback, useEffect, useRef, useState } from "react";
import {
  type CameraOption,
  explainCameraError,
  listCameras,
  openCamera,
  saveCamera,
  savedCamera,
  savedMirror,
  saveMirror,
} from "../camera";
import { LiveSet } from "../live";
import type {
  CheckName,
  ExerciseInfo,
  FrameMessage,
  RepInfo,
  Settings,
  Summary,
} from "../protocol";
import { drawSkeleton } from "../skeleton";
import type { Speaker } from "../speech";

interface Props {
  settings: Settings;
  exercise: ExerciseInfo;
  goal: number | null;
  speaker: Speaker;
  muted: boolean;
  onMute: (muted: boolean) => void;
  onFinish: (summary: Summary) => void;
  onLeave: () => void;
}

const CHECKS: CheckName[] = ["body", "view", "still"];
const GO_SECONDS = 1.2;
/** A problem must last this long before the page mentions it: a single bad picture is normal. */
const SETTLE_SECONDS = 0.6;
/** The depth gauge continues this far past the target line. */
const GAUGE_END = 1.3;

/** "Get ready" and training. Both share one layout, so nothing jumps when the set starts. */
export function Live(props: Props) {
  const { settings, exercise, goal, speaker, muted, onMute, onFinish, onLeave } = props;
  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const set = useRef<LiveSet | null>(null);

  const [cameras, setCameras] = useState<CameraOption[]>([]);
  const [cameraId, setCameraId] = useState<string | null>(savedCamera);
  const [openId, setOpenId] = useState<string | null>(null); // the camera that is really on
  const [shape, setShape] = useState(settings.camera);
  const [mirror, setMirror] = useState(settings.mirror);
  const [attempt, setAttempt] = useState(0);
  const [problem, setProblem] = useState<string | null>(null);

  const [frame, setFrame] = useState<FrameMessage | null>(null);
  const [reps, setReps] = useState<RepInfo[]>([]);
  const [lastRep, setLastRep] = useState<RepInfo | null>(null); // while its feedback is shown
  const [caption, setCaption] = useState("");
  const [go, setGo] = useState(false);
  const [paused, setPaused] = useState(false);
  const speed = useFrameRate(frame);
  const ready = frame?.ready ?? false;

  // ---------------------------------------------------------------- camera

  useEffect(() => {
    let stream: MediaStream | null = null;
    let left = false;
    const element = video.current!;
    openCamera(cameraId, settings.camera)
      .then(async (opened) => {
        if (left) return stop(opened);
        stream = opened;
        const track = opened.getVideoTracks()[0]!;
        track.onended = () => setProblem("The camera was disconnected.");
        element.srcObject = opened;
        await element.play();
        const id = track.getSettings().deviceId ?? "";
        setOpenId(id);
        setMirror(savedMirror(id, track.label, settings.mirror));
        setCameras(await listCameras());
      })
      .catch((error: unknown) => {
        if (!left) setProblem(explainCameraError(error));
      });
    return () => {
      left = true;
      element.srcObject = null;
      if (stream) stop(stream);
    };
  }, [cameraId, attempt, settings]);

  // ---------------------------------------------------------------- analysis

  const onFrame = useCallback(
    (message: FrameMessage) => {
      if (canvas.current) {
        drawSkeleton(canvas.current, message, settings.skeleton, exercise.activeGroups);
      }
      setFrame(message);
      if (message.rep) {
        const rep = message.rep;
        setReps((before) => [...before, rep]);
        setLastRep(rep);
      }
      for (const cue of message.cues) {
        speaker.say(cue);
        setCaption(cue.text);
      }
    },
    [settings, exercise, speaker],
  );

  const on = openId !== null;
  useEffect(() => {
    if (!on) return;
    const live = new LiveSet(video.current!, settings.frames, exercise.name, goal, {
      onFrame,
      onSummary: onFinish,
      onProblem: setProblem,
    });
    set.current = live;
    return () => live.close();
  }, [on, attempt, settings, exercise, goal, onFrame, onFinish]);

  useEffect(() => {
    if (!ready) return;
    setGo(true);
    const timer = window.setTimeout(() => setGo(false), GO_SECONDS * 1000);
    return () => window.clearTimeout(timer);
  }, [ready]);

  useEffect(() => {
    if (!lastRep) return;
    const timer = window.setTimeout(() => setLastRep(null), settings.feedbackSeconds * 1000);
    return () => window.clearTimeout(timer);
  }, [lastRep, settings]);

  // ---------------------------------------------------------------- controls

  const pause = useCallback(
    (wanted: boolean) => {
      setPaused(wanted);
      set.current?.setPaused(wanted);
      if (wanted) speaker.silence();
    },
    [speaker],
  );
  const finish = useCallback(() => set.current?.finish(), []);

  useEffect(() => {
    // A hidden page gets no camera pictures, so the set waits.
    const onHidden = () => {
      if (document.hidden) pause(true);
    };
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement;
      if (event.repeat || event.metaKey || event.ctrlKey || target.closest("select, input")) return;
      const key = event.key.toLowerCase();
      if (key === " " && !target.closest("button")) {
        event.preventDefault();
        pause(!paused);
      } else if (key === "m") onMute(!muted);
      else if (key === "f") void toggleFullScreen();
      else if (key === "s" && ready) finish();
    };
    document.addEventListener("visibilitychange", onHidden);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("visibilitychange", onHidden);
      document.removeEventListener("keydown", onKey);
    };
  }, [pause, paused, muted, onMute, finish, ready]);

  const tryAgain = () => {
    setProblem(null);
    setOpenId(null);
    setFrame(null);
    setReps([]);
    setLastRep(null);
    setCaption("");
    setPaused(false);
    setAttempt((n) => n + 1);
  };

  // ---------------------------------------------------------------- picture

  const next = CHECKS.find((check) => !frame?.checks[check]);
  const needed = useSettled(frame && !frame.person ? "person" : (next ?? null), SETTLE_SECONDS);
  const say = message();
  function message(): { tone: "" | "good" | "bad"; text: string } {
    if (problem) return { tone: "", text: "Stopped" };
    if (!frame) return { tone: "", text: on ? "Looking for you…" : "Opening the camera…" };
    if (paused) return { tone: "", text: "Paused" };
    if (lastRep) return { tone: lastRep.faults.length ? "bad" : "good", text: lastRep.feedback };
    if (frame.warning) return { tone: "bad", text: frame.warning };
    if (needed === "person") return { tone: "", text: "Step into the picture" };
    if (needed) return { tone: "", text: exercise.checks[needed].help };
    if (!ready) return { tone: "", text: "Looking good…" };
    return { tone: "", text: reps.length ? "Keep going" : "Go!" };
  }

  return (
    <main className="hall live">
      <section className="board" aria-label={ready ? "Score" : "Get ready"}>
        <h1>{exercise.title}</h1>
        {ready ? (
          <>
            <p className="count" aria-label={`${frame!.count} reps`}>
              {frame!.count}
            </p>
            <p className="count-goal">
              {goal ? `of ${goal} reps` : frame!.count === 1 ? "rep" : "reps"}
            </p>
            <ul className="trail" aria-label="Reps so far">
              {reps.map((rep) => (
                <li key={rep.index} className={rep.faults.length ? "bad" : "good"}>
                  {rep.faults.length ? "!" : "✓"}
                </li>
              ))}
            </ul>
            {frame!.average !== null && (
              <p className="average">
                Average score <strong>{frame!.average}</strong>
              </p>
            )}
          </>
        ) : (
          <>
            <p className="get-ready">Get ready</p>
            <p>{exercise.camera}.</p>
            <ol className="checks">
              {CHECKS.map((check) => (
                <li
                  key={check}
                  className={frame?.checks[check] ? "done" : check === next ? "now" : ""}
                >
                  <span className="box" aria-hidden="true">
                    {frame?.checks[check] ? "✓" : ""}
                  </span>
                  {exercise.checks[check].label}
                  {frame?.checks[check] && <span className="hidden">, done</span>}
                </li>
              ))}
            </ol>
            <div className="camera-choice">
              {cameras.length > 0 && (
                <label>
                  Camera
                  <select
                    value={openId ?? ""}
                    onChange={(event) => {
                      saveCamera(event.target.value);
                      setCameraId(event.target.value);
                      tryAgain();
                    }}
                  >
                    {cameras.map((camera) => (
                      <option key={camera.id} value={camera.id}>
                        {camera.label}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <label className="tick">
                <input
                  type="checkbox"
                  checked={mirror}
                  onChange={(event) => {
                    setMirror(event.target.checked);
                    if (openId) saveMirror(openId, event.target.checked);
                  }}
                />
                Mirror the picture
              </label>
            </div>
          </>
        )}

        <div className="controls">
          {ready ? (
            <>
              <button className="button main" onClick={finish}>
                Finish <kbd>S</kbd>
              </button>
              <button className="button" onClick={() => pause(!paused)}>
                {paused ? "Continue" : "Pause"} <kbd>Space</kbd>
              </button>
            </>
          ) : (
            <button className="button" onClick={onLeave}>
              Back
            </button>
          )}
          <button className="button half-width" title="Key: M" onClick={() => onMute(!muted)}>
            {muted ? "Voice on" : "Mute"}
          </button>
          <button
            className="button half-width"
            title="Key: F"
            onClick={() => void toggleFullScreen()}
          >
            Full screen
          </button>
        </div>
        <p className="speed">{speed === null ? " " : `${speed} pictures per second`}</p>
      </section>

      <section className="stage">
        <div
          className={`picture ${lastRep ? (lastRep.faults.length ? "bad" : "good") : ""}`}
          style={{ aspectRatio: `${shape.width} / ${shape.height}` }}
        >
          <div className={mirror ? "layers mirrored" : "layers"}>
            <video
              ref={video}
              muted
              playsInline
              onLoadedMetadata={(event) => {
                const { videoWidth, videoHeight } = event.currentTarget;
                setShape({ width: videoWidth, height: videoHeight });
              }}
            />
            <canvas ref={canvas} />
          </div>
          {go && <p className="go">Go!</p>}
          {problem && (
            <div className="problem" role="alert">
              <p>{problem}</p>
              <button className="button main" onClick={tryAgain}>
                Try again
              </button>
              <button className="button" onClick={onLeave}>
                Back
              </button>
            </div>
          )}
          {paused && !problem && (
            <div className="problem">
              <button className="button main" onClick={() => pause(false)}>
                Continue
              </button>
            </div>
          )}
        </div>
        <Gauge depth={ready && !paused ? (frame?.depth ?? null) : null} />
      </section>

      <section className={`message ${say.tone}`}>
        <p className="message-text">
          {say.tone === "good" && <span aria-hidden="true">✓</span>}
          {say.tone === "bad" && <span aria-hidden="true">!</span>}
          {say.text}
        </p>
        <p className="caption" aria-live="polite">
          {caption && `Coach${muted ? " (muted)" : ""}: ${caption}`}
        </p>
      </section>
    </main>
  );
}

/** Fills downwards like the body goes down; the line is low enough. */
function Gauge({ depth }: { depth: number | null }) {
  const share = depth === null ? 0 : Math.min(1, Math.max(0, depth / GAUGE_END));
  return (
    <div className="gauge" aria-hidden="true">
      <span>Depth</span>
      <div className="gauge-bar">
        <div
          className={depth !== null && depth >= 1 ? "gauge-fill good" : "gauge-fill"}
          style={{ transform: `scaleY(${share})` }}
        />
        <div className="gauge-line" style={{ top: `${100 / GAUGE_END}%` }} />
      </div>
    </div>
  );
}

/** The latest value that has stayed the same for `seconds`. */
function useSettled<T>(value: T, seconds: number): T {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = window.setTimeout(() => setSettled(value), seconds * 1000);
    return () => window.clearTimeout(timer);
  }, [value, seconds]);
  return settled;
}

/** Analysed pictures per second, refreshed once a second. */
function useFrameRate(frame: FrameMessage | null): number | null {
  const times = useRef<number[]>([]);
  const [rate, setRate] = useState<number | null>(null);
  useEffect(() => {
    if (frame) times.current.push(performance.now());
  }, [frame]);
  useEffect(() => {
    const timer = window.setInterval(() => {
      const since = performance.now() - 2000;
      times.current = times.current.filter((t) => t >= since);
      setRate(times.current.length ? Math.round(times.current.length / 2) : null);
    }, 1000);
    return () => window.clearInterval(timer);
  }, []);
  return rate;
}

function stop(stream: MediaStream): void {
  for (const track of stream.getTracks()) {
    track.onended = null;
    track.stop();
  }
}

async function toggleFullScreen(): Promise<void> {
  if (document.fullscreenElement) await document.exitFullscreen();
  else await document.documentElement.requestFullscreen();
}
