import { useCallback, useEffect, useState } from "react";
import type { ExerciseName, Settings, Summary } from "./protocol";
import { Choose } from "./screens/Choose";
import { Live } from "./screens/Live";
import { Summary as SummaryScreen } from "./screens/Summary";
import { BrowserVoice, Speaker } from "./speech";

type Screen =
  | { name: "choose" }
  | { name: "live"; exercise: ExerciseName; set: number }
  | { name: "summary"; summary: Summary };

export function App() {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [failed, setFailed] = useState(false);

  const load = useCallback(() => {
    setFailed(false);
    fetch("/api/settings")
      .then((response) => (response.ok ? response.json() : Promise.reject(new Error("settings"))))
      .then((loaded: Settings) => setSettings(loaded))
      .catch(() => setFailed(true));
  }, []);
  useEffect(load, [load]);

  if (settings) return <Coach settings={settings} />;
  return (
    <main className="hall notice">
      {failed ? (
        <>
          <h1>FormGuard is not running</h1>
          <p>
            Start it in the Terminal with <code>uv run python scripts/run_app.py</code>, then try
            again.
          </p>
          <button className="button main" onClick={load}>
            Try again
          </button>
        </>
      ) : (
        <p>Loading…</p>
      )}
    </main>
  );
}

function Coach({ settings }: { settings: Settings }) {
  const [screen, setScreen] = useState<Screen>({ name: "choose" });
  const [goal, setGoal] = useState<number | null>(null);
  const [speaker] = useState(
    () => new Speaker(new BrowserVoice(settings.voice), settings.voice.maxDelaySeconds),
  );
  const [muted, setMuted] = useState(!settings.voice.enabled);
  useEffect(() => {
    speaker.muted = muted;
  }, [speaker, muted]);

  const choose = useCallback(() => {
    speaker.silence();
    setScreen({ name: "choose" });
  }, [speaker]);
  const start = (exercise: ExerciseName) => {
    speaker.silence();
    setScreen({ name: "live", exercise, set: Date.now() });
  };
  const finish = useCallback(
    (summary: Summary) => {
      if (summary.spoken) {
        speaker.say({
          kind: "summary",
          text: summary.spoken,
          priority: 3,
          interrupts: false,
          urgent: false,
        });
      }
      setScreen({ name: "summary", summary });
    },
    [speaker],
  );
  const info = (name: ExerciseName) => settings.exercises.find((e) => e.name === name)!;

  if (screen.name === "live") {
    return (
      <Live
        key={screen.set}
        settings={settings}
        exercise={info(screen.exercise)}
        goal={goal}
        speaker={speaker}
        muted={muted}
        onMute={setMuted}
        onFinish={finish}
        onLeave={choose}
      />
    );
  }
  if (screen.name === "summary") {
    return (
      <SummaryScreen
        summary={screen.summary}
        exercise={info(screen.summary.exercise)}
        onAgain={() => start(screen.summary.exercise)}
        onOther={choose}
      />
    );
  }
  return (
    <Choose
      exercises={settings.exercises}
      goals={settings.goals}
      goal={goal}
      onGoal={setGoal}
      onStart={start}
    />
  );
}
