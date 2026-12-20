import { Figure } from "../Figure";
import type { ExerciseInfo, ExerciseName } from "../protocol";

interface Props {
  exercises: ExerciseInfo[];
  goals: number[];
  goal: number | null;
  onGoal: (goal: number | null) => void;
  onStart: (exercise: ExerciseName) => void;
}

/** The sports hall from above: one half of the court per exercise, the rep goal in the middle. */
export function Choose({ exercises, goals, goal, onGoal, onStart }: Props) {
  const options: (number | null)[] = [null, ...goals];
  const at = options.indexOf(goal);
  const move = (by: number) => onGoal(options[at + by] ?? null);

  return (
    <main className="hall choose">
      <header>
        <h1 className="brand">FormGuard</h1>
        <p>Pick an exercise. Your coach counts, watches your form and tells you what to fix.</p>
      </header>

      <div className="court">
        {exercises.map((exercise) => (
          <button key={exercise.name} className="half" onClick={() => onStart(exercise.name)}>
            <span className="half-title">{exercise.title}</span>
            <span className="half-camera">{exercise.camera}</span>
            <Figure exercise={exercise.name} label={`A skeleton doing ${exercise.title}`} />
            <span className="button main">Start {exercise.title.toLowerCase()}</span>
          </button>
        ))}

        <div className="centre" role="group" aria-label="Rep goal">
          <span>Rep goal</span>
          <output aria-live="polite">{goal ?? "None"}</output>
          <div className="stepper">
            <button onClick={() => move(-1)} disabled={at <= 0} aria-label="Lower goal">
              −
            </button>
            <button
              onClick={() => move(1)}
              disabled={at >= options.length - 1}
              aria-label="Higher goal"
            >
              +
            </button>
          </div>
        </div>
      </div>

      <footer>
        <p>Your video stays on this computer and is never saved.</p>
        <p>Form feedback only, not a medical diagnosis.</p>
      </footer>
    </main>
  );
}
