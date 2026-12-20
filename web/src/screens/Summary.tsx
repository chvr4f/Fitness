import { Figure } from "../Figure";
import { FIGURE_PARTS } from "../pose";
import type { ExerciseInfo, Summary as SummaryData } from "../protocol";

interface Props {
  summary: SummaryData;
  exercise: ExerciseInfo;
  onAgain: () => void;
  onOther: () => void;
}

const times = (n: number, unit: string) => `${n} ${unit}${n === 1 ? "" : "s"}`;

export function Summary({ summary, exercise, onAgain, onOther }: Props) {
  const { reps, average, mistake, goal } = summary;
  const toFix = reps.filter((rep) => rep.faults.length > 0).length;
  const good = reps.length - toFix;
  const marked = mistake
    ? (FIGURE_PARTS[mistake.label] ?? exercise.faultGroups[mistake.label] ?? [])
    : [];
  const buttons = (
    <div className="summary-buttons">
      <button className="button main" onClick={onAgain} autoFocus>
        Go again
      </button>
      <button className="button" onClick={onOther}>
        Other exercise
      </button>
    </div>
  );

  if (reps.length === 0) {
    return (
      <main className="hall notice">
        <h1>No {exercise.unit}s counted</h1>
        <p>
          {exercise.checks.still.help}. The coach says “Ready. Go!” when counting starts. Then do
          your reps with your whole body in the picture.
        </p>
        {buttons}
      </main>
    );
  }

  return (
    <main className="hall summary">
      <section className="result">
        <h1>
          <span className="result-count">{reps.length}</span>
          {reps.length === 1 ? exercise.unit : `${exercise.unit}s`}
        </h1>
        <p className="result-line">
          {toFix === 0 ? "Every rep was good" : `${good} good, ${toFix} to fix`}
          {goal !== null &&
            (reps.length >= goal ? ". Goal reached!" : `. Your goal was ${goal}.`)}
        </p>
        <p className="result-score">
          <strong>{average}</strong> average score out of 100
        </p>
        {buttons}
      </section>

      <section className="tip">
        {mistake ? (
          <>
            <h2>{mistake.title}</h2>
            <p>{mistake.text}</p>
            <div className="compare">
              <figure>
                <Figure
                  exercise={exercise.name}
                  mistake={mistake.label}
                  marked={marked}
                  label={`The mistake: ${exercise.faults[mistake.label]}`}
                />
                <figcaption>
                  <span className="badge bad">!</span> Like this in {times(mistake.count, "rep")}
                </figcaption>
              </figure>
              <figure>
                <Figure
                  exercise={exercise.name}
                  like={mistake.label}
                  marked={marked}
                  label="The right way"
                />
                <figcaption>
                  <span className="badge good">✓</span> Do this
                </figcaption>
              </figure>
            </div>
          </>
        ) : (
          <>
            <h2>Keep it up</h2>
            <p>I found nothing to correct. Try a few more reps next time.</p>
            <div className="compare">
              <figure>
                <Figure exercise={exercise.name} label={`A good ${exercise.unit}`} />
              </figure>
            </div>
          </>
        )}
      </section>

      <section className="reps">
        <h2>Rep by rep</h2>
        <ol>
          {reps.map((rep) => (
            <li key={rep.index} className={rep.faults.length ? "bad" : "good"}>
              <span className="rep-number">{rep.index}</span>
              <span className={`badge ${rep.faults.length ? "bad" : "good"}`} aria-hidden="true">
                {rep.faults.length ? "!" : "✓"}
              </span>
              <span className="rep-score">{rep.score}</span>
              <span className="rep-advice">
                {rep.faults.length
                  ? rep.faults.map((fault) => exercise.faults[fault]).join(", ")
                  : "Good rep"}
              </span>
            </li>
          ))}
        </ol>
      </section>
      <p className="disclaimer">Form feedback only, not a medical diagnosis.</p>
    </main>
  );
}
