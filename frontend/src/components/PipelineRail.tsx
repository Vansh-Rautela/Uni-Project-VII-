import { LIFECYCLE, type Stage, type StageState } from "../lib/lifecycle";

/**
 * The trace panel's permanent spine.
 *
 * The nine stages are the architecture, so the rail is structure rather than
 * decoration: its order is the request's order, and the connector between
 * rows is what makes the sequence readable at a glance. Once a request has
 * run, each row gains its latency, model and expandable payload; until a
 * stage exists, it says which phase builds it instead of showing an empty
 * success state.
 */

const STATE_LABEL: Record<StageState, string> = {
  built: "built",
  stubbed: "stub",
  planned: "planned",
};

const STATE_PILL: Record<StageState, string> = {
  built: "pill--ok",
  stubbed: "pill--warn",
  planned: "pill--idle",
};

function StageRow({ stage, index }: { stage: Stage; index: number }) {
  return (
    <li className={`stage stage--${stage.state}`}>
      <div className="stage__gutter" aria-hidden="true">
        <span className="stage__marker mono">{index + 1}</span>
      </div>
      <div className="stage__body">
        <div className="stage__head">
          <span className="stage__name">{stage.name}</span>
          <span className={`pill ${STATE_PILL[stage.state]}`}>{STATE_LABEL[stage.state]}</span>
        </div>
        <p className="stage__role">{stage.role}</p>
        {stage.state !== "built" && (
          <p className="stage__meta mono">
            {stage.state === "stubbed" ? "real implementation in" : "built in"} phase{" "}
            {stage.phase}
          </p>
        )}
      </div>
    </li>
  );
}

export function PipelineRail() {
  const built = LIFECYCLE.filter((s) => s.state === "built").length;
  const stubbed = LIFECYCLE.filter((s) => s.state === "stubbed").length;

  return (
    <aside className="rail rail--right" aria-labelledby="pipeline-heading">
      <header className="rail__head">
        <h4 id="pipeline-heading">Request pipeline</h4>
        <span className="mono rail__count">
          {built}/{LIFECYCLE.length} built{stubbed > 0 && `, ${stubbed} stubbed`}
        </span>
      </header>
      <p className="rail__intro">
        Every response is reconstructible from these nine stages. Run a request and each one
        reports its input, output, latency and model.
      </p>
      <ol className="stages">
        {LIFECYCLE.map((stage, i) => (
          <StageRow key={stage.id} stage={stage} index={i} />
        ))}
      </ol>
    </aside>
  );
}
