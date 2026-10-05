/** Workspace navigation. Sections land in the phases named on each row. */

interface Section {
  id: string;
  label: string;
  phase: number | null;
}

const SECTIONS: Section[] = [
  { id: "status", label: "System status", phase: null },
  { id: "chat", label: "Chat", phase: 1 },
  { id: "documents", label: "Documents", phase: 4 },
  { id: "tasks", label: "Tasks & reminders", phase: 7 },
  { id: "memory", label: "Memory", phase: 5 },
  { id: "traces", label: "Traces", phase: 1 },
];

export function LeftRail({
  active,
  onSelect,
}: {
  active: string;
  onSelect: (id: string) => void;
}) {
  return (
    <nav className="rail rail--left" aria-label="Workspace">
      <div className="brand">
        <span className="brand__mark" aria-hidden="true" />
        <span className="brand__name">Grounded</span>
      </div>
      <ul className="nav">
        {SECTIONS.map((section) => {
          const available = section.phase === null;
          return (
            <li key={section.id}>
              <button
                type="button"
                className="nav__item"
                aria-current={active === section.id ? "page" : undefined}
                disabled={!available}
                onClick={() => onSelect(section.id)}
              >
                <span>{section.label}</span>
                {!available && <span className="mono nav__phase">P{section.phase}</span>}
              </button>
            </li>
          );
        })}
      </ul>
      <div className="spacer" />
      <p className="rail__foot mono">phase 0 — foundations</p>
    </nav>
  );
}
