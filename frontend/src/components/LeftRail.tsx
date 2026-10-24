import { ThemeToggle } from "./ThemeToggle";

/** Workspace navigation, account and theme. */

interface Section {
  id: string;
  label: string;
}

const SECTIONS: Section[] = [
  { id: "chat", label: "Chat" },
  { id: "documents", label: "Documents" },
  { id: "tasks", label: "Tasks & reminders" },
  { id: "memory", label: "Memory" },
  { id: "traces", label: "Traces" },
  { id: "status", label: "System status" },
];

export function LeftRail({
  active,
  onSelect,
  email,
  onSignOut,
}: {
  active: string;
  onSelect: (id: string) => void;
  email: string | null;
  onSignOut: () => void;
}) {
  return (
    <nav className="rail rail--left" aria-label="Workspace">
      <div className="brand">
        <span className="brand__mark" aria-hidden="true" />
        <span className="brand__name">Grounded</span>
      </div>
      <ul className="nav">
        {SECTIONS.map((section) => (
          <li key={section.id}>
            <button
              type="button"
              className="nav__item"
              aria-current={active === section.id ? "page" : undefined}
              onClick={() => onSelect(section.id)}
            >
              <span>{section.label}</span>
            </button>
          </li>
        ))}
      </ul>
      <div className="spacer" />
      <div className="rail__account">
        <ThemeToggle />
        {email && (
          <p className="rail__who mono" title={email}>
            {email}
          </p>
        )}
        <button type="button" className="linkish" onClick={onSignOut}>
          Sign out
        </button>
      </div>
    </nav>
  );
}
