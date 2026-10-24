import { useState } from "react";
import { applyTheme, readTheme, type Theme } from "../lib/theme";

const OPTIONS: { value: Theme; label: string; title: string }[] = [
  { value: "system", label: "Auto", title: "Follow the system setting" },
  { value: "light", label: "Light", title: "Always light" },
  { value: "dark", label: "Dark", title: "Always dark" },
];

/** Both themes are designed rather than inverted, so both are reachable. */
export function ThemeToggle() {
  const [theme, setTheme] = useState<Theme>(readTheme);

  return (
    <div className="themer" role="group" aria-label="Colour theme">
      {OPTIONS.map((option) => (
        <button
          key={option.value}
          type="button"
          className="themer__btn"
          title={option.title}
          aria-pressed={theme === option.value}
          onClick={() => {
            applyTheme(option.value);
            setTheme(option.value);
          }}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}
