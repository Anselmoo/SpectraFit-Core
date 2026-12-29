/**
 * Tabs — underline-only destination switcher.
 *
 * A row of mono, letter-spaced labels over a hairline, with a 2px accent
 * underline marking the active tab — no pill or segmented-control background;
 * the underline alone carries the state.
 *
 * The tabs are the top-level navigation, so they have real ARIA tab semantics:
 * role="tablist" on the container, role="tab" + aria-selected + roving tabindex
 * + arrow/Home/End key navigation on each button, and a companion <TabPanel>
 * for role="tabpanel". `blurb` is an optional line under a label.
 */
import { useRef } from "react";
import type { CSSProperties, KeyboardEvent, ReactElement, ReactNode } from "react";

export interface TabItem<T extends string = string> {
  id: T;
  label: string;
  /** Optional one-line description rendered under the label. */
  blurb?: string;
}

export interface TabsProps<T extends string = string> {
  tabs: TabItem<T>[];
  /** Currently active tab id — Tabs is a controlled component; the caller owns the state (e.g. hash-routed nav). */
  activeId: T;
  onChange: (id: T) => void;
  /** Accessible name for the tablist landmark, e.g. "Narrative navigation". */
  "aria-label"?: string;
  /** Prefix for the generated tab/panel ids used to pair aria-controls with aria-labelledby. */
  idBase?: string;
}

/** Stable id for a tab's `<button role="tab">`, shared with TabPanel's aria-labelledby. */
export function tabElementId(idBase: string, id: string): string {
  return `${idBase}-tab-${id}`;
}

/** Stable id for a tab's `role="tabpanel"`, shared with Tabs' aria-controls. */
export function tabPanelElementId(idBase: string, id: string): string {
  return `${idBase}-panel-${id}`;
}

export function Tabs<T extends string = string>({
  tabs,
  activeId,
  onChange,
  idBase = "tabs",
  ...ariaProps
}: TabsProps<T>): ReactElement {
  const buttonRefs = useRef<Array<HTMLButtonElement | null>>([]);

  function activate(index: number) {
    const wrapped = (index + tabs.length) % tabs.length;
    const target = tabs[wrapped];
    buttonRefs.current[wrapped]?.focus();
    onChange(target.id);
  }

  function onKeyDown(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    switch (event.key) {
      case "ArrowRight":
        event.preventDefault();
        activate(index + 1);
        break;
      case "ArrowLeft":
        event.preventDefault();
        activate(index - 1);
        break;
      case "Home":
        event.preventDefault();
        activate(0);
        break;
      case "End":
        event.preventDefault();
        activate(tabs.length - 1);
        break;
      default:
        break;
    }
  }

  return (
    <div
      role="tablist"
      aria-label={ariaProps["aria-label"]}
      style={{
        display: "flex",
        gap: "var(--space-1)",
        borderBottom: "1px solid var(--border-subtle)",
        width: "100%",
      }}
    >
      {tabs.map((tab, index) => {
        const active = tab.id === activeId;
        return (
          <button
            key={tab.id}
            ref={(el) => {
              buttonRefs.current[index] = el;
            }}
            id={tabElementId(idBase, tab.id)}
            role="tab"
            type="button"
            aria-selected={active}
            aria-controls={tabPanelElementId(idBase, tab.id)}
            tabIndex={active ? 0 : -1}
            onClick={() => onChange(tab.id)}
            onKeyDown={(event) => onKeyDown(event, index)}
            style={{
              flex: 1,
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              gap: 2,
              padding: "var(--space-2) var(--space-3)",
              background: "transparent",
              border: "none",
              borderBottom: active ? "2px solid var(--system-blue)" : "2px solid transparent",
              marginBottom: "-1px",
              cursor: "pointer",
              fontFamily: "var(--font-mono)",
              fontSize: "0.78rem",
              fontWeight: 600,
              letterSpacing: "0.03em",
              color: active ? "var(--system-blue)" : "var(--text-secondary)",
              transition: "color var(--motion-fast), border-color var(--motion-fast)",
            }}
          >
            <span>{tab.label}</span>
            {tab.blurb ? (
              <span
                style={{
                  fontFamily: "var(--font-body)",
                  fontSize: "0.72rem",
                  fontWeight: 400,
                  letterSpacing: "normal",
                  opacity: active ? 0.85 : 0.65,
                  color: active ? "var(--system-blue)" : "var(--text-secondary)",
                }}
              >
                {tab.blurb}
              </span>
            ) : null}
          </button>
        );
      })}
    </div>
  );
}

export function TabPanel({
  id,
  idBase = "tabs",
  style,
  children,
}: {
  id: string;
  idBase?: string;
  style?: CSSProperties;
  children: ReactNode;
}): ReactElement {
  return (
    <div id={tabPanelElementId(idBase, id)} role="tabpanel" aria-labelledby={tabElementId(idBase, id)} tabIndex={0} style={style}>
      {children}
    </div>
  );
}
