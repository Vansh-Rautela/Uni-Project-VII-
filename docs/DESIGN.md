# Frontend design

## The read

This is an instrument, not a document and not a consumer chat app. Its reason
to exist is transparency: the project's stated goal is that a response be
reconstructible from its trace, and the UI is where that becomes visible. So
information design leads — summary before detail, state encoded in form as
well as colour, and data typeset as data.

## Palette

Cyan-biased cool neutrals. The neutrals carry a hint of the accent hue so they
read as chosen rather than inherited; a pure mid-grey would read as a default.

| Token | Light | Dark | Role |
|---|---|---|---|
| `--paper` | `#f6f8f9` | `#0c1216` | page ground |
| `--surface` | `#ffffff` | `#131c21` | cards, rails |
| `--line` | `#d9e1e5` | `#24333a` | separators |
| `--ink` | `#0e1419` | `#e8eef0` | primary text |
| `--muted` | `#56676f` | `#8ea3ac` | secondary text |
| `--accent` | `#0b6e99` | `#4fb3dc` | citations, links, focus |
| `--ok` | `#1d7a4d` | `#4cc189` | passing verification |
| `--warn` | `#9a6400` | `#d79a2b` | degraded, needs clarification |
| `--crit` | `#a82c2c` | `#e8706e` | failed verification |

Semantic good/warn/critical sit deliberately **off** the accent hue. In a
system whose whole job is reporting whether something was verified, state must
never read as emphasis, and emphasis must never read as state.

## Type

Three faces, each with a job:

* **Archivo** (600/700) — display: headings, panel titles, the wordmark. A
  tight grotesk with enough character to carry a title at small sizes.
* **IBM Plex Sans** (400/500/600) — UI and body. Engineering-native, pairs
  cleanly with Archivo's tighter forms.
* **IBM Plex Mono** (400/500) — **all data**: chunk ids, latencies,
  confidences, token counts, model names, JSON payloads. With
  `font-variant-numeric: tabular-nums`, so columns of figures align.

The mono face is not a stylistic flourish here. Most of what this interface
displays *is* data, and setting it as data is what makes a trace scannable.

## Layout

A three-pane console: navigation rail, work area, inspector rail.

```
┌──────────┬───────────────────────────┬──────────────────┐
│ Grounded │  System status            │ Request pipeline │
│          │                           │                  │
│ ▸ Status │  ┌────────┐ ┌────────┐    │  ① NLP analysis  │
│   Chat P1│  │database│ │embedder│    │  │               │
│   Docs P4│  │  ok    │ │  ok    │    │  ② Ambiguity gate│
│   Tasks  │  └────────┘ └────────┘    │  │               │
│   Memory │  ┌────────┐               │  ③ Memory        │
│   Traces │  │  llm   │               │  │               │
│          │  │  ok    │               │  ⋮  (9 stages)   │
│  phase 0 │  └────────┘               │                  │
└──────────┴───────────────────────────┴──────────────────┘
```

**The pipeline rail is the signature element.** It renders the ten lifecycle
stages in order, connected by a vertical rule. The numbering earns its place
because the content genuinely is a sequence — stage 4 cannot run before
stage 3 — so the structure encodes something true rather than decorating a
list.

The rail has two modes. Idle, it documents the lifecycle. Once a request has
run it becomes a readout of *that* request: per stage, what happened, which
agent did it, and how long it took, with each bar scaled against the slowest
stage. The bar is the point — a column of numbers makes you read, a column of
bars makes the shape of the latency visible at a glance, and in practice it is
how the Supervisor's cost became obvious. Stages that did not run this time
are dimmed rather than hidden, so "skipped" stays distinguishable from
"absent".

The rail deliberately stops at the summary. Full payloads, the verification
report and the tool-call table live in the **Traces** panel, because summary
before detail means the rail has to stay scannable at a glance.

Assistant prose is capped at `68ch`; data tables and wide payloads scroll
inside their own containers so the page body never scrolls sideways.

## Honesty in the interface

Navigation items and pipeline stages that are not built yet show the phase
number that builds them, rather than rendering an empty success state. Every
stage is now built, so the header reads "10/10 built"; the mechanism is kept
because the next stage added must be able to show itself as unbuilt again.
This costs nothing and keeps the UI from implying capability the code does not
have — the same standard the documentation is held to.

The same rule governs what the console says when nothing happened. A request
the Supervisor routed to no agent used to produce "I was not able to produce
an answer for that", which is true and useless. It now names the decision and
its reason, because a routing choice the user can see is one they can argue
with.

## Themes

Both themes are designed, not inverted, and both are reachable: a three-state
control in the rail footer offers Auto, Light and Dark. "Auto" stamps nothing
on the root element and lets `prefers-color-scheme` decide; an explicit choice
stamps `data-theme` and persists. A designed theme no one can select is a
theme that does not exist.

Tokens are defined three times: the
bare `:root` block carries the complete light palette, a
`prefers-color-scheme: dark` block guarded with `:root:not([data-theme="light"])`
redefines them for the default "system" setting, and `:root[data-theme="dark"]`
redefines them again so an explicit choice wins either way. No colour is ever
declared only inside a media or `[data-theme]` block, and `body` paints an
explicit token background.
