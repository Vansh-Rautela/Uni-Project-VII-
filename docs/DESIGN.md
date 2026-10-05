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

**The pipeline rail is the signature element.** It renders the nine
lifecycle stages in order, connected by a vertical rule. The numbering earns
its place because the content genuinely is a sequence — stage 4 cannot run
before stage 3 — so the structure encodes something true rather than
decorating a list. Once a request has run, each row carries its latency bar,
model badge and expandable payload.

Assistant prose is capped at `68ch`; data tables and wide payloads scroll
inside their own containers so the page body never scrolls sideways.

## Honesty in the interface

Navigation items and pipeline stages that are not built yet show the phase
number that builds them, rather than rendering an empty success state. The
rail header reads "0/9 built" today. This costs nothing and keeps the UI from
implying capability the code does not have — the same standard the
documentation is held to.

## Themes

Both themes are designed, not inverted. Tokens are defined three times: the
bare `:root` block carries the complete light palette, a
`prefers-color-scheme: dark` block guarded with `:root:not([data-theme="light"])`
redefines them for the default "system" setting, and `:root[data-theme="dark"]`
redefines them again so an explicit choice wins either way. No colour is ever
declared only inside a media or `[data-theme]` block, and `body` paints an
explicit token background.
