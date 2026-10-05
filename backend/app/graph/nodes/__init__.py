"""Lifecycle nodes, one module per stage of Section 4.4.

Each node is replaced wholesale by a later phase; the graph wiring and the
trace shape stay put (docs/DECISIONS.md #17). A node that has no real
implementation yet records ``status="stub"`` rather than reporting success.
"""
