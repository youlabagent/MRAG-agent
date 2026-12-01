"""The data-flow graph of a run, derived from its manifest.

The runner executes a fixed, ordered list of steps; the order is written in code, not scheduled
from declared dependencies. This module recovers the dependencies that actually occurred: a step
depends on an earlier step when it was given a path that the earlier step wrote (or a directory
containing one). A step that is given a path written ONLY by a later step would be a back edge,
so a run whose manifest has none of those executed in a topological order of its own data flow:
the graph is acyclic.

    mrag dag runs/<study>/output/manifest.json [--dot graph.dot]

Needs a manifest that records step inputs (``"inputs"``, written since this module was added).
"""
from __future__ import annotations

import json
from pathlib import Path


def _under(p: str, d: str) -> bool:
    d = d.rstrip("/")
    return p == d or p.startswith(d + "/")


def _steps(manifest: dict) -> list[dict]:
    steps = manifest.get("steps") or []
    if isinstance(steps, dict):
        steps = [dict(name=k, **v) for k, v in steps.items()]
    return steps


def build(manifest: dict) -> dict:
    """Return {"nodes", "edges", "back_edges", "recorded"}; edges are (producer, consumer) indexes."""
    steps = _steps(manifest)
    outs = [[o["path"] for o in (s.get("outputs") or []) if isinstance(o, dict) and o.get("path")]
            for s in steps]
    ins = [[i["path"] for i in (s.get("inputs") or []) if isinstance(i, dict) and i.get("path")]
           for s in steps]
    edges, back = set(), []
    for j, paths in enumerate(ins):
        for p in paths:
            hits = [i for i, o in enumerate(outs)
                    if i != j and any(_under(p, q) or _under(q, p) for q in o)]
            earlier = [i for i in hits if i < j]
            edges.update((i, j) for i in earlier)
            if hits and not earlier:
                back.append((j, hits[0], p))     # reads a path that only a later step wrote
    return {"nodes": [s.get("name", "?") for s in steps], "edges": sorted(edges),
            "back_edges": back, "recorded": any(ins)}


def to_dot(g: dict) -> str:
    lines = ["digraph mrag {", "  rankdir=LR;"]
    lines += [f'  n{i} [label="{i}: {n}"];' for i, n in enumerate(g["nodes"])]
    lines += [f"  n{a} -> n{b};" for a, b in g["edges"]]
    return "\n".join(lines + ["}"])


def check(manifest_path: str, dot: str | None = None) -> int:
    g = build(json.loads(Path(manifest_path).read_text()))
    n, e = len(g["nodes"]), len(g["edges"])
    print(f"steps: {n}   data-flow edges: {e}")
    if not g["recorded"]:
        print("this manifest does not record step inputs (written before `mrag dag` existed); "
              "the dependencies cannot be derived from it")
        return 2
    for j, i, p in g["back_edges"]:
        print(f"BACK EDGE: step {j} ({g['nodes'][j]}) reads {p}, written only by later step "
              f"{i} ({g['nodes'][i]})")
    if g["back_edges"]:
        print("acyclic: not shown -- the execution order is NOT a topological order of the recorded "
              "data flow (%d back edge(s) above)" % len(g["back_edges"]))
    else:
        print("acyclic: yes -- every recorded input was written by an earlier step, so the execution "
              "order is a topological order of the recorded data flow")
    if dot:
        Path(dot).write_text(to_dot(g))
        print(f"graph written to {dot}")
    return 0 if not g["back_edges"] else 1
