"""Benchmark the reduction solver: n = 2..10, 25 full scrambles each.

    python solvers/reduction/experiments/run_sweep.py [--sizes 2-10] [--runs 25]

Every solve goes through ``Solver.solve`` on one ``ReductionSolver`` instance, so timing,
legality and correctness are the solver interface's own, and ``solver.history`` /
``solver.metrics()`` are the official record. Writes to ``results/``:

    runs.csv        one row per solve (for plotting)
    summary.csv     solver.metrics(n) per n, plus that size's reducer stats
    extremes.json   the shortest and longest solve per n (scramble + phased solution)

Scrambles are ``cube.scramble(rng=Random(1000 * n + seed))`` at the default length, the
same seeding as ``solvers.conformance``. Each size's ``_Reducer`` (centre/wing commutator
macros and setup tables) is built once up front and timed separately, so the per-solve
``seconds`` are pure solve time; ``reducer_build_seconds`` in summary.csv holds the build.

Reduction is slow at large n, so the three result files are written **per n**: each size's
rows are merged into whatever is already on disk the moment it finishes, replacing only that
size's earlier rows. So you can sweep one size at a time and keep the rest --

    python solvers/reduction/experiments/run_sweep.py --sizes 4
    python solvers/reduction/experiments/run_sweep.py --sizes 8-10

-- and interrupting (Ctrl-C) only loses the size in progress, not the finished ones.

This mirrors ``solvers/commutator/experiments/run_sweep.py``. The reduction solver has
three phases -- ``centers``, ``edges`` and ``3x3`` (just ``3x3`` on a 2x2) -- so per-phase
move counts and reducer-table stats replace the commutator's per-piece-kind counts and
library stats.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import resource
import time
from pathlib import Path

from tqdm import tqdm

from nxncube import Cube, format_moves
from solvers.reduction import ReductionSolver

RESULTS = Path(__file__).resolve().parent / "results"
PHASES = ("centers", "edges", "3x3")

RUN_FIELDS = [
    "n", "seed", "pieces", "scramble_length", "legal", "correct", "moves", "qtm",
    "moves_per_piece", "seconds", "cpu_seconds",
    *(f"moves_{p}" for p in PHASES), "phases", "max_rss_mb",
]
SUMMARY_FIELDS = [
    "n", "pieces", "solves", "correct", "success_rate", "time_total", "time_mean",
    "time_max", "length_mean", "length_min", "length_max", "qtm_mean",
    "reducer_macros_kept", "reducer_setups", "reducer_setup_table_mb",
    "reducer_center_orbits", "reducer_wing_orbits", "reducer_build_seconds", "max_rss_mb",
]


def parse_sizes(text: str) -> list[int]:
    if "-" in text:
        lo, hi = text.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in text.split(",")]


def rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if r > 2**24 else r / 2**10  # bytes on macOS, KiB on Linux


def reducer_stats(reducer) -> dict:
    """Parallel to commutator ``Library.stats``: sizes of the tables this reducer built.
    A 2x2 needs no commutator macros or setup tables, so those are zero."""
    macros = getattr(reducer, "base", {})
    setups = getattr(reducer, "setups", [])
    setup_perms = getattr(reducer, "setup_perms", None)
    return {
        "macros_kept": sum(len(v) for v in macros.values()),
        "setups": len(setups),
        "setup_table_mb": (setup_perms.nbytes / 2**20) if setup_perms is not None else 0.0,
        "center_orbits": len(reducer.center_oi),
        "wing_orbits": len(reducer.wing_oi),
    }


# ---- per-n merge: keep finished sizes, replace the one(s) just run ----------------------

def _load_runs() -> dict[int, list[dict]]:
    p = RESULTS / "runs.csv"
    if not p.exists():
        return {}
    by_n: dict[int, list[dict]] = {}
    with open(p, newline="") as f:
        for row in csv.DictReader(f):
            by_n.setdefault(int(row["n"]), []).append(row)
    return by_n


def _load_summary() -> dict[int, dict]:
    p = RESULTS / "summary.csv"
    if not p.exists():
        return {}
    with open(p, newline="") as f:
        return {int(row["n"]): row for row in csv.DictReader(f)}


def _load_extremes() -> dict[int, list[dict]]:
    p = RESULTS / "extremes.json"
    if not p.exists():
        return {}
    by_n: dict[int, list[dict]] = {}
    for e in json.loads(p.read_text()):
        by_n.setdefault(int(e["n"]), []).append(e)
    return by_n


def _write_all(runs: dict[int, list[dict]], summary: dict[int, dict],
               extremes: dict[int, list[dict]]) -> None:
    with open(RESULTS / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        w.writeheader()
        for n in sorted(runs):
            w.writerows(sorted(runs[n], key=lambda r: int(r["seed"])))
    with open(RESULTS / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        for n in sorted(summary):
            w.writerow(summary[n])
    flat = [e for n in sorted(extremes) for e in extremes[n]]
    (RESULTS / "extremes.json").write_text(json.dumps(flat, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="2-10")
    ap.add_argument("--runs", type=int, default=25)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    runs, summary, extremes = _load_runs(), _load_summary(), _load_extremes()
    sizes = parse_sizes(args.sizes)
    t_all = time.perf_counter()
    for n in sizes:
        solver = ReductionSolver()  # fresh history so metrics(n) covers only this run
        cube = Cube(n)
        pieces = sum(o.size for o in cube.orbits() if o.kind != "fixed_center")
        t_build = time.perf_counter()
        reducer = solver.reducer(cube)  # build and cache tables once, timed separately
        build_seconds = time.perf_counter() - t_build

        results, run_rows = [], []
        for seed in tqdm(range(args.runs), desc=f"n={n:2d} (reducer {build_seconds:.1f}s)",
                         unit="solve"):
            scramble = cube.scramble(rng=random.Random(1000 * n + seed))
            r = solver.solve(cube, scramble)
            per = {p: 0 for p in PHASES}
            for label, ms in r.phases:
                if label in per:
                    per[label] += len(ms)
            run_rows.append({
                "n": n, "seed": seed, "pieces": pieces, "scramble_length": len(r.scramble),
                "legal": r.legal, "correct": r.correct, "moves": r.length, "qtm": r.qtm,
                "moves_per_piece": round(r.length / pieces, 3),
                "seconds": round(r.seconds, 5), "cpu_seconds": round(r.cpu_seconds, 5),
                **{f"moves_{p}": v for p, v in per.items()},
                "phases": len(r.phases), "max_rss_mb": round(rss_mb()),
            })
            results.append((seed, r))

        m = solver.metrics(n)
        runs[n] = run_rows
        summary[n] = {"n": n, "pieces": pieces, **{k: v for k, v in m.items() if k != "sizes"},
                      **{f"reducer_{k}": v for k, v in reducer_stats(reducer).items()},
                      "reducer_build_seconds": build_seconds, "max_rss_mb": round(rss_mb())}
        # shortest / longest by move count; ties go to the lowest seed
        extremes[n] = []
        for label, (seed, r) in (("shortest", min(results, key=lambda e: (e[1].length, e[0]))),
                                  ("longest", max(results, key=lambda e: (e[1].length, -e[0])))):
            extremes[n].append({
                "n": n, "which": label, "seed": seed, "moves": r.length, "qtm": r.qtm,
                "seconds": r.seconds, "correct": r.correct,
                "scramble": format_moves(r.scramble, n),
                "phases": [[lbl, format_moves(ms, n)] for lbl, ms in r.phases],
            })
        _write_all(runs, summary, extremes)  # durable after each n: Ctrl-C keeps finished sizes
        tqdm.write(f"{time.strftime('%H:%M:%S')} n={n:2d}: {m['correct']}/{m['solves']} correct, "
                   f"moves {m['length_mean']:.0f} (min {m['length_min']}, max {m['length_max']}), "
                   f"time mean {m['time_mean']:.3f}s max {m['time_max']:.3f}s, "
                   f"reducer {build_seconds:.2f}s, rss {rss_mb():.0f} MB")

    done = [r for n in sizes for r in runs.get(n, [])]
    print(f"done: {len(done)} solves for sizes {sizes} in {(time.perf_counter() - t_all) / 60:.1f} min; "
          f"all correct: {all(r['correct'] in (True, 'True') for r in done)}")


if __name__ == "__main__":
    main()
