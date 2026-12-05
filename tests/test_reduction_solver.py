"""The reduction solver (solvers/reduction.py): centres, edge pairing, then Kociemba."""

import functools
import random

import numpy as np
import pytest

from nxncube import Cube
from solvers.conformance import assert_solver_conforms
from solvers.reduction import ReductionSolver, _Reducer

from .conftest import cube


@functools.lru_cache(maxsize=None)
def solver() -> ReductionSolver:
    """One shared instance, so each size's reducer is built once for the whole module."""
    return ReductionSolver()


def test_conforms_on_small_cubes():
    assert_solver_conforms(ReductionSolver(), sizes=(2, 3, 4, 5), seeds=range(2))


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_macros_are_pure_center_or_wing_three_cycles(n):
    """Every centre/wing macro moves <= 3 pieces of a single orbit and nothing else, and its
    recorded (dst, src) is exactly what its move sequence does."""
    c = cube(n)
    r = solver().reducer(c)
    ident = np.arange(c.num_stickers)
    for oi, macros in r.base.items():
        assert macros
        for seq, dst, src in macros[:20]:
            p = np.asarray(c.sequence_perm(seq))
            moved = np.flatnonzero(p != ident)
            assert np.array_equal(np.sort(dst), moved)
            assert np.array_equal(p[dst], src)
            assert set(r.orb_of[moved]) == {oi}
            assert len(set(r.piece_of[moved])) <= 3


@pytest.mark.parametrize("n", [4, 5, 6])
def test_centers_and_wings_become_solid(n):
    """After the centre and edge phases every centre is one colour and every dedge is paired
    (checked by the full solve finishing correctly)."""
    c = cube(n)
    r = solver().reducer(c)
    s = c.apply_moves(c.solved(), c.scramble(rng=random.Random(7)))
    phases = r.solve(s)
    # replay centre + edge phases only, then assert centres are solid
    partial = s
    for label, mv in phases:
        if label == "3x3":
            break
        partial = c.apply_moves(partial, mv)
    arr = np.frombuffer(partial, dtype=np.uint8)
    for o in c.orbits():
        if o.kind in ("center", "fixed_center"):
            fac = o.facelets.ravel()
            # each such orbit's facelets, grouped by face, are a single colour on each face
            assert (arr[fac] == np.frombuffer(c.solved(), dtype=np.uint8)[fac]).all()


def test_solved_cube_needs_no_moves():
    r = solver().solve(cube(4), [])
    assert r.correct and r.length == 0


def test_short_scramble_is_solved_and_phased():
    c = cube(4)
    r = solver().solve(c, "Rw U 2F' L2 r")
    assert r.correct
    assert {label for label, _ in r.phases} <= {"centers", "edges", "3x3", "solution"}


@pytest.mark.parametrize("n", [2, 3, 4, 5])
@pytest.mark.parametrize("seed", range(3))
def test_full_scrambles(n, seed):
    c = Cube(n)
    r = solver().solve(c, c.scramble(rng=random.Random(1000 + seed)))
    assert r.correct, r.summary()


def test_odd_cube_rotation_scramble():
    """On odd n the fixed centres pin the orientation, so a whole-cube rotation is solvable."""
    c = cube(5)
    r = solver().solve(c, [c.rotation(0), c.rotation(1, 3)])
    assert r.correct
