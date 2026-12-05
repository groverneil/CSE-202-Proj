"""Solvers for nxncube cubes. One module per solution; all subclass ``Solver``.

    solvers/
        base.py          Solver, SolveResult (the interface; no solving logic)
        conformance.py   assert_solver_conforms(...) for testing any solver
        <name>.py        one solver per module, e.g. bfs.py, ida_star.py, kociemba.py
        commutator/      CommutatorSolver: piece-by-piece pure commutators, any n (see its README)
        reduction/       ReductionSolver: reduce to a 3x3, then Kociemba, any n (see its README)
"""

from .base import Solver, SolveResult, quarter_turns

__all__ = ["Solver", "SolveResult", "quarter_turns"]
