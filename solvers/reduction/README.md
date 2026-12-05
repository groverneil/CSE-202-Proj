# Reduction solver

```python
from nxncube import Cube
from solvers.reduction import ReductionSolver

cube = Cube(6)
solver = ReductionSolver()
result = solver.solve(cube, cube.scramble())
print(result.summary())   # reduction n=6: ok, ... moves
print(result.phases)      # centers, edges, 3x3
```

Solves **any legal scramble of any n x n x n cube** by *reducing* it to a 3×3 and finishing
with Kociemba's two-phase algorithm — an alternative to the piece-by-piece `CommutatorSolver`.
Needs the `reduction` extra for the solver that finishes the 3×3:

```
pip install -e .[reduction]   # installs the kociemba package
```

| file | contents |
|---|---|
| `solver.py` | `ReductionSolver(Solver)` and `_Reducer`: the per-size tables, centre/edge macros and the four phases |

## Idea

A turn only ever sends a piece to a slot of the same kind, so an n×n×n cube is a 3×3 whose
centres and edges have been split into many pieces. **Reduction** puts those pieces back
together so the puzzle behaves exactly like a 3×3, then solves that 3×3.

- **Centre block.** The (n−2)×(n−2) grid of centre pieces on a face, made one solid colour.
- **Dedge.** The (n−2) wings along an edge (plus the middle edge on odd n), paired so they
  move as a single 3×3 edge.
- Outer-face turns permute whole centre blocks and whole dedges without breaking them, so a
  reduced cube is solved with ordinary 3×3 face turns.

## Algorithm

1. **Orientation.** Odd n has fixed centres: rotate the whole cube so they match the home
   orientation (colour `f` on face `f`). Even n has none, so home is a free choice.
2. **Centres.** Solve each centre orbit with **centre commutators** — pure 3-cycles that move
   only centre pieces of one orbit, so finished centres (and every other orbit) stay put. The
   3-cycles are found by a small commutator search per size and aimed with short setups.
3. **Edges.** Pair the wings with centre-safe 3-cycles: on odd n each wing is matched to the
   middle edge already in its slot, on even n to home. Two reduction parities are fixed with
   algorithms:
   - **OLL parity** (a wing orbit left as an odd permutation): an inner slice flips its
     parity, then centres are re-solved and the wings re-paired.
   - **PLL parity** (even n: an odd 3×3 corner permutation with solved edges, which Kociemba
     rejects): swap one dedge pair, which flips the 3×3 edge-permutation parity to match.
4. **3×3.** Read the reduced cube as a 3×3 facelet string and solve it with `kociemba`; its
   face turns map straight onto the n-cube's outer turns. `n = 2` is handled as a 3×3 with
   fabricated solved edges and centres (with a quarter-turn retry for odd corner parity).

## Notes

This follows the reduction method in the project PDF. Two details differ from that
pseudocode, both debugged into a form that works for every n: the final 3×3 uses the
`kociemba` package (the PDF names Kociemba but ships no solver), and centres/edges are placed
with centre-safe 3-cycle commutators rather than the intuitive slice-and-undo loop, which was
far harder to make correct across sizes. The commutator solver's library is **not** reused;
this package finds its own macros.
