"""Reduction solver: reduce an n x n x n cube to a 3x3, then finish with Kociemba.

Classic big-cube reduction, built from scratch (see README-style notes below and the
project PDF):

1. **Orientation.** For odd n, rotate the whole cube so the fixed centres match the home
   orientation (colour ``f`` on face ``f``); even n has no fixed centre, so home is a free
   choice.
2. **Centres.** Solve every centre orbit with centre commutators -- pure 3-cycles that move
   only centre pieces of one orbit, so finished centres and every other orbit stay put.
3. **Edges.** Pair the wings so each dedge (the (n-2) wings around an edge, plus the middle
   edge on odd n) behaves as one 3x3 edge. Wings are paired with centre-safe 3-cycles; on
   odd n they are matched to the middle edge already sitting in each slot, on even n to home.
   Two reduction parities are handled with algorithms: a wing-orbit odd permutation ("OLL
   parity") is cured by an inner slice followed by re-solving centres and re-pairing wings,
   and an odd 3x3 corner permutation with solved edges ("PLL parity", even n only) is cured
   by swapping one dedge pair before the 3x3 solve.
4. **3x3.** Read the reduced cube as a 3x3 and solve it with Kociemba's two-phase algorithm
   (the ``kociemba`` package); its face turns map straight onto the n-cube's outer turns.

``ReductionSolver`` is size agnostic and caches one reducer per cube size.
"""

from __future__ import annotations

import kociemba
import numpy as np

from nxncube.geometry import Axis, Face
from nxncube.move import Move
from nxncube.notation import parse

from ..base import Solver

# kociemba reads the 6 faces in this order, each 9 stickers row by row as seen from outside.
_KOCIEMBA_FACES = (Face.U, Face.R, Face.F, Face.D, Face.L, Face.B)


def _inv(seq):
    return [m.inverse() for m in reversed(seq)]


def _simplify(seq):
    """Merge neighbouring turns of the same axis and layers; drop the ones that cancel."""
    out: list[Move] = []
    for m in seq:
        if out and out[-1].axis == m.axis and out[-1].layers == m.layers:
            t = (out[-1].turns + m.turns) % 4
            out.pop()
            if t:
                out.append(Move(m.axis, m.layers, t))
        else:
            out.append(m)
    return out


class _Reducer:
    """The per-size reduction engine: tables, macros and the phase procedures for one n."""

    def __init__(self, cube, max_setup: int = 2):
        self.c = cube
        self.N = cube.num_stickers
        self.ident = np.arange(self.N)
        self.moves = tuple(cube.moves())
        self.perm = {m: np.asarray(cube.perm(m)) for m in self.moves}
        self.orbits = tuple(cube.orbits())
        self.orb_of = np.full(self.N, -1)
        self.piece_of = np.full(self.N, -1)
        for oi, o in enumerate(self.orbits):
            for pi, fs in enumerate(o.facelets):
                self.orb_of[fs] = oi
                self.piece_of[fs] = pi
        self.center_oi = [oi for oi, o in enumerate(self.orbits) if o.kind == "center"]
        self.wing_oi = [oi for oi, o in enumerate(self.orbits) if o.kind == "wing"]
        self.midedge_oi = [oi for oi, o in enumerate(self.orbits) if o.kind == "middle_edge"]
        self.has_mid = bool(self.midedge_oi)
        self.goal = np.frombuffer(cube.solved(), dtype=np.uint8)
        if cube.n > 2:
            self._build_setups(max_setup)
            self.base = self._find_macros()

    # ---- tables ---------------------------------------------------------------------

    def _seq_perm(self, seq):
        p = self.ident
        for m in seq:
            p = p[self.perm[m]]
        return p

    def _sequences(self, k):
        """Every k-move sequence with no two neighbouring turns of the same axis+layers."""
        out = [[]]
        for _ in range(k):
            out = [seq + [m] for seq in out for m in self.moves
                   if not (seq and seq[-1].axis == m.axis and seq[-1].layers == m.layers)]
        return out

    def _build_setups(self, k):
        setups = [[]]
        for j in range(1, k + 1):
            setups += self._sequences(j)
        setups.sort(key=len)
        self.setups = setups
        self.setup_len = np.array([len(s) for s in setups])
        self.max_setup = k
        self.setup_perms = np.stack([self._seq_perm(s) for s in setups]).astype(np.int32)

    def _find_macros(self, max_per_orbit: int = 40):
        """Pure 3-cycles confined to one centre or wing orbit, from commutators ``[A, b]``.

        ``A`` ranges over single moves, move pairs and ``x y x'`` conjugates (the shapes real
        commutators use); the shortest sequence per distinct effect is kept, with its inverse
        (the other 3-cycle direction)."""
        As = self._sequences(1) + self._sequences(2)
        As += [[x, y, x.inverse()] for x in self.moves for y in self.moves
               if x.axis != y.axis and x.turns != 2]
        want = set(self.center_oi) | set(self.wing_oi)
        found: dict[int, dict] = {oi: {} for oi in want}
        for A in As:
            pa, pai = self._seq_perm(A), self._seq_perm(_inv(A))
            for b in self.moves:
                p = pa[self.perm[b]][pai][self.perm[b.inverse()]]
                moved = np.flatnonzero(p != self.ident)
                if len(moved) == 0:
                    continue
                orbs = set(self.orb_of[moved].tolist())
                if len(orbs) != 1:
                    continue
                oi = orbs.pop()
                if oi not in want or len(set(self.piece_of[moved].tolist())) > 3:
                    continue
                key = (moved.tobytes(), p[moved].tobytes())
                seq = A + [b] + _inv(A) + [b.inverse()]
                prev = found[oi].get(key)
                if prev is None or len(seq) < len(prev[0]):
                    found[oi][key] = (seq, moved.astype(np.int32), p[moved].astype(np.int32))
        out = {}
        for oi, eff in found.items():
            macros = []
            for seq, dst, src in sorted(eff.values(), key=lambda e: len(e[0]))[:max_per_orbit]:
                macros.append((tuple(seq), dst, src))
                macros.append((tuple(_inv(seq)), src, dst))
            out[oi] = macros
        return out

    # ---- orbit solving (shared by centres and wings) --------------------------------

    def _scan(self, s, macros, sub, need, g, target):
        """First conjugate ``S X S'`` (rows of ``sub`` are the setup permutations) that sets
        every ``target`` facelet to its goal colour and keeps every ``need`` facelet."""
        for mv, dst, src in macros:
            cdst, csrc = sub[:, dst], sub[:, src]
            newval = s[csrc]
            ok = ((newval == g[cdst]) | ~need[cdst]).all(axis=1)
            ok &= (cdst[:, :, None] == target).any(axis=2).sum(axis=1) == len(target)
            hits = np.flatnonzero(ok)
            if len(hits):
                return int(hits[0]), mv
        return None

    def _place(self, s, oi, target, need, g):
        """Shortest conjugate placing the whole piece ``target`` (all its facelets) while
        keeping ``need``: setup tiers up to ``max_setup``, then a one-move fallback."""
        macros = self.base[oi]
        tiers = [int((self.setup_len <= k).sum()) for k in range(self.max_setup + 1)]
        for end in tiers[1:]:
            hit = self._scan(s, macros, self.setup_perms[:end], need, g, target)
            if hit is not None:
                r, mv = hit
                S = list(self.setups[r])
                return S + list(mv) + _inv(S)
        longest = np.flatnonzero(self.setup_len == self.setup_len.max())
        base = self.setup_perms[longest]
        for m in self.moves:
            hit = self._scan(s, macros, base[:, self.perm[m]], need, g, target)
            if hit is not None:
                r, mv = hit
                S = list(self.setups[longest[r]]) + [m]
                return S + list(mv) + _inv(S)
        return None

    def _solve_orbit(self, s, oi, g):
        """Greedy placement for one orbit. Returns (moves, state, solved?); ``solved?`` is
        False when it is left with a permutation no 3-cycle can fix (odd parity)."""
        fac = self.orbits[oi].facelets
        out = []
        for _ in range(2000):
            done = (s[fac] == g[fac]).all(axis=1)
            if done.all():
                return out, s, True
            need = np.zeros(self.N, dtype=bool)
            need[fac[done].ravel()] = True
            for p in np.flatnonzero(~done):
                needp = need.copy()
                needp[fac[p]] = True
                seq = self._place(s, oi, fac[p], needp, g)
                if seq is not None:
                    s = np.frombuffer(self.c.apply_moves(s.tobytes(), seq), dtype=np.uint8).copy()
                    out += seq
                    break
            else:
                return out, s, False
        return out, s, False

    def _solve_group(self, s, ois, g):
        out = []
        for oi in ois:
            mv, s, ok = self._solve_orbit(s, oi, g)
            out += mv
            if not ok:
                return out, s, oi
        return out, s, None

    # ---- orientation ----------------------------------------------------------------

    def orientation_moves(self, s):
        """Whole-cube rotation that brings the fixed centres to the home orientation (odd n)."""
        arr = np.frombuffer(s, dtype=np.uint8)
        fixed = [o for o in self.orbits if o.kind == "fixed_center"]
        if not fixed:
            return []
        fac = np.concatenate([o.facelets.ravel() for o in fixed])
        rots = {a: self.c.rotation(a) for a in Axis}
        seen = {self.ident.tobytes(): []}
        frontier = [(self.ident, [])]
        while frontier:
            nxt = []
            for p, mv in frontier:
                for a in Axis:
                    q = p[np.asarray(self.c.perm(rots[a]))]
                    if q.tobytes() not in seen:
                        seen[q.tobytes()] = mv + [rots[a]]
                        nxt.append((q, mv + [rots[a]]))
            frontier = nxt
        for pb, mv in seen.items():
            p = np.frombuffer(pb, dtype=np.int64)
            if np.array_equal(arr[p][fac], self.goal[fac]):
                return mv
        raise RuntimeError("no orientation matches the fixed centres")

    # ---- edges ----------------------------------------------------------------------

    def build_wing_goal(self, s):
        """Goal colours for the wings. On odd n each wing must match the middle edge already
        in its slot, so the dedge is a consistent unit; even n has no middle edge, so home."""
        if not self.has_mid:
            return self.goal
        n = self.c.n
        mid = n // 2
        s = np.frombuffer(s, dtype=np.uint8)
        g = self.goal.copy()
        for oi in self.wing_oi:
            for fs in self.orbits[oi].facelets:
                for fl in fs:
                    f, r, cc = fl // (n * n), (fl // n) % n, fl % n
                    rr = mid if 0 < r < n - 1 else r
                    c2 = mid if 0 < cc < n - 1 else cc
                    g[fl] = s[f * n * n + rr * n + c2]
        return g

    def _parity_slice(self, oi):
        """An inner-slice quarter turn that flips wing-orbit ``oi``'s permutation parity
        without moving the middle edges (so the wing goal stays valid)."""
        fac = self.orbits[oi].facelets.ravel()
        mid_fac = (np.concatenate([self.orbits[j].facelets.ravel() for j in self.midedge_oi])
                   if self.midedge_oi else np.zeros(0, dtype=int))
        for m in self.moves:
            if m.turns != 1 or len(m.layers) != 1:
                continue
            layer = next(iter(m.layers))
            if layer in (0, self.c.n - 1):
                continue
            pm = self.perm[m]
            if (pm[fac] == fac).all():
                continue
            if len(mid_fac) and not (pm[mid_fac] == mid_fac).all():
                continue
            return m
        return None

    def _dedge_swap_goal(self, wgoal):
        """``wgoal`` with the UF and UB dedges' wings swapped -- one dedge transposition. This
        is an even wing permutation (so the solver can reach it) and flips the 3x3 edge-
        permutation parity, curing PLL parity on even cubes."""
        n = self.c.n
        y2 = np.asarray(self.c.perm(self.c.rotation(Axis.Y, 2)))
        g = wgoal.copy()
        for oi in self.wing_oi:
            for fs in self.orbits[oi].facelets:
                faces = {int(fl) // (n * n) for fl in fs}
                if faces in ({0, 2}, {0, 5}):  # U+F or U+B
                    for fl in fs:
                        g[fl] = wgoal[y2[fl]]
        return g

    def _pair_wings(self, s, wgoal):
        """Pair the wings to ``wgoal``, fixing wing (OLL) parity with an inner slice followed
        by re-solving centres and re-pairing. Returns (moves, state) or None."""
        out = []
        for _ in range(12):
            mv, s2, stuck = self._solve_group(s.copy(), self.wing_oi, wgoal)
            if stuck is None:
                return out + mv, s2
            m = self._parity_slice(stuck)
            if m is None:
                return None
            s = np.frombuffer(self.c.apply_moves(s.tobytes(), [m]), dtype=np.uint8).copy()
            out += [m]
            cmv, s, cstuck = self._solve_group(s, self.center_oi, self.goal)
            out += cmv
            if cstuck is not None:
                return None
            wgoal = self.build_wing_goal(s.tobytes())
        return None

    # ---- 3x3 extraction -------------------------------------------------------------

    def _three_str(self, s):
        """Reduced cube as a kociemba facelet string (n >= 3). Reads corners, one middle-edge
        / representative-wing per edge, and the centre colour of each face."""
        n = self.c.n
        s = np.frombuffer(s, dtype=np.uint8)
        rep = (0, n // 2, n - 1)
        mid = n // 2
        letter = {int(s[int(f) * n * n + mid * n + mid]): f.name for f in Face}
        out = []
        for f in _KOCIEMBA_FACES:
            for rr in range(3):
                for cc in range(3):
                    out.append(letter[int(s[int(f) * n * n + rep[rr] * n + rep[cc]])])
        return "".join(out)

    def _two_str(self, s):
        """Fabricated 3x3 string for a 2x2: real corners, solved edges and centres."""
        s = np.frombuffer(s, dtype=np.uint8)
        out = []
        for f in _KOCIEMBA_FACES:
            for rr in range(3):
                for cc in range(3):
                    if rr in (0, 2) and cc in (0, 2):
                        col = int(s[int(f) * 4 + (0 if rr == 0 else 1) * 2 + (0 if cc == 0 else 1)])
                        out.append(Face(col).name)
                    else:
                        out.append(f.name)
        return "".join(out)

    def _kociemba(self, string):
        sol = kociemba.solve(string)
        return parse(sol, self.c.n) if sol.strip() else []

    # ---- entry point ----------------------------------------------------------------

    def solve(self, state):
        """Return labelled phases ``[(label, moves), ...]`` solving ``state``."""
        if self.c.n == 2:
            return [("3x3", self._solve_2x2(state))]

        phases = []
        s = np.frombuffer(state, dtype=np.uint8).copy()

        orient = self.orientation_moves(s.tobytes())
        s = np.frombuffer(self.c.apply_moves(s.tobytes(), orient), dtype=np.uint8).copy()
        cmv, s, cstuck = self._solve_group(s, self.center_oi, self.goal)
        if cstuck is not None:
            raise RuntimeError("reduction stuck solving centres")
        phases.append(("centers", _simplify(orient + cmv)))

        wgoal = self.build_wing_goal(s.tobytes())
        res = self._pair_wings(s, wgoal)
        if res is None:
            raise RuntimeError("reduction stuck pairing edges")
        emv, s = res
        s = np.frombuffer(s, dtype=np.uint8).copy()

        if self.c.is_solved(s.tobytes()):
            phases.append(("edges", _simplify(emv)))
            return phases

        # Try the 3x3 directly; if kociemba rejects it (PLL parity), swap one dedge and retry.
        for swap in (False, True):
            if swap:
                res = self._pair_wings(s, self._dedge_swap_goal(wgoal))
                if res is None:
                    raise RuntimeError("reduction stuck fixing PLL parity")
                mv2, s = res
                s = np.frombuffer(s, dtype=np.uint8).copy()
                emv += mv2
            try:
                km = self._kociemba(self._three_str(s.tobytes()))
            except ValueError:
                if swap:
                    raise
                continue
            phases.append(("edges", _simplify(emv)))
            phases.append(("3x3", km))
            return phases
        raise RuntimeError("reduction failed to produce a solvable 3x3")

    def _solve_2x2(self, state):
        # An odd corner permutation makes the fabricated 3x3 unsolvable; one quarter turn fixes it.
        for extra in ([], parse("U", 2)):
            try:
                return extra + self._kociemba(self._two_str(self.c.apply_moves(state, extra)))
            except ValueError:
                continue
        raise RuntimeError("could not solve 2x2")


class ReductionSolver(Solver):
    """Reduce to a 3x3 (centres, then edge pairing), then solve with Kociemba. Any n."""

    name = "reduction"

    def __init__(self, max_setup: int = 2) -> None:
        super().__init__()
        self.max_setup = max_setup
        self._reducers: dict[int, _Reducer] = {}

    def reducer(self, cube) -> _Reducer:
        r = self._reducers.get(cube.n)
        if r is None:
            r = self._reducers[cube.n] = _Reducer(cube, self.max_setup)
        return r

    def _solve(self, cube, state):
        phases = self.reducer(cube).solve(state)
        return [(label, mv) for label, mv in phases if mv] or [("solution", [])]
