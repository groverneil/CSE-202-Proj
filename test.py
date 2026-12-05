from nxncube import Cube
from solvers.reduction import ReductionSolver

cube = Cube(5)
scramble = cube.scramble()
result = ReductionSolver().solve(cube, scramble)
print(result.summary())   # e.g. "commutator n=5: ok, 551 moves"
print(result.phases)      # one phase per orbit (corners, wings, centers, ...)

from nxncube.viz import Open3DViewer, Timeline
Open3DViewer(cube).play(Timeline.from_result(cube, result, speed=4))
