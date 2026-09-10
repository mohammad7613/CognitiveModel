from typing import Tuple, List
from numpy.typing import NDArray
import numpy as np
# This is just for test standalone execution of the script
if __name__ == "__main__" and (__package__ is None or __package__ == ""):
    import os, sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from tasks.base_tasks import (
        State, Action, Observation, TabularPOMDPTask, _normalize, _log, softmax
    )
else:
    from .base_tasks import (
        State, Action, Observation, TabularPOMDPTask, _normalize, _log, softmax
    )

# The following code is going to be used in the original usage of a package
# from .base_tasks import (
#     State,
#     Action,
#     Observation,
#     TabularPOMDPTask,
#     _normalize,
#     _log,
#     softmax
# )


# =========================
# A tiny T-maze-like POMDP for testing
# =========================
class TMazeMini(TabularPOMDPTask):
    """
    Places: CENTER, LEFT, RIGHT, LOWER; Contexts: L-reward, R-reward
    States S = 8 (place×ctx), Actions U=4, Observations O=7
    Horizon H=2 (two decisions per trial).
    """
    def __init__(self, p_reward: float = 0.98):
        CENTER, LEFT, RIGHT, LOWER = 0, 1, 2, 3
        LCTX, RCTX = 0, 1

        places = [CENTER, LEFT, RIGHT, LOWER]
        contexts = [LCTX, RCTX]

        def idx(place, ctx): return place + 4 * ctx

        # labels
        states = [State(f"{p}_{c}") for c in contexts for p in places]
        actions = [Action(n) for n in ["CENTER", "LEFT", "RIGHT", "LOWER"]]
        obs = [Observation(n) for n in ["center", "cueL", "cueR", "L_reward", "L_norew", "R_reward", "R_norew"]]

        S = len(states); U = len(actions); O = len(obs); H = 2
        # A (O,S)
        A = np.zeros((O, S))
        for ctx in contexts:
            A[0, idx(CENTER, ctx)] = 1.0
        A[1, idx(LOWER, LCTX)] = 1.0
        A[2, idx(LOWER, RCTX)] = 1.0
        # left arm
        A[3, idx(LEFT, LCTX)] = p_reward;  A[4, idx(LEFT, LCTX)] = 1-p_reward
        A[3, idx(LEFT, RCTX)] = 1-p_reward;A[4, idx(LEFT, RCTX)] = p_reward
        # right arm
        A[5, idx(RIGHT, RCTX)] = p_reward; A[6, idx(RIGHT, RCTX)] = 1-p_reward
        A[5, idx(RIGHT, LCTX)] = 1-p_reward;A[6, idx(RIGHT, LCTX)] = p_reward
        A = _normalize(A, axis=0)

        # B (U,S,S): move to chosen place (keep context); L/R absorbing
        B = np.zeros((U, S, S))
        for ctx in contexts:
            for place_from in places:
                s_from = idx(place_from, ctx)
                for a, place_to in enumerate(places):
                    s_to = idx(place_to, ctx)
                    B[a, s_from, s_to] = 1.0

        # Prior D: start center; unknown context (0.5/0.5)
        D = np.zeros(S); D[idx(CENTER, LCTX)] = 0.5; D[idx(CENTER, RCTX)] = 0.5

        # Preferences over outcomes (reward +3, norew -3)
        Uvec = np.zeros(O)
        Uvec[3] = +3.0; Uvec[5] = +3.0
        Uvec[4] = -3.0; Uvec[6] = -3.0
        C_log = _log(softmax(Uvec))

        # Policies: the classic 10 two-step policies
        c, L, R, lo = 0, 1, 2, 3
        policies = np.vstack([
            np.array([[c, c], [c, L], [c, R], [c, lo]]),
            np.array([[L, L], [R, R]]),
            np.array([[lo, c], [lo, L], [lo, R], [lo, lo]]),
        ])

        super().__init__(states=states, actions=actions, observations=obs,
                         T=B, O=A.T, Horizon=H, D=D)
        self.C_log = np.tile(C_log[None, :], (H, 1))
        self.policies = policies


if __name__ == "__main__":
    task = TMazeMini(p_reward=0.98)
    print(task.T)
    print("#############################")
    print(task.O)