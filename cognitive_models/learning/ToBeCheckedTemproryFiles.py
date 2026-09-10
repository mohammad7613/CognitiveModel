# cognitive_models/learning/base_active_inference.py

from abc import ABC, abstractmethod
from typing import Any, List, Dict, Tuple, Optional, Callable
import numpy as np
from itertools import product
from scipy.special import logsumexp
from scipy.special import psi
import matplotlib.pyplot as plt


def _log(x: np.ndarray, eps: float = 1e-16) -> np.ndarray:
    return np.log(np.asarray(x, dtype=float) + eps)




def _normalize(p: np.ndarray, axis: Optional[int] = None, eps: float = 1e-16) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    s = np.sum(p, axis=axis, keepdims=True)
    return p / (s + eps)




def softmax(x: np.ndarray, temp: float = 1.0, axis: int = -1) -> np.ndarray:
    z = x / max(temp, 1e-16)
    z = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)




def cat_sample(p: np.ndarray, rng: np.random.Generator) -> int:
    p = _normalize(p)
    return int(rng.choice(len(p), p=p))



class EFEActionSelectionMixin:
    A: np.ndarray # (S, O)
    C: np.ndarray # (O,)
    gamma: float # precision γ
    policies: np.ndarray # (P, H)
    Horizon: int
    Q_s_pi: Optional[np.ndarray] = None
    compute_Q_s_pi_callback: Optional[Callable[[List[int]], np.ndarray]] = None

    def _ambiguity_vector(self) -> np.ndarray:
        """Compute per‑state ambiguity H[s] = H[P(o|s)]."""
        A = _normalize(self.A, axis=0) # (O,S) columns sum to 1
        # entropy over outcomes for each state: H = −Σ_o P(o|s) log P(o|s)
        Hs = -np.sum(A * _log(A), axis=0) # (S,)
        return Hs
    

    def compute_expected_free_energy(self, observations: Optional[List[int]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns:
        G   : (P,) expected free energy per policy (future segment)
        Q_pi: (P,) posterior over policies σ( -F - γ*G ) including observed-segment free energy F
        """
        # Ensure we have Q(s_tau | pi)
        if self.Q_s_pi is None:
            if self.compute_Q_s_pi_callback is None:
                raise RuntimeError("Q_s_pi not set and no compute_Q_s_pi_callback provided.")
            self.Q_s_pi = self.compute_Q_s_pi_callback(observations or [])

        P = self.policies.shape[0]
        H = self.Horizon
        S = self.A.shape[1]
        O = self.A.shape[0]
        t_obs = min(len(observations or []), H)

        if getattr(self, "C", None) is None:
            self.C = np.zeros(O)

        # --- Precompute helpers
        A = self.A.T
        Acol = _normalize(A, axis=0)         # (O,S) columns sum to 1
        logA = _log(self.A)                       # (O,S) safe log P(o|s)
        H_vec = -np.sum(Acol * _log(Acol), axis=0)  # (S,) ambiguity per state H[P(o|s)]

        # Transition logs per action
        # self.B has shape (U,S,S) with B[u][s_from, s_to] = P(s_to|s_from,u)
        logB = _log(self.B)                        # (U,S,S)
        logD = _log(self.D)                        # (S,)

        # --- 1) G(π): future-risk + ambiguity (sum over ALL τ=0..H-1, as per planning horizon)
        G = np.zeros(P)
        for p_idx in range(P):
            s_pi = self.Q_s_pi[p_idx]  # (H,S)
            for tau in range(H):
                s_tau = _normalize(s_pi[tau])
                o_pred = _normalize(Acol @ s_tau)          # (O,)
                risk = float(np.dot(o_pred, (_log(o_pred) - self.C)))  # D[Q(o|π)||P(o)] term
                ambiguity = float(np.dot(s_tau, H_vec))                # E_Q[ H[P(o|s)] ]
                G[p_idx] += risk + ambiguity

        # --- 2) F(π): observed-segment free energy (accuracy + dynamics + entropy)
        #     F = Στ [ -E_Q ln P(oτ|sτ) ]  + [ -s1·ln D  - Στ>1 sτ · ( (ln B_{uτ-1})^T sτ-1 ) ]  + Στ sτ·ln sτ
        #     Only τ < t_obs contribute (observed epochs).
        F = np.zeros(P)
        for p_idx in range(P):
            s_pi = self.Q_s_pi[p_idx]  # (H,S)
            # entropy/complexity + likelihood accuracy
            for tau in range(t_obs):
                s_tau = _normalize(s_pi[tau])
                # entropy term: + E_Q ln Q(sτ) = Σ s sτ ln sτ
                F[p_idx] += float(np.dot(s_tau, _log(s_tau)))
                # accuracy term: - E_Q ln P(oτ|sτ) = - Σ s sτ ln A[oτ, s]
                o_idx = int(observations[tau])
                F[p_idx] += - float(np.dot(s_tau, logA[o_idx, :]))

            # prior over initial state (only if we have at least one observed epoch)
            if t_obs >= 1:
                s1 = _normalize(s_pi[0])
                F[p_idx] += - float(np.dot(s1, logD))

            # dynamics over observed transitions (τ=1..t_obs-1)
            for tau in range(1, t_obs):
                s_prev = _normalize(s_pi[tau - 1])
                s_cur  = _normalize(s_pi[tau])
                u_prev = int(self.policies[p_idx, tau - 1])  # action at previous step under policy π
                # E_Q ln P(sτ|sτ-1,u) = s_cur · ( (ln B_u)^T s_prev )
                m = logB[u_prev].T @ s_prev    # (S,)
                F[p_idx] += - float(np.dot(s_cur, m))

        # --- 3) Policy posterior with BOTH terms
        Q_pi = softmax(-(F + self.gamma * G))

        return G, Q_pi

    def select_policy_and_action(self, observations: Optional[List[int]] = None) -> Dict[str, np.ndarray]:
        """
        Compute EFE, obtain posterior over policies, and select the first action of the MAP policy.
        Returns dict with keys: G, Q_pi, best_policy_idx, best_policy, next_action
        """
        G, Q_pi = self.compute_expected_free_energy(observations)
        best_idx = int(np.argmax(Q_pi))
        best_policy = self.policies[best_idx]
        next_action = int(best_policy[0]) # action at τ=1
        return {
        "G": G,
        "Q_pi": Q_pi,
        "best_policy_idx": best_idx,
        "best_policy": best_policy,
        "next_action": next_action,
        }





# ----------------------- numerics -----------------------

def _log(x: np.ndarray, eps: float = 1e-16) -> np.ndarray:
    return np.log(np.asarray(x, dtype=float) + eps)

def _normalize(p: np.ndarray, axis: Optional[int] = None, eps: float = 1e-16) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    s = np.sum(p, axis=axis, keepdims=True)
    return p / (s + eps)

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)

# ----------------------- core class -----------------------

class ExpectedFreeEnergy:
    """
    Compute policy EFE (future) + VFE (observed) and posterior over policies.

    Shapes:
      A : (O, S)  likelihood,   A[o, s] = P(o | s)
      B : (U, S, S) transitions, B[u, s_from, s_to] = P(s_to | s_from, u)
      D : (S,)     prior over initial state
      policies : (P, H) integer actions for each policy over horizon H
      C : (O,) or (H, O) log-preferences over outcomes; if (O,) it is time-invariant
      E : (P,) prior over policies (unnormalized or normalized). If None -> uniform
      gamma : scalar precision γ
      q_s_pi_callback : function that returns Q(s_tau | pi) with shape (P, H, S) given observations list[int]

    Conventions:
      - Observations are indices oτ (ints in 0..O-1).
      - t_obs = len(observations) is the number of observed epochs (clipped to H).
      - G(π) sums over τ = t_obs .. H-1  (future only)
      - F(π) sums over τ = 0 .. t_obs-1  (observed only)
      - Policy posterior: softmax( ln E - F - γ G ).
    """

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        D: np.ndarray,
        policies: np.ndarray,
        C: Optional[np.ndarray] = None,
        E: Optional[np.ndarray] = None,
        gamma: float = 1.0,
        q_s_pi_callback: Optional[Callable[[List[int]], np.ndarray]] = None,
    ):
        # store model
        self.A = np.asarray(A, dtype=float)         # (O,S)
        self.B = np.asarray(B, dtype=float)         # (U,S,S)
        self.D = _normalize(np.asarray(D, dtype=float).ravel())  # (S,)
        self.policies = np.asarray(policies, dtype=int)          # (P,H)
        self.P, self.H = self.policies.shape
        self.S = self.A.shape[1]
        self.O = self.A.shape[0]

        # preferences (log-probabilities)
        if C is None:
            self.C = np.zeros((self.H, self.O))     # neutral, time-varying shape for convenience
        else:
            C = np.asarray(C, dtype=float)
            if C.ndim == 1:
                self.C = np.tile(C[None, :], (self.H, 1))  # (H,O)
            elif C.ndim == 2:
                assert C.shape == (self.H, self.O), "If C is 2D, expected shape (H,O)"
                self.C = C
            else:
                raise ValueError("C must have shape (O,) or (H,O)")

        # policy prior (log)
        if E is None:
            self.logE = np.zeros(self.P)
        else:
            E = np.asarray(E, dtype=float).ravel()
            self.logE = _log(_normalize(E))

        self.gamma = float(gamma)
        self.q_s_pi_callback = q_s_pi_callback

        # precomputations
        self._A_norm = _normalize(self.A, axis=0)   # columns are P(o|s)
        self._H_vec = -np.sum(self._A_norm * _log(self._A_norm), axis=0)  # ambiguity per state (S,)
        self._logA = _log(self.A)                   # for F accuracy terms
        self._logB = _log(self.B)                   # for F dynamics terms
        self._logD = _log(self.D)

    # ------------ public API ------------

    def compute(
        self,
        q_s_pi: Optional[np.ndarray] = None,
        observations: Optional[List[int]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Compute:
          - G : (P,) expected free energy over future only
          - F : (P,) variational free energy over observed segment only
          - Q_pi : (P,) policy posterior softmax( ln E - F - gamma G )

        Args:
          q_s_pi: (P,H,S) beliefs about states under each policy and horizon.
                  If None, q_s_pi_callback(observations) is used.
          observations: list of observed outcomes indices (length t_obs ≤ H).

        Returns dict with keys: 'G','F','Q_pi'
        """
        if observations is None:
            observations = []
        t_obs = min(len(observations), self.H)

        if self.q_s_pi is None:
            # if self.q_s_pi_callback is None:
            #     raise RuntimeError("q_s_pi not provided and q_s_pi_callback is None.")
            self.variational_belief_update_with_horizon(observations=observations)
        # q_s_pi = np.asarray(q_s_pi, dtype=float)
        assert self.q_s_pi.shape == (self.P, self.H, self.S), f"q_s_pi must be (P,H,S), got {q_s_pi.shape}"

        # normalize Q(s) per (p, tau)
        self.q_s_pi = _normalize(self.q_s_pi, axis=2)

        # compute G (future only) and F (observed only)
        G = self._compute_G_future(self.q_s_pi, start_tau=t_obs)   # τ = t_obs..H-1
        F = self._compute_F_observed(self.q_s_pi, observations, t_obs)

        # policy posterior
        Q_pi = softmax(self.logE - F - self.gamma * G)

        return {"G": G, "F": F, "Q_pi": Q_pi}

    # ------------ internals ------------

    def _compute_G_future(self, q_s_pi: np.ndarray, start_tau: int) -> np.ndarray:
        """
        G(pi) = sum_{tau >= start_tau} [ risk + ambiguity ]
          risk      = q(o_tau|pi) · ( log q(o_tau|pi) - C_tau )
          ambiguity = q(s_tau|pi) · H_vec
        """
        G = np.zeros(self.P)
        if start_tau >= self.H:
            return G  # no future left

        for p in range(self.P):
            for tau in range(start_tau, self.H):
                s_tau = q_s_pi[p, tau]                         # (S,)
                o_pred = _normalize(self._A_norm @ s_tau)      # (O,)
                risk = float(o_pred @ (_log(o_pred) - self.C[tau]))
                ambiguity = float(s_tau @ self._H_vec)
                G[p] += risk + ambiguity
        return G

    def _compute_F_observed(self, q_s_pi: np.ndarray, observations: List[int], t_obs: int) -> np.ndarray:
        """
        F over observed epochs only:
          F = Σ_{τ=0}^{t_obs-1} [ + E_Q ln Q(sτ)  - E_Q ln P(oτ|sτ) ]
              + [ - s1 · ln D ]
              + Σ_{τ=1}^{t_obs-1} [ - E_Q ln P(sτ | s_{τ-1}, u_{τ-1}) ]

        where:
          E_Q ln P(oτ|sτ) = Σ_s q(sτ) ln A[oτ, s]
          E_Q ln P(sτ|s_{τ-1}, u) = q(sτ) · ( (ln B_u)^T q(s_{τ-1}) )
        """
        F = np.zeros(self.P)
        if t_obs == 0:
            return F

        for p in range(self.P):
            # entropy + accuracy
            for tau in range(t_obs):
                s_tau = q_s_pi[p, tau]                 # (S,)
                F[p] += float(s_tau @ _log(s_tau))     # + E ln Q
                o_idx = int(observations[tau])
                F[p] += - float(s_tau @ self._logA[o_idx, :])  # - E ln P(o|s)

            # initial prior term
            s1 = q_s_pi[p, 0]
            F[p] += - float(s1 @ self._logD)

            # dynamics terms over observed transitions
            for tau in range(1, t_obs):
                s_prev = q_s_pi[p, tau - 1]
                s_cur  = q_s_pi[p, tau]
                u_prev = int(self.policies[p, tau - 1])  # action at τ-1 under policy p
                m = self._logB[u_prev].T @ s_prev        # (S,)
                F[p] += - float(s_cur @ m)

        return F
    def variational_belief_update_with_horizon(self, observations, n_iter: int = 5):
            """
            Perform variational message passing for Q(s_tau | π) over horizon H for all policies.
            Observations known only up to t_obs.
            """
            t_obs = len(observations)
            H = self.Horizon
            S = self.A.shape[0]
            P = self.policies.shape[0]

            # Iterate over all policies
            for pi_idx in np.arange(P):
                Q_pi = np.ones((H, S)) / S  # initialize uniformly

                for _ in range(n_iter):
                    new_Q = np.zeros_like(Q_pi)

                    for tau in range(H):
                        # Observation term
                        if tau < t_obs:
                            obs_term = self.logA[:, observations[tau]]
                        else:
                            obs_term = np.zeros(S)

                        # Message from previous state
                        if tau > 0:
                            B_prev = self.logB[self.policies[pi_idx, tau - 1]]
                            past_msg = np.dot(Q_pi[tau - 1], B_prev)
                        else:
                            past_msg = self.logD.flatten()

                        # Message from next state
                        if tau < H - 1:
                            B_next = self.logB[self.policies[pi_idx, tau]]
                            future_msg = np.dot(B_next, Q_pi[tau + 1])
                        else:
                            future_msg = np.zeros(S)

                        # Combine terms
                        log_q = obs_term + past_msg + future_msg
                        new_Q[tau] = self.softmax(log_q)

                    Q_pi = new_Q

                self.q_s_pi[pi_idx] = Q_pi

            return self.q_s_pi
    # ----------------------- Helpers: action & policy monitors -----------------------
    def policy_to_action_distribution(self,tau: int) -> np.ndarray:
        """
        Compute action distribution at time tau by marginalizing policy posterior.
        Q(u_tau=u) = sum_pi Q(pi) * 1[policies[pi, tau] == u]
        """
        P = self.policies.shape[0]
        U = self.B.shape[0]
        counts = np.zeros(U)
        for p in range(P):
            counts[self.policies[p, tau]] += self.q_s_pi[p]
        return _normalize(counts)

    def states_to_outcome_prefs_from_state_prefs(self, pref_states: np.ndarray) -> np.ndarray:
        """
        If preferences are defined over *states* (desired state distribution),
        induce outcome preferences:   P(o) = A * P_desired_state   → C = log P(o)
        A expected (O,S). pref_states is (S,) prob vector.
        """
        pref_states = _normalize(pref_states)
        P_o = _normalize(self.A @ pref_states)
        self.C = _log(P_o)    