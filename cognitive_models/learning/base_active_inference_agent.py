
# cognitive_models/learning/base_active_inference.py

from abc import ABC, abstractmethod
from typing import Any, List, Dict, Tuple, Optional, Callable
import numpy as np
from itertools import product
from scipy.special import logsumexp
from scipy.special import psi
import matplotlib.pyplot as plt
from .base_learning import ActiveInferenceAgent
from ..tasks import BasePOMDPTask

#########################################
# Utills
#########################################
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

# =========================================================================================
# Concrete (non-learning) Active Inference Agent
# =========================================================================================
# Assumes you have these base types available:
# - ActiveInferenceAgent (ABC)
# - BasePOMDPTask (with .T (U,S,S), .O (S,O), .D, .states/.actions/.observations, .Horizon)
# If they are in another module, import them before using this class.

class SimpleActiveInferenceAgent(ActiveInferenceAgent):
    """
    Concrete non-learning AIF agent with known A,B,C,D and fixed policy library.
    - exact per-policy state inference q_s_pi
    - VFE F (observed) + EFE G (future) → policy posterior Q(pi)
    - action selection at each decision time from policy-induced action distribution
    """

    def __init__(self,
                 task: BasePOMDPTask,
                 policies: np.ndarray,            # (P,H)
                 C_log: np.ndarray,               # (O,) or (H,O) in log-prob
                 gamma: float = 4.0,              # policy precision on G
                 E_prior: Optional[np.ndarray] = None):  # (P,) optional policy prior
        super().__init__(task)
        # Likelihood A = O^T (O,S)
        self.A = task.O.T.astype(float)
        self.B = task.T.astype(float)                         # (U,S,S)
        self.D = _normalize(np.asarray(task.D, float))        # (S,)
        self.policies = np.asarray(policies, int)             # (P,H)
        self.P, self.H = self.policies.shape
        self.num_actions = self.B.shape[0]
        assert self.H == int(task.Horizon), "policies width must equal task.Horizon"
        self.gamma = gamma

        # Preferences C (H,O)
        C_log = np.asarray(C_log, float)
        if C_log.ndim == 1:
            self.C = np.tile(C_log[None, :], (self.H, 1))
        else:
            assert C_log.shape == (self.H, self.A.shape[0]), "C must be (H,O)"
            self.C = C_log

        # Policy prior logE
        self.logE = np.zeros(self.P) if E_prior is None else _log(_normalize(np.asarray(E_prior, float)))

        # Precomputations
        self._A_norm = _normalize(self.A, axis=0)
        self._H_vec = -np.sum(self._A_norm * _log(self._A_norm), axis=0)  # ambiguity per state (S,)
        self._logA = _log(self.A)
        self._logB = _log(self.B)
        self._logD = _log(self.D)
        self.S = self.A.shape[1]
        self.q_s_pi = np.ones((self.P,self.H,self.S))
        self.q_s_pi = _normalize(self.q_s_pi,axis=2)

        # Running buffers / logs
        self.obs_history: List[int] = []
        self.Qpi_log: List[np.ndarray] = []
        self.Qa_log:  List[np.ndarray] = []
        self.actions: List[int] = []
        self.obs_log: List[int] = []

        # keep beliefs compatible with ABC field (marginal at current time)
        self.belief_state = np.ones(self.num_states) / self.num_states

    # ----------------- ABC interface -----------------
    def update_beliefs(self, observation: Any) -> np.ndarray:
        """
        Update internal observation history, recompute q_s_pi (for diagnostics),
        and update the *marginal* current belief state as the policy-weighted mixture.
        """
        o_idx = self.task._resolve_observation_to_index(observation)
        self.obs_history.append(o_idx)
        t_obs = min(len(self.obs_history), self.H)

        # q_s_pi for diagnostics; mixture to keep ABC's belief_state meaningful
        self._exact_q_s_pi(self.obs_history)
        # compute Q(pi) (we need it to mix states); do not log here to avoid double-logging
        G = self._compute_G_future(start_tau=t_obs)
        F = self._compute_F_observed(self.obs_history, t_obs)
        Q_pi = softmax(self.logE - F - self.gamma * G).ravel()  # (P,)

        # current-time marginal belief over states (use last available tau-1 if you just observed o_{t_obs-1})
        tau_cur = max(0, t_obs - 1)
        q_mix = np.zeros(self.num_states, float)
        for p in range(self.P):
            q_mix += Q_pi[p] * self.q_s_pi[p, tau_cur, :]
        self.belief_state = _normalize(q_mix)
        return self.belief_state

    def select_action(self,
                      observations: Optional[List[int]] = None,
                      tau: Optional[int] = None,
                      sample: bool = False,
                      rng: Optional[np.random.Generator] = None) -> Tuple[int, Dict[str, np.ndarray]]:
        """
        Decide at decision time τ given observations o_0..o_{t_obs-1}.
        Compatible with POMDPEnvironment.run_episode which calls select_action(observations, tau, ...).
        """
        if observations is None:
            observations = list(self.obs_history)
        if tau is None:
            tau = len(observations)  # next decision index

        # Per-policy beliefs
        self._exact_q_s_pi(observations)
        t_obs = min(len(observations), self.H)

        # EFE / VFE and policy posterior
        G = self._compute_G_future(start_tau=t_obs)            # future only
        F = self._compute_F_observed(observations, t_obs)      # observed only
        Q_pi = softmax(self.logE - F - self.gamma * G).ravel()         # (P,)

        # Induced action distribution at time tau
        Qa = self._policy_to_action_dist(Q_pi, tau)

        # logging
        self.Qpi_log.append(Q_pi.copy())
        self.Qa_log.append(Qa.copy())

        # choose action
        if sample:
            rng = np.random.default_rng() if rng is None else rng
            u = int(rng.choice(self.num_actions, p=Qa))
        else:
            u = int(np.argmax(Qa))
        self.actions.append(u)

        # Return action and a small dict with diagnostics
        return u, {"Q_pi": Q_pi, "Qa_tau": Qa, "G": G, "F": F}

    def learn_model_parameters(self, *args, **kwargs):
        """No learning in this simple agent."""
        # A, B, C, D are fixed; nothing to learn
        return

    


    # ----------------- Private internals -----------------
    def _exact_q_s_pi(self, observations: List[int]) -> np.ndarray:
        """
        Exact forward–backward on observed segment; predictive thereafter.
        Returns q_s_pi with shape (P,H,S).
        """
        # O, S = self.A.shape
        # P, H = self.policies.shape
        
        P, H, S = self.P, self.H, self.S
        t_obs = min(len(observations), H)
        Q = np.zeros((self.P,self.H,self.S), float)

        for p in range(P):
            # forward
            log_alpha = np.full((H, S), -np.inf)
            if t_obs >= 1:
                o0 = int(observations[0])
                log_alpha[0] = self._logD + self._logA[o0, :]
                log_alpha[0] -= logsumexp(log_alpha[0])
                for t in range(1, t_obs):
                    u_prev = int(self.policies[p, t-1])
                    log_pred = logsumexp(log_alpha[t-1][:, None] + self._logB[u_prev], axis=0)
                    ot = int(observations[t])
                    log_alpha[t] = log_pred + self._logA[ot, :]
                    log_alpha[t] -= logsumexp(log_alpha[t])
            else:
                log_alpha[0] = self._logD - logsumexp(self._logD)

            # predictive forward
            for t in range(max(1, t_obs), H):
                u_prev = int(self.policies[p, t-1])
                log_pred = logsumexp(log_alpha[t-1][:, None] + self._logB[u_prev], axis=0)
                log_alpha[t] = log_pred - logsumexp(log_pred)

            # backward on observed segment
            log_beta = np.full((H, S), -np.inf)
            if t_obs >= 1:
                log_beta[t_obs-1] = 0.0
                for t in range(t_obs-2, -1, -1):
                    u_prev = int(self.policies[p, t])
                    nxt = self._logA[int(observations[t+1]), :] + log_beta[t+1]
                    log_beta[t] = logsumexp(self._logB[u_prev] + nxt[None, :], axis=1)
                    log_beta[t] -= logsumexp(log_beta[t])

            # combine
            for t in range(t_obs):
                lg = log_alpha[t] + log_beta[t]
                lg -= logsumexp(lg)
                Q[p, t, :] = np.exp(lg)
            for t in range(t_obs, H):
                la = log_alpha[t] - logsumexp(log_alpha[t])
                Q[p, t, :] = np.exp(la)
        
        self.q_s_pi = _normalize(Q, axis=2) 

    def _variational_q_s_pi(self, observations : List[int], n_iter: int = 5) -> np.ndarray:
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


    def _compute_G_future(self, start_tau: int) -> np.ndarray:
        G = np.zeros(self.P)
        if start_tau >= self.H:
            return G
        for p in range(self.P):
            for t in range(start_tau, self.H):
                s_t = self.q_s_pi[p, t]                          # (S,)
                o_pred = _normalize(self._A_norm @ s_t)     # (O,)
                risk = float(o_pred @ (_log(o_pred) - self.C[t]))
                amb  = float(s_t @ self._H_vec)
                G[p] += risk + amb
        return G

    def _compute_F_observed(self, observations: List[int], t_obs: int) -> np.ndarray:
        F = np.zeros(self.P)
        if t_obs == 0:
            return F
        for p in range(self.P):
            # entropy + accuracy
            for t in range(t_obs):
                s_t = self.q_s_pi[p, t]
                F[p] += float(s_t @ _log(s_t))                       # +E ln q
                F[p] += - float(s_t @ self._logA[int(observations[t]), :])  # -E ln p(o|s)
            # initial prior
            F[p] += - float(self.q_s_pi[p, 0] @ self._logD)
            # dynamics over observed transitions
            for t in range(1, t_obs):
                u_prev = int(self.policies[p, t-1])
                m = self._logB[u_prev].T @ self.q_s_pi[p, t-1]
                F[p] += - float(self.q_s_pi[p, t] @ m)
        return F

    def _policy_to_action_dist(self, Q_pi: np.ndarray, tau: int) -> np.ndarray:
        U = self.num_actions
        counts = np.zeros(U, float)
        for p, q in enumerate(Q_pi):
            counts[self.policies[p, tau]] += q
        return _normalize(counts)
    




class GammaUpdateActiveInferenceAgent(ActiveInferenceAgent):
    """
    Concrete non-learning AIF agent with known A,B,C,D and fixed policy library.
    - exact per-policy state inference q_s_pi
    - VFE F (observed) + EFE G (future) → policy posterior Q(pi)
    - action selection at each decision time from policy-induced action distribution
    """

    def __init__(self,
                 task: BasePOMDPTask,
                 policies: np.ndarray,            # (P,H)
                 C_log: np.ndarray,               # (O,) or (H,O) in log-prob
                 gamma: float = 4.0,              # policy precision on G
                 E_prior: Optional[np.ndarray] = None,  # (P,) optional policy prior
                 gamma_learning_rate: float = 0.5,
                 gamma_bounds: Tuple[float, float] = (1e-3, 32.0)):
        super().__init__(task)
        # Likelihood A = O^T (O,S)
        self.A = task.O.T.astype(float)
        self.B = task.T.astype(float)                         # (U,S,S)
        self.D = _normalize(np.asarray(task.D, float))        # (S,)
        self.policies = np.asarray(policies, int)             # (P,H)
        self.P, self.H = self.policies.shape
        self.num_actions = self.B.shape[0]
        assert self.H == int(task.Horizon), "policies width must equal task.Horizon"
        self.gamma = gamma

        # Preferences C (H,O)
        C_log = np.asarray(C_log, float)
        if C_log.ndim == 1:
            self.C = np.tile(C_log[None, :], (self.H, 1))
        else:
            assert C_log.shape == (self.H, self.A.shape[0]), "C must be (H,O)"
            self.C = C_log

        # Policy prior logE
        self.logE = np.zeros(self.P) if E_prior is None else _log(_normalize(np.asarray(E_prior, float)))

        # Precomputations
        self._A_norm = _normalize(self.A, axis=0)
        self._H_vec = -np.sum(self._A_norm * _log(self._A_norm), axis=0)  # ambiguity per state (S,)
        self._logA = _log(self.A)
        self._logB = _log(self.B)
        self._logD = _log(self.D)
        self.S = self.A.shape[1]
        self.q_s_pi = np.ones((self.P,self.H,self.S))
        self.q_s_pi = _normalize(self.q_s_pi,axis=2)

        # Running buffers / logs
        self.obs_history: List[int] = []
        self.Qpi_log: List[np.ndarray] = []
        self.Qa_log:  List[np.ndarray] = []
        self.actions: List[int] = []
        self.obs_log: List[int] = []

        # keep beliefs compatible with ABC field (marginal at current time)
        self.belief_state = np.ones(self.num_states) / self.num_states

        # Precision adaptation buffers
        self.gamma_lr = float(gamma_learning_rate)
        self.gamma_min, self.gamma_max = gamma_bounds
        self.gamma_history: List[float] = [self.gamma]
        self._prior_Q_pi = np.ones(self.P, dtype=float) / self.P

    # ----------------- ABC interface -----------------
    def update_beliefs(self, observation: Any) -> np.ndarray:
        """
        Update internal observation history, recompute q_s_pi (for diagnostics),
        and update the *marginal* current belief state as the policy-weighted mixture.
        """
        o_idx = self.task._resolve_observation_to_index(observation)
        self.obs_history.append(o_idx)
        t_obs = min(len(self.obs_history), self.H)

        # q_s_pi for diagnostics; mixture to keep ABC's belief_state meaningful
        self._exact_q_s_pi(self.obs_history)
        # compute Q(pi) (we need it to mix states); do not log here to avoid double-logging
        G = self._compute_G_future(start_tau=t_obs)
        F = self._compute_F_observed(self.obs_history, t_obs)
        Q_pi = softmax(self.logE - F - self.gamma * G).ravel()  # (P,)
        self._update_gamma_precision(G, Q_pi)

        # current-time marginal belief over states (use last available tau-1 if you just observed o_{t_obs-1})
        tau_cur = max(0, t_obs - 1)
        q_mix = np.zeros(self.num_states, float)
        for p in range(self.P):
            q_mix += Q_pi[p] * self.q_s_pi[p, tau_cur, :]
        self.belief_state = _normalize(q_mix)
        return self.belief_state

    def select_action(self,
                      observations: Optional[List[int]] = None,
                      tau: Optional[int] = None,
                      sample: bool = False,
                      rng: Optional[np.random.Generator] = None) -> Tuple[int, Dict[str, np.ndarray]]:
        """
        Decide at decision time τ given observations o_0..o_{t_obs-1}.
        Compatible with POMDPEnvironment.run_episode which calls select_action(observations, tau, ...).
        """
        if observations is None:
            observations = list(self.obs_history)
        if tau is None:
            tau = len(observations)  # next decision index

        # Per-policy beliefs
        self._exact_q_s_pi(observations)
        t_obs = min(len(observations), self.H)

        # EFE / VFE and policy posterior
        G = self._compute_G_future(start_tau=t_obs)            # future only
        F = self._compute_F_observed(observations, t_obs)      # observed only
        Q_pi = softmax(self.logE - F - self.gamma * G).ravel()         # (P,)

        # Induced action distribution at time tau
        Qa = self._policy_to_action_dist(Q_pi, tau)

        # logging
        self.Qpi_log.append(Q_pi.copy())
        self.Qa_log.append(Qa.copy())

        # choose action
        if sample:
            rng = np.random.default_rng() if rng is None else rng
            u = int(rng.choice(self.num_actions, p=Qa))
        else:
            u = int(np.argmax(Qa))
        self.actions.append(u)

        # Return action and a small dict with diagnostics
        return u, {"Q_pi": Q_pi, "Qa_tau": Qa, "G": G, "F": F}

    def learn_model_parameters(self, *args, **kwargs):
        """No learning in this simple agent."""
        # A, B, C, D are fixed; nothing to learn
        return

    


    # ----------------- Private internals -----------------
    def _exact_q_s_pi(self, observations: List[int]) -> np.ndarray:
        """
        Exact forward–backward on observed segment; predictive thereafter.
        Returns q_s_pi with shape (P,H,S).
        """
        # O, S = self.A.shape
        # P, H = self.policies.shape
        
        P, H, S = self.P, self.H, self.S
        t_obs = min(len(observations), H)
        Q = np.zeros((self.P,self.H,self.S), float)

        for p in range(P):
            # forward
            log_alpha = np.full((H, S), -np.inf)
            if t_obs >= 1:
                o0 = int(observations[0])
                log_alpha[0] = self._logD + self._logA[o0, :]
                log_alpha[0] -= logsumexp(log_alpha[0])
                for t in range(1, t_obs):
                    u_prev = int(self.policies[p, t-1])
                    log_pred = logsumexp(log_alpha[t-1][:, None] + self._logB[u_prev], axis=0)
                    ot = int(observations[t])
                    log_alpha[t] = log_pred + self._logA[ot, :]
                    log_alpha[t] -= logsumexp(log_alpha[t])
            else:
                log_alpha[0] = self._logD - logsumexp(self._logD)

            # predictive forward
            for t in range(max(1, t_obs), H):
                u_prev = int(self.policies[p, t-1])
                log_pred = logsumexp(log_alpha[t-1][:, None] + self._logB[u_prev], axis=0)
                log_alpha[t] = log_pred - logsumexp(log_pred)

            # backward on observed segment
            log_beta = np.full((H, S), -np.inf)
            if t_obs >= 1:
                log_beta[t_obs-1] = 0.0
                for t in range(t_obs-2, -1, -1):
                    u_prev = int(self.policies[p, t])
                    nxt = self._logA[int(observations[t+1]), :] + log_beta[t+1]
                    log_beta[t] = logsumexp(self._logB[u_prev] + nxt[None, :], axis=1)
                    log_beta[t] -= logsumexp(log_beta[t])

            # combine
            for t in range(t_obs):
                lg = log_alpha[t] + log_beta[t]
                lg -= logsumexp(lg)
                Q[p, t, :] = np.exp(lg)
            for t in range(t_obs, H):
                la = log_alpha[t] - logsumexp(log_alpha[t])
                Q[p, t, :] = np.exp(la)
        
        self.q_s_pi = _normalize(Q, axis=2) 

    def _variational_q_s_pi(self, observations : List[int], n_iter: int = 5) -> np.ndarray:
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


    def _compute_G_future(self, start_tau: int) -> np.ndarray:
        G = np.zeros(self.P)
        if start_tau >= self.H:
            return G
        for p in range(self.P):
            for t in range(start_tau, self.H):
                s_t = self.q_s_pi[p, t]                          # (S,)
                o_pred = _normalize(self._A_norm @ s_t)     # (O,)
                risk = float(o_pred @ (_log(o_pred) - self.C[t]))
                amb  = float(s_t @ self._H_vec)
                G[p] += risk + amb
        return G

    def _compute_F_observed(self, observations: List[int], t_obs: int) -> np.ndarray:
        F = np.zeros(self.P)
        if t_obs == 0:
            return F
        for p in range(self.P):
            # entropy + accuracy
            for t in range(t_obs):
                s_t = self.q_s_pi[p, t]
                F[p] += float(s_t @ _log(s_t))                       # +E ln q
                F[p] += - float(s_t @ self._logA[int(observations[t]), :])  # -E ln p(o|s)
            # initial prior
            F[p] += - float(self.q_s_pi[p, 0] @ self._logD)
            # dynamics over observed transitions
            for t in range(1, t_obs):
                u_prev = int(self.policies[p, t-1])
                m = self._logB[u_prev].T @ self.q_s_pi[p, t-1]
                F[p] += - float(self.q_s_pi[p, t] @ m)
        return F

    def _policy_to_action_dist(self, Q_pi: np.ndarray, tau: int) -> np.ndarray:
        U = self.num_actions
        counts = np.zeros(U, float)
        for p, q in enumerate(Q_pi):
            counts[self.policies[p, tau]] += q
        return _normalize(counts)
    
    def _update_gamma_precision(self, G: np.ndarray, posterior_q_pi: np.ndarray) -> None:
        """Adjust gamma using the change in expected free energy (Section 2.4)."""
        if getattr(self, "_prior_Q_pi", None) is None:
            self._prior_Q_pi = posterior_q_pi.copy()
            self.gamma_history.append(self.gamma)
            return

        prior_expected = float(np.dot(self._prior_Q_pi, G))
        posterior_expected = float(np.dot(posterior_q_pi, G))
        delta = prior_expected - posterior_expected
        if not np.isfinite(delta):
            delta = 0.0

        self.gamma = float(np.clip(
            self.gamma + self.gamma_lr * delta,
            self.gamma_min,
            self.gamma_max,
        ))
        self.gamma_history.append(self.gamma)
        self._prior_Q_pi = posterior_q_pi.copy()