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


class ActiveInferenceBase(ABC):
    """
    Abstract base class implementing the formal structure of Active Inference as a POMDP-based
    generative model: ⟨S, O, U, γ, R, P, Q⟩

    Attributes
    ----------
    S : list
        Set of hidden states representing agent's internal beliefs about the environment.
    O : list
        Set of possible observations (outcomes) from the environment.
    U : list
        Set of control states (actions) available to the agent.
    γ : float
        Precision parameter governing the stochasticity of policy selection.
    R : callable or np.ndarray
        Generative process: produces outcomes given states and actions.
    P : dict
        Generative model components:
            - 'A' : Likelihood matrix, P(o|s)
            - 'B' : Transition matrices, P(s'|s, u)
            - 'C' : Prior over observations (preferences)
            - 'D' : Prior over initial states
            - 'E' : Prior over policies
            - 'α', 'β' : Gamma parameters for precision prior
    Q : dict
        Approximate posterior distributions (beliefs) over:
            - 's' : hidden states
            - 'π' : policies
            - 'γ' : precision

    Notes
    -----
    This class defines the mathematical scaffold of Active Inference without specifying
    the actual learning or inference algorithms. Concrete subclasses should implement:
        - belief_calculation()
        - learning_parameter()
        - action_selection()
    """

    def __init__(
        self,
        task: Any,
        precision: float = 1.0,
        alpha: float = 1.0,
        beta: float = 1.0,
    ):
        """
        Initialize the active inference model.

        Parameters
        ----------
        task : object
            The task object providing the generative process and model components.
            Expected to expose: states, actions, observations, T (B), O (A)
        precision : float
            Initial precision (γ)
        alpha : float
            Shape parameter for Gamma prior over precision
        beta : float
            Rate parameter for Gamma prior over precision
        """

        # --- Map from task (shared attributes) ---
        self.S = getattr(task, "states")
        self.Action = getattr(task, "actions")
        self.O = getattr(task, "observations")
        self.U = getattr(task, "actions")
        self.B = np.asarray(getattr(task, "T"))   # transitions P(s'|s,u)
        self.A = np.asarray(getattr(task, "O"))   # likelihood P(o|s)

        self.Horizon = getattr(task, "Horizon") # Number of epoch decisions


        self.policies = np.array(list(product(range(len(self.Action)), repeat=self.Horizon)))

        # --- Core parameters of the generative model ---
        self.C = None    # preferences over observations (log-probabilities)
        self.D = getattr(task,"D")    # prior over initial states
        self.E = None    # prior over policies

        self.logD = self.safe_log(self.D)
        self.logA = self.safe_log(self.A)

        # Precision-related parameters
        self.γ = precision
        self.α = alpha
        self.β = beta

        # Generative process: how outcomes are produced in the environment
        self.R = None

        # Posterior beliefs (initially uniform)
        self.Q = {
            "s": np.ones(len(self.S)) / len(self.S),
            "π": np.ones(len(self.U)) / len(self.U),
            "γ": precision,
        }

    # ====================================================
    # --- Abstract Methods ---
    # ====================================================

    @abstractmethod
    def belief_update(self, observation: Any) -> np.ndarray:
        """
        Infer posterior beliefs Q given new observation o_t.

        This should implement a variational update of beliefs over hidden variables (hidden states, possibly policies),
        using the generative model components (A, B, C, D, E).
        """
        pass

    @abstractmethod
    def learning_parameter(
        self,
        state_sequence: List[Any],
        action_sequence: List[Any],
        observation_sequence: List[Any],
    ):
        """
        Update the parameters of the generative model (A, B, C, D, E)
        based on experienced trajectories.

        This corresponds to model learning under the Active Inference framework.
        """
        pass

    @abstractmethod
    def action_selection(self) -> Any:
        """
        Select the next action (control state) by minimizing expected free energy
        under current beliefs Q(s) and precision γ.

        Returns
        -------
        Any : The selected action or policy.
        """
        pass

    # ====================================================
    # --- Shared Methods ---
    # ====================================================

    def set_preferences(self, C: np.ndarray):
        """Set prior preferences over observations (log space)."""
        self.C = np.asarray(C)

    def set_initial_prior(self, D: np.ndarray):
        """Set prior over initial states."""
        self.D = np.asarray(D) / np.sum(D)

    def set_policy_prior(self, E: np.ndarray):
        """Set prior expectations over policies."""
        self.E = np.asarray(E) / np.sum(E)

    def update_precision(self, delta: float, learning_rate: float = 0.5):
        """
        Update precision γ based on the discrepancy between expected and actual free energy.
        """
        self.γ = np.clip(self.γ + learning_rate * delta, 0, np.inf)
        self.Q["γ"] = self.γ
    def safe_log(self, x: np):
        return np.log(np.asarray(x, dtype=float) + 1e-16)    





class ActiveInfereneExactBeliefUpdate:
    def __init__(
        self,
        task: Any,
        precision: float = 1.0,
        alpha: float = 1.0,
        beta: float = 1.0,
    ):
        """
        Initialize the active inference model.

        Parameters
        ----------
        task : object
            The task object providing the generative process and model components.
            Expected to expose: states, actions, observations, T (B), O (A)
        precision : float
            Initial precision (γ)
        alpha : float
            Shape parameter for Gamma prior over precision
        beta : float
            Rate parameter for Gamma prior over precision
        """

        # --- Map from task (shared attributes) ---
        self.S = getattr(task, "states")
        self.Action = getattr(task, "actions")
        self.O = getattr(task, "observations")
        self.U = getattr(task, "actions")
        self.B = np.asarray(getattr(task, "T"))   # transitions P(s'|s,u)
        self.A = np.asarray(getattr(task, "O"))   # likelihood P(o|s)

        self.Horizon = getattr(task, "Horizon") # Number of epoch decisions


        self.policies = np.array(list(product(range(len(self.Action)), repeat=self.Horizon)))
        self.policies = np.array([[0,0,1,0]])

        # --- Core parameters of the generative model ---
        self.C = None    # preferences over observations (log-probabilities)
        self.D = getattr(task,"D")    # prior over initial states
        self.E = None    # prior over policies

        self.logD = self.safe_log(self.D)
        self.logA = self.safe_log(self.A)
        self.logB = self.safe_log(self.B)

        # Precision-related parameters
        self.γ = precision
        self.α = alpha
        self.β = beta

        # Generative process: how outcomes are produced in the environment
        self.R = None

        # Posterior beliefs (initially uniform)
        H = self.Horizon
        S = self.A.shape[0]
        P = self.policies.shape[0]
        self.Q_s_pi = np.zeros((P, H, S), dtype=float)
        self.Q = {
            "a": np.ones_like(self.A),
            "b": np.ones_like(self.B),
            "d": np.ones_like(self.D),
            "s": self.Q_s_pi,
            "π": np.ones(self.policies.shape[0]) / self.policies.shape[0],
            "γ": precision,
        }
        self.ElogA = self.expected_log_dirichlet(self.Q["a"])
        self.ElogB = self.expected_log_dirichlet(self.Q["b"])
        self.ElogD = self.expected_log_dirichlet(self.Q["d"])
        
        
    

    def belief_update(self, observation):
        return super().belief_update(observation)
    
    
    def safe_log(self, x: np):
        return np.log(np.asarray(x, dtype=float) + 1e-16)  
    
    def expected_log_dirichlet(self,alpha: np.ndarray, dim: int = 1):
        """Compute E[log X] for a Dirichlet parameter matrix alpha."""
        alpha = np.asarray(alpha)
        sum_alpha = np.sum(alpha, axis=-1, keepdims=True)
        return psi(alpha) - psi(sum_alpha) 
    def softmax(self, x: np.ndarray,dim: int = 1, temp: float = 1):
        expX = np.exp(temp*x)
        softmax = expX / np.sum(expX,axis=0)
        return softmax
    

    def belief_update_states_exact_inference(self,observations: List[int]):
        t_obs = len(observations)
        H = self.Horizon
        S = self.A.shape[0]
        P = self.policies.shape[0]

        #Maybe I can implement the following using the package I am going to develop for message passing
        for pi_idx in np.arange(P):  
            # --- Forward (log-alpha) up to t_obs-1 ---
            log_alpha = np.full((H, S), -np.inf)  # we will compute for 0..H-1 (but obs only for 0..t_obs-1)
            # initial step tau=0
            self.B
            if t_obs >= 1:
                o0 = observations[0]
                log_alpha[0] = self.logD + self.logA[:, o0]
                log_alpha[0] = log_alpha[0] - logsumexp(log_alpha[0])
                # forward for observed indices 1..t_obs-1
                for tau in range(1, t_obs):
                    # compute log_pred[s'] = logsumexp_s ( log_alpha[tau-1, s] + logB_ext[tau][s, s'] )
                    prev = log_alpha[tau - 1][:, None] + self.logB[self.policies[pi_idx,tau-1]]  # shape [S, S]
                    log_pred = logsumexp(prev, axis=0)  # over s -> shape [S]
                    o_idx = observations[tau]
                    log_alpha[tau] = log_pred + self.logA[:, o_idx]
                    log_alpha[tau] = log_alpha[tau] - logsumexp(log_alpha[tau])
            else:
                # no observations yet; alpha(0) = prior
                log_alpha[0] = self.logD - logsumexp(self.logD)

            # If H > t_obs, predictive forward for tau = t_obs .. H-1 (no likelihood factors)
            if H > t_obs:
                # If no obs at all, ensure log_alpha[ t_obs-1 ] exists — for t_obs==0 use self.logD
                start_idx = t_obs
                if t_obs == 0:
                    # log_alpha[0] already contains self.logD normalized
                    pass
                # produce predictive alphas using transition matrices only
                for tau in range(max(1, t_obs), H):
                    prev = log_alpha[tau - 1][:, None] + self.logB[self.policies[pi_idx,tau-1]]
                    log_pred = logsumexp(prev, axis=0)  # shape [S]
                    # no observation multiplicative term
                    # normalize so numbers stay stable
                    log_alpha[tau] = log_pred - logsumexp(log_pred)

            # --- Backward (log-beta) only over observed segment 0..t_obs-1 ---
            log_beta = np.full((H, S), -np.inf)
            if t_obs >= 1:
                # initialize beta at last observed index (t_obs-1)
                log_beta[t_obs - 1] = 0.0  # log(1)
                for tau in range(t_obs - 2, -1, -1):
                    # compute: log_beta[tau, s] = logsumexp_{s'} ( log B_ext[tau+1][s, s'] + self.logA[s', o_{tau+1}] + log_beta[tau+1, s'] )
                    next_term = (self.logA[:, observations[tau + 1]] + log_beta[tau + 1])[None, :]  # shape [1, S]
                    tmp = self.logB[self.policies[pi_idx,tau]] + next_term  # shape [S, S]
                    log_beta[tau] = logsumexp(tmp, axis=1)  # sum over s'
                    log_beta[tau] = log_beta[tau] - logsumexp(log_beta[tau])
            else:
                # no observed segment: beta remains zeros for no smoothing part
                pass

            # --- Smoothed posterior for observed times tau=0..t_obs-1 ---
            for tau in range(0, t_obs):
                log_gamma = log_alpha[tau] + log_beta[tau]
                log_gamma = log_gamma - logsumexp(log_gamma)
                self.Q_s_pi[pi_idx, tau, :] = np.exp(log_gamma)

            # --- For predictive times tau = t_obs..H-1, use predicted alpha as "predictive posterior" ---
            for tau in range(t_obs, H):
                # just use normalized predictive alpha
                log_pred = log_alpha[tau]
                log_pred = log_pred - logsumexp(log_pred)
                self.Q_s_pi[pi_idx, tau, :] = np.exp(log_pred)
        return self.Q_s_pi   


    def belief_update_states_exact_inference_q_over_B_A(self,observations: List[int]):
        t_obs = len(observations)
        H = self.Horizon
        S = self.A.shape[0]
        P = self.policies.shape[0]
        #Maybe I can implement the following using the package I am going to develop for message passing
        for pi_idx in np.arange(P):  
            # --- Forward (log-alpha) up to t_obs-1 ---
            log_alpha = np.full((H, S), -np.inf)  # we will compute for 0..H-1 (but obs only for 0..t_obs-1)
            # initial step tau=0
            self.B
            if t_obs >= 1:
                o0 = observations[0]
                log_alpha[0] = self.ElogD + self.ElogA[:, o0]
                log_alpha[0] = log_alpha[0] - logsumexp(log_alpha[0])
                # forward for observed indices 1..t_obs-1
                for tau in range(1, t_obs):
                    # compute log_pred[s'] = logsumexp_s ( log_alpha[tau-1, s] + logB_ext[tau][s, s'] )
                    prev = log_alpha[tau - 1][:, None] + self.ElogB[self.policies[pi_idx,tau-1]]  # shape [S, S]
                    log_pred = logsumexp(prev, axis=0)  # over s -> shape [S]
                    o_idx = observations[tau]
                    log_alpha[tau] = log_pred + self.ElogA[:, o_idx]
                    log_alpha[tau] = log_alpha[tau] - logsumexp(log_alpha[tau])
            else:
                # no observations yet; alpha(0) = prior
                log_alpha[0] = self.ElogD - logsumexp(self.ElogD)

            # If H > t_obs, predictive forward for tau = t_obs .. H-1 (no likelihood factors)
            if H > t_obs:
                # If no obs at all, ensure log_alpha[ t_obs-1 ] exists — for t_obs==0 use self.logD
                start_idx = t_obs
                if t_obs == 0:
                    # log_alpha[0] already contains self.logD normalized
                    pass
                # produce predictive alphas using transition matrices only
                for tau in range(max(1, t_obs), H):
                    prev = log_alpha[tau - 1][:, None] + self.ElogB[self.policies[pi_idx,tau-1]]
                    log_pred = logsumexp(prev, axis=0)  # shape [S]
                    # no observation multiplicative term
                    # normalize so numbers stay stable
                    log_alpha[tau] = log_pred - logsumexp(log_pred)

            # --- Backward (log-beta) only over observed segment 0..t_obs-1 ---
            log_beta = np.full((H, S), -np.inf)
            if t_obs >= 1:
                # initialize beta at last observed index (t_obs-1)
                log_beta[t_obs - 1] = 0.0  # log(1)
                for tau in range(t_obs - 2, -1, -1):
                    # compute: log_beta[tau, s] = logsumexp_{s'} ( log B_ext[tau+1][s, s'] + self.logA[s', o_{tau+1}] + log_beta[tau+1, s'] )
                    next_term = (self.ElogA[:, observations[tau + 1]] + log_beta[tau + 1])[None, :]  # shape [1, S]
                    tmp = self.ElogB[self.policies[pi_idx,tau]] + next_term  # shape [S, S]
                    log_beta[tau] = logsumexp(tmp, axis=1)  # sum over s'
                    log_beta[tau] = log_beta[tau] - logsumexp(log_beta[tau])
            else:
                # no observed segment: beta remains zeros for no smoothing part
                pass

            # --- Smoothed posterior for observed times tau=0..t_obs-1 ---
            for tau in range(0, t_obs):
                log_gamma = log_alpha[tau] + log_beta[tau]
                log_gamma = log_gamma - logsumexp(log_gamma)
                self.Q_s_pi[pi_idx, tau, :] = np.exp(log_gamma)

            # --- For predictive times tau = t_obs..H-1, use predicted alpha as "predictive posterior" ---
            for tau in range(t_obs, H):
                # just use normalized predictive alpha
                log_pred = log_alpha[tau]
                log_pred = log_pred - logsumexp(log_pred)
                self.Q_s_pi[pi_idx, tau, :] = np.exp(log_pred)
        # If I want to return alpha and beta I need to normalize logalph and logbeta before turning them to exponential.        
        return self.Q_s_pi     

 


class ActiveInfereneVariationalBeliefUpdate:
    def __init__(
        self,
        task: Any,
        precision: float = 1.0,
        alpha: float = 1.0,
        beta: float = 1.0,
    ):
        """
        Initialize the active inference model.

        Parameters
        ----------
        task : object
            The task object providing the generative process and model components.
            Expected to expose: states, actions, observations, T (B), O (A)
        precision : float
            Initial precision (γ)
        alpha : float
            Shape parameter for Gamma prior over precision
        beta : float
            Rate parameter for Gamma prior over precision
        """

        # --- Map from task (shared attributes) ---
        self.S = getattr(task, "states")
        self.Action = getattr(task, "actions")
        self.O = getattr(task, "observations")
        self.U = getattr(task, "actions")
        self.B = np.asarray(getattr(task, "T"))   # transitions P(s'|s,u)
        self.A = np.asarray(getattr(task, "O"))   # likelihood P(o|s)

        self.Horizon = getattr(task, "Horizon") # Number of epoch decisions


        self.policies = np.array(list(product(range(len(self.Action)), repeat=self.Horizon)))
        self.policies = np.array([[0,0,1,0]])

        # --- Core parameters of the generative model ---
        self.C = None    # preferences over observations (log-probabilities)
        self.D = getattr(task,"D")    # prior over initial states
        self.E = None    # prior over policies

        self.logD = self.safe_log(self.D)
        self.logA = self.safe_log(self.A)
        self.logB = self.safe_log(self.B)

        # Precision-related parameters
        self.γ = precision
        self.α = alpha
        self.β = beta

        # Generative process: how outcomes are produced in the environment
        self.R = None

        # Posterior beliefs (initially uniform)
        H = self.Horizon
        S = self.A.shape[0]
        P = self.policies.shape[0]
        self.Q_s_pi = np.zeros((P, H, S), dtype=float)
        self.Q = {
            "a": np.ones_like(self.A),
            "b": np.ones_like(self.B),
            "d": np.ones_like(self.D),
            "s": self.Q_s_pi,
            "π": np.ones(self.policies.shape[0]) / self.policies.shape[0],
            "γ": precision,
        }
        self.ElogA = self.expected_log_dirichlet(self.Q["a"])
        self.ElogB = self.expected_log_dirichlet(self.Q["b"])
        self.ElogD = self.expected_log_dirichlet(self.Q["d"])
    
    def belief_update(self, observation):
        return super().belief_update(observation)
    
    
    def safe_log(self, x: np):
        return np.log(np.asarray(x, dtype=float) + 1e-16)  
    
    def expected_log_dirichlet(self,alpha: np.ndarray, dim: int = 1):
        # Always sum along the last axis (handles both 1D and 2D)
        sum_alpha = np.sum(alpha, axis=-1, keepdims=True)
        return psi(alpha) - psi(sum_alpha) 
    def softmax(self, x: np.ndarray,dim: int = 1, temp: float = 1):
        expX = np.exp(temp*x)
        softmax = expX / np.sum(expX,axis=0)
        return softmax
    def variational_belief_update_with_horizon_q_over_B_A(self, observations, n_iter: int = 5):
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
                            obs_term = self.ElogA[:, observations[tau]]
                        else:
                            obs_term = np.zeros(S)

                        # Message from previous state
                        if tau > 0:
                            B_prev = self.ElogB[self.policies[pi_idx, tau - 1]]
                            past_msg = np.dot(Q_pi[tau - 1], B_prev)
                        else:
                            past_msg = self.ElogD.flatten()

                        # Message from next state
                        if tau < H - 1:
                            B_next = self.ElogB[self.policies[pi_idx, tau]]
                            future_msg = np.dot(B_next, Q_pi[tau + 1])
                        else:
                            future_msg = np.zeros(S)

                        # Combine terms
                        log_q = obs_term + past_msg + future_msg
                        new_Q[tau] = self.softmax(log_q)

                    Q_pi = new_Q

                self.Q_s_pi[pi_idx] = Q_pi

            return self.Q_s_pi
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

                self.Q_s_pi[pi_idx] = Q_pi

            return self.Q_s_pi







class SimplePOMDPTask:
    def __init__(self):
        # Three states, three observations
        self.states = [1, 2, 3]
        self.actions = ["action1","action2"]
        self.observations = [1, 2, 3]
        self.Horizon = 4

        # Transition (B): single action, identical dynamics at all timepoints
        self.T = np.array([
            [[0.1, 0.8, 0.1],
             [0.8, 0.1, 0.1],
             [0.1, 0.1, 0.8]],
            [[0.8, 0.1, 0.1],
             [0.1, 0.8, 0.1],
             [0.1, 0.1, 0.8]]
        ])

        # Observation likelihood (A): same as B
        self.O = np.array([
            [0.8, 0.1, 0.05, 0.05],
            [0.1, 0.8, 0.05, 0.05],
            [0.1, 0.1, 0.4, 0.4]
        ])

        # Prior over initial states
        self.D = [0.8, 0.1, 0.1]





if __name__ == "__main__":
    task = SimplePOMDPTask()
    agent_exact = ActiveInfereneExactBeliefUpdate(task)

    agent_var = ActiveInfereneVariationalBeliefUpdate(task)

    # Observations (indices of observed outcomes)
    # Suppose we observed o1=0 ("state 1") and o2=1 ("state 2")
    observations = [1, 0]
    Q_s_pi_exact = agent_exact.belief_update_states_exact_inference(observations)

    Q_s_pi_var = agent_var.variational_belief_update_with_horizon(observations, 20)


    # ---- Visualization ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    # Plot exact
    for s in range(Q_s_pi_exact.shape[2]):
        axes[0].plot(range(1, task.Horizon + 1), Q_s_pi_exact[0, :, s], marker="o", label=f"State {s+1}")
    axes[0].set_title("Exact Forward–Backward Inference")
    axes[0].set_xlabel("Time step (τ)")
    axes[0].set_ylabel("P(sτ | π)")
    axes[0].legend()

    # Plot variational
    for s in range(Q_s_pi_var.shape[2]):
        axes[1].plot(range(1, task.Horizon + 1), Q_s_pi_var[0, :, s], marker="o", label=f"State {s+1}")
    axes[1].set_title("Variational Message Passing (Approximate)")
    axes[1].set_xlabel("Time step (τ)")
    axes[1].legend()

    plt.tight_layout()
    plt.show()

    # Print comparison
    print("\n=== Comparison of Q(sτ|π) ===")
    for t in range(task.Horizon):
        print(f"τ={t+1}:")
        print("Exact       :", Q_s_pi_exact[0, t])
        print("Variational :", Q_s_pi_var[0,t], 3)
        print()