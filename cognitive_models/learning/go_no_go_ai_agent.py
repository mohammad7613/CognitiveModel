# active_inference_gonogo.py
from typing import Any, List, Dict, Tuple, Optional
import numpy as np

# Import your abstract base
from cognitive_models.tasks.base_tasks import BasePOMDPTask
from .base_active_inference import ActiveInferenceBase  # adjust import path if different
# If ActiveInferenceAgent is in same module you provided, import accordingly

class GoNoGoAIAgent(ActiveInferenceBase):
    """
    Active Inference agent for the Go/NoGo POMDP (single-step policies).
    Implements:
      - belief updating via Bayes rule (using task.O and prior belief)
      - action selection by computing expected free energy (EFE) per action
      - precision (beta) update as a simple incremental rule described in supplement
    References: Adams et al. (supplement) / Friston et al. (2016) — see uploaded files. :contentReference[oaicite:2]{index=2} :contentReference[oaicite:3]{index=3}
    """

    def __init__(self,
                 task: BasePOMDPTask,
                 C_preferences: Optional[np.ndarray] = None,
                 prior_belief: Optional[np.ndarray] = None,
                 beta0: float = 1.0,
                 beta_max: float = 8.0,
                 eta_beta: float = 0.5,
                 forgetting: float = 0.0,
                 rng: Optional[np.random.Generator] = None):
        """
        Args:
            task: TabularPOMDPTask-like object with T (A,S,S') and O (S,O).
            C_preferences: vector of log-preferences over observations (length O).
                           If None, defaults to prefer 'win' observation strongly, 'lose' negative.
            prior_belief: initial prior over hidden states (S,)
            beta0: initial policy precision
            beta_max: maximum allowed precision
            eta_beta: learning rate for precision updates
            forgetting: forgetting rate to decay context beliefs toward prior between trials (0..1)
            rng: numpy RNG
        """
        super().__init__(task, )  # ActiveInferenceAgent __init__ may expect task; adjust if signature differs
        self.task = task
        self.T = np.asarray(task.T, dtype=float)  # shape [A, S, S']
        self.O = np.asarray(task.O, dtype=float)  # shape [S, O]
        self.A = self.O  # alias consistent with notation

        self.num_actions = self.T.shape[0]
        self.num_states = self.T.shape[1]
        self.num_obs = self.O.shape[1]

        # default preferences: prefer 'win' observation strongly (settable)
        if C_preferences is None:
            # prefer 'win' = 0 (highest), neutral/null = -2, lose = -4 (log-preferences scale)
            # We'll infer indices by observation names present in task.observations
            obs_names = [o.name.lower() for o in task.observations]
            C = np.zeros(self.num_obs) - 3.0  # baseline negative preference
            # locate common labels
            for lab, val in [("win", 0.0), ("null", -2.0), ("lose", -4.0), ("initial", -10.0)]:
                if lab in obs_names:
                    C[obs_names.index(lab)] = val
            C_preferences = C
        self.C = np.asarray(C_preferences, dtype=float)  # log-preferences (higher = more preferred)

        # initial beliefs
        if prior_belief is None:
            self.belief_state = np.ones(self.num_states) / self.num_states
        else:
            p = np.asarray(prior_belief, dtype=float)
            self.belief_state = p / p.sum()

        # keep context-level grouping (map contexts)
        # We assume state names have format "<phase>_<context>"
        self.state_names = [s.name for s in task.states]
        self.contexts = sorted(set(name.split("_", 1)[1] for name in self.state_names))
        # map states -> context index
        self.state_to_context = [self.contexts.index(n.split("_", 1)[1]) for n in self.state_names]
        self.num_contexts = len(self.contexts)

        # map context-level belief as marginal over states
        self.context_prior = np.ones(self.num_contexts) / self.num_contexts

        self.beta = float(beta0)
        self.beta_max = float(beta_max)
        self.eta_beta = float(eta_beta)
        self.forgetting = float(forgetting)
        self.rng = rng or np.random.default_rng()

        # optional accumulators for simple parameter learning (Dirichlet counts)
        self.obs_counts = np.ones((self.num_states, self.num_obs)) * 1e-6  # small pseudocounts
        self.trans_counts = np.ones_like(self.T) * 1e-6

    # --------------------------
    # Perception: belief updating
    # --------------------------
    def update_beliefs(self, observation: Any) -> np.ndarray:
        """
        Update posterior beliefs over hidden states given an observation (single timestep).
        Uses Bayes rule: posterior(s) ∝ P(o | s) * prior(s)
        Then normalize. Also apply forgetting to context-level beliefs if specified.
        Args:
            observation: Observation object or index or observation name
        Returns:
            posterior belief over states (numpy array)
        """
        # Resolve observation index
        if isinstance(observation, int):
            o_idx = observation
        else:
            # assume Observation-like with .name, or a string
            name = getattr(observation, "name", observation)
            obs_names = [o.name for o in self.task.observations]
            try:
                o_idx = obs_names.index(name)
            except ValueError:
                # try lowercase match
                obs_names_l = [n.lower() for n in obs_names]
                o_idx = obs_names_l.index(str(name).lower())

        # Likelihood P(o | s) is column in O: O[s, o]
        lik = self.O[:, o_idx]  # shape (S,)
        prior = np.asarray(self.belief_state, dtype=float)
        numer = lik * prior
        if numer.sum() <= 0:
            # numerical fallback: keep prior unchanged
            posterior = prior.copy()
        else:
            posterior = numer / numer.sum()

        # update internal belief
        self.belief_state = posterior

        # optionally update context-level beliefs with forgetting towards prior
        ctx_bel = self._state_to_context_belief(posterior)
        if self.forgetting > 0:
            ctx_bel = (1.0 - self.forgetting) * ctx_bel + self.forgetting * self.context_prior
            # map back to state-level: distribute proportionally over states within context
            posterior = self._context_to_state_belief(ctx_bel)

        self.belief_state = posterior
        return self.belief_state

    # --------------------------
    # Action selection (policy evaluation)
    # --------------------------
    def expected_outcome_distribution(self, action_idx: int) -> np.ndarray:
        """
        Compute predictive distribution over observations if agent takes action `action_idx`
        from its current belief about states:
           P(o' | belief, a) = sum_s P(o' | s') P(s' | s,a) belief(s)
        Returns: vector length O
        """
        # P(s' | belief, a) = sum_s T[a, s, s'] * belief(s)
        pred_sprime = self.T[action_idx].T @ self.belief_state  # shape (S',)  -> careful with shapes
        # pred_sprime = (belief @ T[a]) in other orientation
        # But T is [A, S, S'] so:
        # pred_sprime = sum_s belief[s] * T[a, s, s']
        pred_sprime = np.einsum('s, ssp -> sp', self.belief_state, self.T[action_idx]).sum(axis=0) if False else \
            (self.belief_state @ self.T[action_idx])  # shape (S',)
        # P(o | s') is O[s', o]
        pred_o = pred_sprime @ self.O  # (S') x (S' x O) -> O if O is S'xO and pred_sprime is S'
        return pred_o

    def expected_free_energy(self, action_idx: int) -> float:
        """
        Compute (approximate) expected free energy G(a) for one-step policy (action).
        We'll use the common decomposition: G = D_KL[Q(o') || P_preferred(o')] + expected ambiguity
        where Q(o') is predicted outcome distribution and P_preferred is softmax(C) (preferences).
        Ambiguity can be approximated as expected entropy of P(o' | s') under predicted s'.
        """
        pred_o = self.expected_outcome_distribution(action_idx)  # length O
        # preference distribution (softmax over C)
        pref = np.exp(self.C - np.max(self.C))
        pref = pref / pref.sum()
        # risk = KL(Q(o') || pref) = sum Q ln(Q/pref)
        q = pred_o + 1e-12
        kl = np.sum(q * (np.log(q) - np.log(pref + 1e-12)))
        # ambiguity term: expected entropy of likelihood P(o|s') under predictive s'
        # compute pred_s' as used above
        pred_sprime = (self.belief_state @ self.T[action_idx])  # shape S'
        # entropy of each s' likelihood
        H_o_given_s = -np.sum(self.O * np.log(self.O + 1e-12), axis=1)  # shape S'
        ambiguity = np.sum(pred_sprime * H_o_given_s)
        G = kl + ambiguity
        return float(G)

    def select_action(self) -> Any:
        """
        Select action by computing EFE for each action, then applying softmax over -beta * G.
        Returns Action object from task.actions (or its index).
        """
        Gs = np.array([self.expected_free_energy(a) for a in range(self.num_actions)])  # shape (A,)
        # compute policy posterior: softmax over -beta * G
        logits = - self.beta * ( -Gs + 0.0 )  # use negative G so low G (better) get higher prob; simplify to -beta*G
        # numerically stable softmax
        m = logits.max()
        exp = np.exp(logits - m)
        probs = exp / exp.sum()
        # choose action
        a_idx = self.rng.choice(self.num_actions, p=probs)
        # map to actual action object
        action_obj = self.task.actions[a_idx]
        # store last computed values for learning/updating precision
        self._last_Gs = Gs
        self._last_action = a_idx
        self._last_action_probs = probs
        return action_obj

    # --------------------------
    # Precision update (beta)
    # --------------------------
    def update_precision(self, previous_belief_state: np.ndarray, observation: Any) -> float:
        """
        Update policy precision beta according to the change in expected free energy:
        Basic rule: beta <- beta + eta_beta * (G_prior - G_post)
        where G_prior is EFE computed using prior belief (before observing outcome)
        and G_post is EFE computed using posterior after observing the outcome.
        This implements the supplement's qualitative statement that precision rises when posterior EFE is reduced.
        Returns updated beta.
        """
        # compute prior G averaged across actions (or just G of chosen action)
        if not hasattr(self, "_last_Gs"):
            G_prior_vec = np.array([self.expected_free_energy(a) for a in range(self.num_actions)])
        else:
            G_prior_vec = self._last_Gs
        G_prior = np.sum(self._last_action_probs * G_prior_vec) if hasattr(self, "_last_action_probs") else G_prior_vec.mean()
        # compute posterior EFE after updating beliefs with the new observation
        # (we assume you call update_beliefs() before calling this)
        G_post_vec = np.array([self.expected_free_energy(a) for a in range(self.num_actions)])
        G_post = np.sum(self._last_action_probs * G_post_vec) if hasattr(self, "_last_action_probs") else G_post_vec.mean()

        delta = (G_prior - G_post)
        self.beta = float(np.clip(self.beta + self.eta_beta * delta, 0.0, self.beta_max))
        return self.beta

    # --------------------------
    # Learning (placeholder)
    # --------------------------
    def learn_model_parameters(self, state_sequence: List[Any], action_sequence: List[Any], observation_sequence: List[Any]):
        """
        Simple Dirichlet-style online update of observation and transition counts.
        state_sequence: list of state indices (inferred states or MAP states)
        """
        for (s, a, sp, o) in zip(state_sequence[:-1], action_sequence[:-1], state_sequence[1:], observation_sequence[1:]):
            self.trans_counts[a, s, sp] += 1.0
            self.obs_counts[sp, o] += 1.0
        # update T and O as normalized expectations (optionally with learning rate)
        self.T = (self.trans_counts + 1e-12)
        self.T = self.T / self.T.sum(axis=2, keepdims=True)
        self.O = (self.obs_counts + 1e-12)
        self.O = self.O / self.O.sum(axis=1, keepdims=True)
        # update internal references
        self.A = self.O

    # --------------------------
    # Small helpers
    # --------------------------
    def _state_to_context_belief(self, state_bel: np.ndarray) -> np.ndarray:
        ctx = np.zeros(self.num_contexts)
        for s_idx, c_idx in enumerate(self.state_to_context):
            ctx[c_idx] += state_bel[s_idx]
        return ctx / (ctx.sum() + 1e-12)

    def _context_to_state_belief(self, ctx_bel: np.ndarray) -> np.ndarray:
        # distribute uniformly within each context proportional to previous belief mass
        state_bel = np.zeros(self.num_states)
        # find states per context
        context_states = {i: [] for i in range(self.num_contexts)}
        for s_idx, c_idx in enumerate(self.state_to_context):
            context_states[c_idx].append(s_idx)
        for c_idx, s_idxs in context_states.items():
            if len(s_idxs) == 0:
                continue
            alloc = ctx_bel[c_idx] / len(s_idxs)
            for s in s_idxs:
                state_bel[s] = alloc
        return state_bel / (state_bel.sum() + 1e-12)
