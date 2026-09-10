from typing import Tuple, List
from numpy.typing import NDArray
import numpy as np
from .base_tasks import (
    State,
    Action,
    Observation,
    TabularPOMDPTask,
    TabularMDPRewardTask
)


class GoNoGo(TabularMDPRewardTask):
    TERMINAL_STATES = set()  # You can add terminal state names here if needed

    def __init__(self, task_states: NDArray, CONTEXTS: dict, TRANSITIONS: dict):
        """
        Initialize GoNoGo task using TabularMDPRewardTask base class.
        
        Parameters:
        - task_states: list of state names (as array of strings or ints)
        - CONTEXTS: nested dictionary mapping state -> action -> reward -> probability
        - TRANSITIONS: nested dictionary mapping state -> action -> next_state -> probability
        """
        super().__init__(task_states)
        self.CONTEXTS = CONTEXTS
        self.TRANSITIONS = TRANSITIONS
        self._build_index_maps()

    def _build_index_maps(self):
        """Map state and action names to indices and back for efficient lookup."""
        self.states_to_indexes_map = {}
        self.indexes_to_state_map = {}
        self.state_action_to_indexes_map = {}
        self.indexes_to_state_action_map = {}

        for state_idx, state_name in enumerate(self.CONTEXTS):
            self.states_to_indexes_map[state_name] = state_idx
            self.indexes_to_state_map[state_idx] = state_name
            for action_idx, action_name in enumerate(self.CONTEXTS[state_name]):
                self.state_action_to_indexes_map[(state_name, action_name)] = (state_idx, action_idx)
                self.indexes_to_state_action_map[(state_idx, action_idx)] = (state_name, action_name)

    def translator(self, state: int, action: int) -> Tuple[str, str]:
        """Translate integer indices to state and action names."""
        return self.indexes_to_state_action_map[(state, action)]

    def get_reward(self, state: int, action: int) -> float:
        state_name, action_name = self.translator(state, action)
        rewards = list(self.CONTEXTS[state_name][action_name].keys())
        probs = list(self.CONTEXTS[state_name][action_name].values())
        return np.random.choice(rewards, p=probs)

    def next_state(self, state: int, action: int) -> int:
        state_name, action_name = self.translator(state, action)
        next_states = list(self.TRANSITIONS[state_name][action_name].keys())
        probs = list(self.TRANSITIONS[state_name][action_name].values())
        next_state_name = np.random.choice(next_states, p=probs)
        return self.states_to_indexes_map[next_state_name]

    def transition_probability(self, state: int, action: int, next_state: int) -> float:
        state_name, action_name = self.translator(state, action)
        next_state_name = self.indexes_to_state_map[next_state]
        return self.TRANSITIONS[state_name][action_name].get(next_state_name, 0.0)

    def reward_probability(self, state: int, action: int, reward: float) -> float:
        state_name, action_name = self.translator(state, action)
        return self.CONTEXTS[state_name][action_name].get(reward, 0.0)

    def is_terminal(self, state: int) -> bool:
        state_name = self.indexes_to_state_map[state]
        return state_name in self.TERMINAL_STATES






class GoNoGoActiveInferencePOMDP(TabularPOMDPTask):
    """
    Implements the Go/No-Go task as a Partially Observable Markov Decision Process (POMDP),
    representing the internal model of an Active Inference agent as described in Adams et al.

    The state space is constructed by combining the four trial phases with the four contexts,
    resulting in a total of 16 hidden states (e.g., "initial_G2W", "win_G2W"). The agent's
    task is to infer the current context based on observations and act accordingly. In this
    Active Inference formulation, rewards are treated as preferred observations.

    Attributes:
        T (np.ndarray): Transition probability matrix P(s'|s, a) of shape [A, S, S'].
        O (np.ndarray): Observation probability matrix P(o|s') of shape [S', O].
    """

    def __init__(self):
        # --- 1. Define the building blocks of the model ---
        contexts = ["G2W", "G2AL", "NG2W", "NG2AL"]
        trial_phases = ["initial", "lose", "null", "win"]
        
        # Actions are the control states u = {Go, NoGo}
        actions = [Action("Go"), Action("NoGo")]
        
        # Observations o = {init, -1, 0, 1}
        observations = [
            Observation("initial"),
            Observation("lose"),
            Observation("null"),
            Observation("win"),
        ]

        # --- 2. Construct the full state space ---
        # The full hidden state space is the Cartesian product of trial phases and contexts.
        # e.g., State("initial_G2W"), State("win_G2W"), State("initial_G2AL"), etc.
        states: List[State] = [
            State(f"{phase}_{context}")
            for context in contexts
            for phase in trial_phases
        ]

        num_states = len(states)
        num_actions = len(actions)
        num_obs = len(observations)

        # Create mapping dictionaries for easier matrix population
        state_to_idx = {s: i for i, s in enumerate(states)}
        action_to_idx = {a: i for i, a in enumerate(actions)}
        obs_to_idx = {o: i for i, o in enumerate(observations)}

        # --- 3. Build the Transition Matrix (T) and Observation Matrix (O) ---
        T = np.zeros((num_actions, num_states, num_states))
        O = np.zeros((num_states, num_obs))
        
        # Define the rules for each context based on Figure 1A and S2C
        # (Optimal Action, Optimal Outcome, Suboptimal Outcome)
        context_rules = {
            "G2W": ("Go", "win", "null"),
            "G2AL": ("Go", "null", "lose"),
            "NG2W": ("NoGo", "win", "null"),
            "NG2AL": ("NoGo", "null", "lose"),
        }

        # Populate the matrices based on the rules
        for context, (opt_action_name, opt_outcome, subopt_outcome) in context_rules.items():
            
            # Get the index of the 'initial' state for the current context
            initial_state_name = f"initial_{context}"
            initial_state_idx = state_to_idx[State(initial_state_name)]

            # Get indices for the possible outcome states in this context
            opt_outcome_idx = state_to_idx[State(f"{opt_outcome}_{context}")]
            subopt_outcome_idx = state_to_idx[State(f"{subopt_outcome}_{context}")]

            # Determine the suboptimal action
            subopt_action_name = "NoGo" if opt_action_name == "Go" else "Go"
            
            # --- Populate Transition Matrix T ---
            # Optimal action leads to optimal outcome with 80% prob
            opt_action_idx = action_to_idx[Action(opt_action_name)]
            T[opt_action_idx, initial_state_idx, opt_outcome_idx] = 0.8
            T[opt_action_idx, initial_state_idx, subopt_outcome_idx] = 0.2

            # Suboptimal action leads to suboptimal outcome with 80% prob
            subopt_action_idx = action_to_idx[Action(subopt_action_name)]
            T[subopt_action_idx, initial_state_idx, subopt_outcome_idx] = 0.8
            T[subopt_action_idx, initial_state_idx, opt_outcome_idx] = 0.2

        # Outcome states are absorbing: they transition to themselves with 100% probability
        for state_obj, s_idx in state_to_idx.items():
            if not state_obj.name.startswith("initial"):
                T[:, s_idx, s_idx] = 1.0

        # --- Populate Observation Matrix O ---
        # Observations depend deterministically on the trial phase part of the state.
        # e.g., any state like "win_G2W" or "win_NG2W" produces a "win" observation.
        for state_obj, s_idx in state_to_idx.items():
            phase = state_obj.name.split("_")[0] # e.g., "win"
            obs_idx = obs_to_idx[Observation(phase)]
            O[s_idx, obs_idx] = 1.0

        # --- 4. Initialize the parent class ---
        super().__init__(
            states=states,
            actions=actions,
            observations=observations,
            T=T,
            O=O
        )
        print("✅ GoNoGoActiveInferencePOMDP initialized successfully.")


# --- Example Usage ---
if __name__ == "__main__":
    # Instantiate the task
    task = GoNoGoActiveInferencePOMDP()

    # --- Verification Checks ---
    print(f"\nTotal States: {len(task.states)}")
    print(f"Total Actions: {len(task.actions)}")
    print(f"Total Observations: {len(task.observations)}")
    print(f"Shape of T matrix: {task.T.shape}")
    print(f"Shape of O matrix: {task.O.shape}")

    # Check a specific transition probability
    # P(s'='win_G2W' | s='initial_G2W', a='Go') should be 0.8
    s_initial_g2w = State("initial_G2W")
    s_win_g2w = State("win_G2W")
    a_go = Action("Go")
    
    prob = task.transition_probability(s_initial_g2w, a_go, s_win_g2w)
    print(f"\nP(s'='win_G2W' | s='initial_G2W', a='Go') = {prob:.2f} (Expected: 0.8)")

    # Check an observation probability
    # P(o='win' | s='win_G2W') should be 1.0
    o_win = Observation("Initial")
    obs_prob = task.observation_probability(s_win_g2w, o_win)
    print(f"P(o='win' | s='win_G2W') = {obs_prob:.2f} (Expected: 1.0)")

