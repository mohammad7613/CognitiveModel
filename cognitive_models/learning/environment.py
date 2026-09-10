from ..tasks import BaseMDPTask, BasePOMDPTask
from .base_learning import RLLearning
from typing import Any, List, Tuple
import numpy as np
from .base_active_inference_agent import SimpleActiveInferenceAgent
from .base_active_inference_agent import _normalize


class MDPEnvironment:
    def __init__(self, agent: RLLearning, task: BaseMDPTask):
        """
        Initialize the environment with an RL agent, MDP model, and terminal state.

        Parameters:
        - agent (Learning): The reinforcement learning agent.
        - task (Task): The Markov Decision Process model or Partially Observable MDP.
        - terminal_state (int): The index of the terminal state in the MDP/POMDP.
        """
        self.agent = agent
        self.task = task

    def simulate_interaction(self, initial_state_idx: int, max_steps: int=100)-> Tuple[RLLearning, np.ndarray]:
        """
        Simulate the interaction of the RL agent with the MDP until the terminal state is reached.

        Parameters:
        - initial_state_idx (int): The index of the initial state in the MDP.
        - max_steps (int): The maximum number of steps for the simulation.

        Returns:
        - RL: The RL agent after simulation, with updated parameters and Q-values.
        """
        state_idx = initial_state_idx
        step = 0
        trajectory = np.zeros((max_steps, 3))
        value_information = np.zeros((max_steps,3))
        while not self.task.is_terminal(state_idx) and step < max_steps:
            # RL agent chooses an action based on the current state
            action = self.agent.choose_action(state_idx)

            # MDP determines the next state and the reward for the chosen action
            next_state_idx = self.task.next_state(state_idx, action)
            reward = self.task.reward(state_idx, action)

            # RL agent updates its learning based on the action and reward
            delta,Q = self.agent.learning_strategy(state_idx, action, reward)

            trajectory[step] = [state_idx, action, reward]
            value_information[step] = [reward,delta,Q]

            # Move to the next state
            state_idx = next_state_idx
            step += 1

        return self.agent,trajectory,value_information



# =========================
# Environment (interaction loop)
# =========================
class POMDPEnvironment:
    """
    Simple environment loop for a tabular POMDP:
      - keeps a true hidden state
      - given agent-chosen action u_t, samples s_{t+1} ~ B[u_t, s_t, :]
      - then samples o_t ~ A[:, s_{t+1}]
      - agent uses observation history to decide next action
    """
    def __init__(self, task: BasePOMDPTask, agent: SimpleActiveInferenceAgent):
        self.task = task
        self.agent = agent
        self.rng = np.random.default_rng(0)

    def step(self, s: int, u: int) -> Tuple[int, int]:
        # transition
        p_sp = _normalize(self.task.T[u, s, :])
        s_next = int(self.rng.choice(len(p_sp), p=p_sp))
        # observe from new state
        p_o = _normalize(self.task.O[s_next, :])
        o = int(self.rng.choice(len(p_o), p=p_o))
        return s_next, o

    def run_episode(self, H: int, TrialNumber: int, sample_actions: bool = False) -> dict[str, np.ndarray]:
        observations: List[int] = []
        # contexes = [0,4,4,4,4,4,4]  # initial states for each trial (alternating contexts)
        contexes = [0,4,4,4,4,4,4,4,4,4,4,4,4,4]  # initial states for each trial (alternating contexts)
        contexes = [4,0,0,0,0,0,0,0,0,0,0,0,0,0]  # initial states for each trial (alternating contexts)
        self.agent.Qpi_log.clear(); self.agent.Qa_log.clear()
        self.agent.actions.clear(); self.agent.obs_log.clear()
        reward = np.zeros(TrialNumber*H)
        for trial in range(TrialNumber):
                s = contexes[trial]  # reset to CENTER with alternating context
                for t in range(H):
                    u, _ = self.agent.select_action(observations, tau=t, sample=sample_actions, rng=self.rng)
                    s, o = self.step(s, u)
                    if o in [3,5]:  # reward observations
                        reward[trial*H + t] = 1
                    observations.append(o)
                    self.agent.obs_log.append(o)
        cumulative_reward = np.cumsum(reward)
        return {
            "Qpi": np.vstack(self.agent.Qpi_log),  # (H,P)
            "Qa":  np.vstack(self.agent.Qa_log),   # (H,U)
            "actions": np.asarray(self.agent.actions),   # (H,)
            "observations": np.asarray(self.agent.obs_log),  # (H,)
            "reward": cumulative_reward
        }