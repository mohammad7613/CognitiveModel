from ..tasks import BaseMDPTask, BasePOMDPTask
from typing import Any, List, Tuple
from abc import ABC, abstractmethod
import numpy as np
from numpy.typing import NDArray

class RLLearning(ABC):
    """Asbstract Base Class for Reinforcement Learning (RL) algorithms."""

    @abstractmethod
    def __init__(self, task: BaseMDPTask, **kwargs):
        """
        Initialize the RL algorithm.

        Args:
            task (MDP): The task to learn.
            kwargs: Additional keyword arguments for the RL algorithm.
        """
        pass

    @abstractmethod
    def learning_strategy(self, state: Any, action: Any, reward: float, next_state: Any) -> None:
        """
        Update the RL algorithm based on the observed transition.

        Args:
            state (Any): The current state.
            action (Any): The action taken.
            reward (float): The reward received.
            next_state (Any): The next state.
        """
        pass

    @abstractmethod
    def choose_action(self, state: Any) -> Any:
        """
        Select an action based on the current state.

        Args:
            state (Any): The current state.

        Returns:
            Any: The selected action.
        """
        pass
    @abstractmethod
    def action_probabilities_sequence(self, state_sequence: NDArray, action_sequence: NDArray, rewards_sequence: NDArray) -> NDArray:
        """
        Return the action probabilities for each action in the sequence.

        Args:
            state_sequence (List[Any]): The sequence of states.
            action_sequence (List[Any]): The sequence of actions.
            rewards_sequence (List[float]): The sequence of rewards.

        Returns:
            List[float]: The action probabilities for each action in the sequence.
        """
        pass
    @abstractmethod
    def action_probability(self, state: Any, action: Any) -> float:
        """
        Return the probability of selecting an action in a given state.

        Args:
            state (Any): The current state.
            action (Any): The action to evaluate.

        Returns:
            float: The probability of selecting `action` in `state`.
        """
        pass
    @abstractmethod
    def set_parameters(self,parameters):
        pass



class ActiveInferenceAgent(ABC):
    """
    Abstract Base Class for Active Inference (AIF) agents.

    This class defines the core structure and necessary methods for an agent that
    perceives and acts by minimizing variational free energy. It is designed to
    work with Partially Observable Markov Decision Process (POMDP) tasks.
    """

    def __init__(self, task: BasePOMDPTask, **kwargs):
        """
        Initializes the Active Inference agent.

        Args:
            task (BasePOMDPTask): The task environment, which provides the agent's
                                  generative model (T, O matrices, states, etc.).
        """
        self.task = task
        self.num_states = len(task.states)
        self.num_actions = len(task.actions)
        self.num_observations = len(task.observations)

        # Initialize beliefs about hidden states (often a uniform prior)
        self.belief_state: NDArray = np.ones(self.num_states) / self.num_states

    @abstractmethod
    def update_beliefs(self, observation: Any) -> NDArray:
        """
        Infers posterior beliefs about hidden states given an observation.

        This is the core of perception in Active Inference. It involves inverting
        the generative model to find the most likely causes (hidden states) of
        sensory input (observations).

        Args:
            observation (Any): The current observation from the environment.

        Returns:
            NDArray: The updated posterior probability distribution over hidden states.
        """
        pass

    @abstractmethod
    def select_action(self) -> Any:
        """
        Selects an action by evaluating policies based on expected free energy.

        This method encapsulates the "active" part of Active Inference. The agent
        calculates the expected free energy for each possible policy (action) and
        selects the one that is expected to minimize future surprise and resolve
        uncertainty.

        Returns:
            Any: The selected action to be performed in the environment.
        """
        pass
    
    @abstractmethod
    def learn_model_parameters(self, state_sequence: List[Any], action_sequence: List[Any], observation_sequence: List[Any]):
        """
        Updates the agent's internal generative model based on experience.

        While the core AIF loop is about inference, the model parameters themselves
        (e.g., transition probabilities) can be learned over time to better reflect
        the statistics of the environment.

        Args:
            state_sequence: A sequence of inferred hidden states.
            action_sequence: A sequence of actions taken.
            observation_sequence: A sequence of observations received.
        """
        pass

    # --- Methods inherited from RLLearning ABC ---

    def choose_action(self, state: Any) -> Any:
        """
        Adapter method to connect with the RLLearning interface.

        In Active Inference, action selection depends on the agent's internal
        belief state, not an external state signal. This method calls the
        AIF-specific `select_action`.

        Args:
            state (Any): The current state (Note: ignored in this implementation,
                         as AIF relies on its internal belief state).

        Returns:
            Any: The selected action.
        """
        return self.select_action()

    def learning_strategy(self, state: Any, action: Any, reward: float, next_state: Any) -> None:
        """
        Adapter for the RLLearning interface. In AIF, learning is not driven
        by reward but by belief updates and model parameter learning.
        This can be used to trigger belief updates based on the outcome (observation).
        """
        # In AIF, the 'next_state' is an observation that drives the next belief update.
        observation = next_state 
        self.update_beliefs(observation)
        # Parameter learning could be triggered here as well if done online.

    def action_probability(self, state: Any, action: Any) -> float:
        """
        (Advanced) Returns the probability of selecting an action given the current beliefs.
        This would be derived from the softmax over expected free energy values.
        """
        # This would require computing the EFE for all actions and returning the softmax probability.
        # For now, we'll placeholder it.
        print("action_probability not yet implemented for AIF.")
        return 1.0 / self.num_actions

    def action_probabilities_sequence(self, state_sequence: NDArray, action_sequence: NDArray, rewards_sequence: NDArray) -> NDArray:
        """
        (Advanced) Computes action probabilities over a sequence for model fitting.
        """
        # This would be a more complex implementation for fitting AIF models to behavioral data.
        print("action_probabilities_sequence not yet implemented for AIF.")
        return np.ones(len(state_sequence)) / self.num_actions

    def set_parameters(self, parameters):
        """
        Sets the agent's parameters (e.g., prior precision, learning rates).
        """
        print(f"Setting parameters: {parameters}")
        # Implementation will be specific to the concrete agent class.
        pass
