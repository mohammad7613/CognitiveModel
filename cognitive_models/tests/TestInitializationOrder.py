# from cognitive_models import TabularPOMDPTask,Observation,State,Action
# import numpy as np

# # Create dummy states/actions/observations
# states = [State("s1"), State("s2")]
# actions = [Action("a1"), Action("a2")]
# observations = [Observation("o1"), Observation("o2")]

# # Dummy transition & observation matrices
# B = np.ones((len(actions), len(states), len(states))) / len(states)
# A = np.ones((len(states), len(observations))) / len(observations)

# # Instantiate TabularPOMDPTask
# task = TabularPOMDPTask(states, actions, observations, T=B, O=A)
# print(task.T)
import numpy as np
from cognitive_models import (
    State,
    Action,
    Observation,
    BaseMDPTask,
    BasePOMDPTask,
    TabularMDPTask,
    TabularMDPRewardTask,
    TabularPOMDPTask,
    TabularPOMDPRewardTask,
    FlexibleMDPTask,
    FlexibleMDPRewardTask,
    FlexiblePOMDPTask,
    FlexiblePOMDPRewardTask
)

# --- Common Setup ---
# Define the core components of the environment
states = [State("s1"), State("s2")]
actions = [Action("a1"), Action("a2")]
observations = [Observation("o1"), Observation("o2")]

num_states = len(states)
num_actions = len(actions)
num_obs = len(observations)

print("--- Testing Task Initializations ---\n")

# --- 1. Test Tabular Implementations ---
print("--- 1. Tabular Tasks ---")

# Dummy transition matrix T(a, s, s')
# Represents P(s' | s, a)
T_matrix = np.full((num_actions, num_states, num_states), 1.0 / num_states)
T_matrix[0, 0, :] = [0.9, 0.1] # Action a1 in state s1 transitions mostly to s1
T_matrix[1, 1, :] = [0.1, 0.9] # Action a2 in state s2 transitions mostly to s2


# Dummy observation matrix O(s, o)
# Represents P(o | s)
O_matrix = np.full((num_states, num_obs), 1.0 / num_obs)
O_matrix[0, :] = [0.8, 0.2] # State s1 usually gives observation o1
O_matrix[1, :] = [0.2, 0.8] # State s2 usually gives observation o2

# Dummy reward matrix R(s, a)
# A deterministic reward for being in a state and taking an action
R_matrix_sa = np.array([
    [1.0, 0.0],  # Rewards for action a1 in states (s1, s2)
    [0.0, 5.0]   # Rewards for action a2 in states (s1, s2)
])


# 1.1 Test TabularMDPTask
try:
    task_tabular_mdp = TabularMDPTask(states, actions, T=T_matrix)
    print("✅ TabularMDPTask initialized successfully.")
    assert np.array_equal(task_tabular_mdp.T, T_matrix)
    print(f"   - Transition for (s1, a1, s1) is {task_tabular_mdp.transition_probability(states[0], actions[0], states[0])}")
    print(isinstance(task_tabular_mdp,   BasePOMDPTask))
except Exception as e:
    print(f"❌ TabularMDPTask failed initialization: {e}")

# 1.2 Test TabularMDPRewardTask
class SimpleTabularMDPRewardTask(TabularMDPRewardTask):
    """Concrete implementation for testing."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # For testing, we add the reward matrix directly
        self.R = R_matrix_sa
    
    def reward(self, state, action, next_state=None) -> float:
        s_idx = self._resolve_state_to_index(state)
        a_idx = self._resolve_action_to_index(action)
        return self.R[a_idx, s_idx]

    def reward_probability(self, state, action, reward) -> float:
        # Assuming deterministic reward for simplicity
        return 1.0 if self.reward(state, action) == reward else 0.0

try:
    task_tabular_mdp_reward = SimpleTabularMDPRewardTask(states, actions, T=T_matrix)
    print("✅ TabularMDPRewardTask initialized successfully.")
    assert np.array_equal(task_tabular_mdp_reward.T, T_matrix)
    print(f"   - Reward for (s2, a2) is {task_tabular_mdp_reward.reward(states[1], actions[1])}")
    print(isinstance(task_tabular_mdp_reward,   BasePOMDPTask))
except Exception as e:
    print(f"❌ TabularMDPRewardTask failed initialization: {e}")


# 1.3 Test TabularPOMDPTask
try:
    task_tabular_pomdp = TabularPOMDPTask(states, actions, observations, T=T_matrix, O=O_matrix)
    print("✅ TabularPOMDPTask initialized successfully.")
    assert np.array_equal(task_tabular_pomdp.T, T_matrix)
    assert np.array_equal(task_tabular_pomdp.O, O_matrix)
    print(f"   - Observation prob for (s1, o1) is {task_tabular_pomdp.observation_probability(states[0], observations[0])}")
    print(isinstance(task_tabular_pomdp,   BasePOMDPTask))
except Exception as e:
    print(f"❌ TabularPOMDPTask failed initialization: {e}")


# 1.4 Test TabularPOMDPRewardTask
class SimpleTabularPOMDPRewardTask(TabularPOMDPRewardTask):
    """Concrete implementation for testing."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.R = R_matrix_sa
    
    def reward(self, state, action, next_state=None) -> float:
        s_idx = self._resolve_state_to_index(state)
        a_idx = self._resolve_action_to_index(action)
        return self.R[a_idx, s_idx]

    def reward_probability(self, state, action, reward) -> float:
        return 1.0 if self.reward(state, action) == reward else 0.0

try:
    task_tabular_pomdp_reward = SimpleTabularPOMDPRewardTask(states, actions, observations, T=T_matrix, O=O_matrix)
    print("✅ TabularPOMDPRewardTask initialized successfully")
    print(isinstance(task_tabular_pomdp_reward,   BasePOMDPTask))
    assert np.array_equal(task_tabular_pomdp_reward.T, T_matrix)
    assert np.array_equal(task_tabular_pomdp_reward.O, O_matrix)
    print(f"   - Reward for (s2, a2) is {task_tabular_pomdp_reward.reward(states[1], actions[1])}")
    print(f"   - Available actions in s1 is {task_tabular_pomdp_reward.available_actions(state=states[0])}")
except Exception as e:
    print(f"❌ TabularPOMDPRewardTask failed initialization: {e}")


print("\n--- 2. Flexible Tasks ---")

# --- 2. Test Flexible Implementations ---

# Dummy transitions dictionary: (state, action, next_state) -> probability
transitions_dict = {
    (states[0], actions[0], states[0]): 0.9,
    (states[0], actions[0], states[1]): 0.1,
    (states[1], actions[1], states[0]): 0.1,
    (states[1], actions[1], states[1]): 0.9,
    # Other transitions are implicitly 0
}

# Dummy action map: state -> [available_actions]
action_map_dict = {
    states[0]: [actions[0]],
    states[1]: [actions[1]]
}

# Dummy observation probabilities: (state, observation) -> probability
obs_probs_dict = {
    (states[0], observations[0]): 0.8,
    (states[0], observations[1]): 0.2,
    (states[1], observations[0]): 0.2,
    (states[1], observations[1]): 0.8,
}

# Dummy reward dictionary (state, action) -> reward value
rewards_dict = {
    (states[0], actions[0]): 1.0,
    (states[1], actions[1]): 5.0,
}

# 2.1 Test FlexibleMDPTask
try:
    task_flex_mdp = FlexibleMDPTask(states, actions, transitions=transitions_dict, action_map=action_map_dict)
    print("✅ FlexibleMDPTask initialized successfully.")
    assert task_flex_mdp.available_actions(states[0]) == [actions[0]]
    print(f"   - Transition for (s1, a1, s1) is {task_flex_mdp.transition_probability(states[0], actions[0], states[0])}")
    print(isinstance(task_flex_mdp,   BasePOMDPTask))
except Exception as e:
    print(f"❌ FlexibleMDPTask failed initialization: {e}")

# 2.2 Test FlexibleMDPRewardTask
class SimpleFlexibleMDPRewardTask(FlexibleMDPRewardTask):
    """Concrete implementation for testing."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rewards = rewards_dict

    def reward(self, state, action, next_state=None) -> float:
        state = self._resolve_to_state(state)
        action = self._resolve_to_action(action)
        return self.rewards.get((state, action), 0.0)
    
    def reward_probability(self, state, action, reward) -> float:
        return 1.0 if self.reward(state, action) == reward else 0.0


task_flex_mdp_reward = SimpleFlexibleMDPRewardTask(states, actions, transitions=transitions_dict, action_map=action_map_dict)
print("✅ FlexibleMDPRewardTask initialized successfully.")
assert task_flex_mdp_reward.available_actions(states[1]) == [actions[1]]
print(f"   - Reward for (s2, a2) is {task_flex_mdp_reward.reward(states[1], actions[1])}")
print(isinstance(task_flex_mdp_reward,   BasePOMDPTask))


# 2.3 Test FlexiblePOMDPTask
try:
    task_flex_pomdp = FlexiblePOMDPTask(states, actions, observations=observations,transitions=transitions_dict, action_map=action_map_dict, observation_probs=obs_probs_dict)
    print("✅ FlexiblePOMDPTask initialized successfully.")
    assert task_flex_pomdp.available_actions(states[0]) == [actions[0]]
    print(f"   - Observation prob for (s1, o1) is {task_flex_pomdp.observation_probability(states[0], observations[0])}")
    print(isinstance(task_flex_pomdp,   BasePOMDPTask))
except Exception as e:
    print(f"❌ FlexiblePOMDPTask failed initialization: {e}")


# 2.4 Test FlexiblePOMDPRewardTask
class SimpleFlexiblePOMDPRewardTask(FlexiblePOMDPRewardTask):
    """Concrete implementation for testing."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rewards = rewards_dict

    def reward(self, state, action, next_state=None) -> float:
        state = self._resolve_to_state(state)
        action = self._resolve_to_action(action)
        return self.rewards.get((state, action), 0.0)
    
    def reward_probability(self, state, action, reward) -> float:
        return 1.0 if self.reward(state, action) == reward else 0.0

try:
    task_flex_pomdp_reward = SimpleFlexiblePOMDPRewardTask(states, actions, observations=observations,transitions=transitions_dict, action_map=action_map_dict, observation_probs=obs_probs_dict)
    print("✅ FlexiblePOMDPRewardTask initialized successfully.")
    assert task_flex_pomdp_reward.available_actions(states[1]) == [actions[1]]
    print(f"   - Reward for (s2, a2) is {task_flex_pomdp_reward.reward(states[1], actions[1])}")
    print(f"   - Observation prob for (s2, o2) is {task_flex_pomdp_reward.observation_probability(states[1], observations[1])}")
    print(isinstance(task_flex_pomdp_reward,   BasePOMDPTask))
except Exception as e:
    print(f"❌ FlexiblePOMDPRewardTask failed initialization: {e}")

print("\n--- All Tests Completed ---")


