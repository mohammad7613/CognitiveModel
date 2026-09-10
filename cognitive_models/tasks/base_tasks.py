from abc import ABC, abstractmethod
from typing import Any, List, Tuple, Dict, Union,Optional
import numpy as np
from numpy.typing import NDArray
import json


# =========================
# Utils and Numeric calculations
# =========================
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

def logsumexp(a: np.ndarray, axis: int = None, keepdims: bool = False) -> np.ndarray:
    amax = np.max(a, axis=axis, keepdims=True)
    res = amax + np.log(np.sum(np.exp(a - amax), axis=axis, keepdims=True))
    if not keepdims:
        res = np.squeeze(res, axis=axis)
    return res

def parse_mdp_config(file_path):
    CONTEXTS = {}
    TRANSITIONS = {}

    with open(file_path, 'r') as f:
        data = json.load(f)

    # Parse contexts and reward probabilities
    for context, states in data["contexts"].items():
        CONTEXTS[context] = {}
        for state, reward_probs in states.items():
            CONTEXTS[context][state] = {float(k): float(v) for k, v in reward_probs.items()}  # Convert to float

    # Parse transition probabilities
    for context, states in data["transitions"].items():
        TRANSITIONS[context] = {}
        for state, transitions in states.items():
            TRANSITIONS[context][state] = {ctx: float(prob) for ctx, prob in transitions.items()}  # Ensure float

    return CONTEXTS, TRANSITIONS



class State:
    def __init__(self, name: str):
        self.name = name
    def __repr__(self): return f"State({self.name})"
    def __eq__(self, other): return isinstance(other, State) and self.name == other.name
    def __hash__(self): return hash(self.name)


class Action:
    def __init__(self, name: str):
        self.name = name
    def __repr__(self): return f"Action({self.name})"
    def __eq__(self, other): return isinstance(other, Action) and self.name == other.name
    def __hash__(self): return hash(self.name)


class Observation:
    def __init__(self, name: str):
        self.name = name
    def __repr__(self): return f"Observation({self.name})"
    def __eq__(self, other): return isinstance(other, Observation) and self.name == other.name
    def __hash__(self): return hash(self.name)




# Discrete Time MDP and POMDP
class BaseMDPTask(ABC):
    def __init__(self, states: List[State], actions: List[Action], Horizon: Union[int,str],D:np.ndarray,*arg, **kwargs):
        print("BaseMDPTaskInint")
        self.states = states
        self.actions = actions
        self._state_index_map = {state: i for i, state in enumerate(states)} 
        self._action_index_map = {action: i for i, action in enumerate(actions)}
        self.Horizon = Horizon # it can be finite or infinite
        self.D = _normalize(np.asarray(D, float).ravel())
    def _resolve_state_to_index(self, state: Any) -> int:
        if isinstance(state, State):
            return self._state_index_map[state]
        return state
    def _resolve_action_to_index(self, action: Any) -> int:
        if isinstance(action, Action):
            return self._action_index_map[action]
        return action
    def _resolve_to_state(self, index: Any) -> State:
        if isinstance(index,State):
            return index
        return self.states[index]
    def _resolve_to_action(self, index: Any) -> Action:  
        if isinstance(index,Action):
            return index  
        return self.actions[index] 

    @abstractmethod
    def transition_probability(self, state: Union[int, State], action: Action, next_state: State) -> float: ...
    
    @abstractmethod
    def available_actions(self, state: Union[int, State]) -> List[Action]: ...

    @abstractmethod
    def next_state(self, state: Union[int, State], action: Action) -> Union[State,int]: ...


class BaseMDPRewardTask(BaseMDPTask):
    @abstractmethod
    def reward_probability(self, state: Union[int, State], action: Action, reward: float) -> float: ...
    @abstractmethod
    def reward(self, state: Union[int, State], action: Action, next_state: Union[int, State]=None) -> float: ...

class BasePOMDPTask(BaseMDPTask):
    def __init__(self, states: List[State], actions: List[Action],observations: List[Observation],*args, **kwargs):
        print("BasePOMDPTaskInint")
        super().__init__(states, actions,*args, **kwargs)
        self.observations = observations
        self._observation_index_map = {obs: i for i, obs in enumerate(observations)}
    @abstractmethod
    def observation_probability(self, state: Union[int, State], observation: Union[int,Observation]) -> float: ...
    
    def _resolve_observation_to_index(self, observation: Any) -> int:
        if isinstance(observation, Observation):
            return self._observation_index_map[observation]
        return observation
    def _resolve_to_observation(self, observation: Any) -> Observation:
        if isinstance(observation, Observation):
            return observation
        return self.observations[observation]
    
    @abstractmethod
    def next_observation(self, state: Union[int, State], action: Action) -> Union[Observation,int]: ...
    
class BasePOMDPRewardTask(BasePOMDPTask):
    @abstractmethod
    def reward_probability(self, state: Union[int, State], action: Action, reward: float) -> float: ...
    @abstractmethod
    def reward(self, state: Union[int, State], action: Action, next_state: Union[int, State]=None) -> float: ...

# === Tabular Implementation ===
class TabularMDPTask(BaseMDPTask):
    def __init__(self, states: List[State], actions: List[Action], T: np.ndarray, *args, **kwargs):
        print("TabularMDPTaskInint")
        super().__init__(states, actions,*args, **kwargs)
        self.T = T  # shape: [A, S, S']

    def transition_probability(self, state: Union[int, State], action: Union[Action,int], next_state: Union[int, State]) -> float:
        s_idx = self._resolve_state_to_index(state)
        a_idx = self._resolve_action_to_index(action)
        s_next_idx = self._resolve_state_to_index(next_state)
        return self.T[a_idx, s_idx, s_next_idx]
    
    def next_state(self, state: Union[int, State], action: Action) -> Union[State,int]:
        s_idx = self._resolve_state_to_index(state)
        a_idx = self._resolve_action_to_index(action)
        next_s_index = np.random.choice(np.arange(self.T.shape[1]), p=self.T[a_idx,s_idx,:])
        return next_s_index


    def available_actions(self, state: State) -> List[Action]:
        return self.actions            

class TabularMDPRewardTask(TabularMDPTask,BaseMDPRewardTask):
    def __init__(self, states: List[State], actions: List[Action], T: np.ndarray, *args, **kwargs):
        super().__init__(states, actions,T=T,*args, **kwargs)
        # self.T = T  # shape: [A, S, S']


class TabularPOMDPTask(TabularMDPTask,BasePOMDPTask):
    def __init__(self,
                 states: List[State],
                 actions: List[Action],
                 observations: List[Observation],
                 T: np.ndarray,
                 O: np.ndarray,*args, **kwargs):
        print("TabularPOMDPTask")
        super().__init__(states=states,actions=actions,observations=observations,T=T,*args, **kwargs)
        self.O = _normalize(np.asarray(O, float), axis=1)  # shape: [S, O] 

    def observation_probability(self, state: Union[int, State], observation: Union[Observation,int]) -> float:
        s_idx = self._resolve_state_to_index(state)
        o_idx = self._resolve_observation_to_index(observation)
        return self.O[s_idx, o_idx]
    
    def next_observation(self, state: Union[int, State], action: Action)-> Union[Observation,int]:
        sp = self.next_state(state, action)  # act → transition
        p_o = _normalize(self.O[sp, :])     # then observe from s'
        return int(np.random.choice(self.O.shape[1], p=p_o))


    

class TabularPOMDPRewardTask(TabularPOMDPTask, BasePOMDPRewardTask):
    def __init__(self,
                 states: List[State],
                 actions: List[Action],
                 observations: List[Observation],
                 T: np.ndarray,
                 O: np.ndarray,*args, **kwargs):
        print("TabularPOMDPTask")
        super().__init__(states=states,actions=actions,observations=observations,T=T, O=O,*args, **kwargs)

# === Flexible Implementation ===
class FlexibleMDPTask(BaseMDPTask):
    def __init__(self, states: List[State], actions: List[Action],transitions: Dict[Tuple[State, Action, State], float],
                 action_map: Dict[State, List[Action]],*args, **kwargs):
        super().__init__(states, actions,*args, **kwargs)         
        self.transitions = transitions
        self.action_map = action_map

    def transition_probability(self, state: Union[int, State], action: Union[int, Action], next_state: Union[int, State]) -> float:
        state = self._resolve_to_state(state)
        action = self._resolve_to_action(action)
        next_state = self._resolve_to_state(next_state)
        return self.transitions.get((state, action, next_state), 0.0)

    def available_actions(self, state: State) -> List[Action]:
        return self.action_map.get(state, [])

# === Flexible Implementation ===
class FlexibleMDPRewardTask(FlexibleMDPTask,BaseMDPRewardTask):
    def __init__(self, states: List[State], actions: List[Action],transitions: Dict[Tuple[State, Action, State], float],
                 action_map: Dict[State, List[Action]],*args, **kwargs):
        super().__init__(states, actions,transitions=transitions,action_map=action_map,*args, **kwargs)         


class FlexiblePOMDPTask(FlexibleMDPTask,BasePOMDPTask):
    def __init__(self, states: List[State],
                 actions: List[Action],
                 observations: List[Observation],
                 transitions: Dict[Tuple[State, Action, State], float],
                 action_map: Dict[State, List[Action]],
                 observation_probs: Dict[Tuple[State, Observation], float],*args, **kwargs):
        super().__init__(states=states,actions=actions,observations=observations,transitions=transitions,action_map=action_map,*args, **kwargs)
        self.observation_probs = observation_probs
  
    def observation_probability(self, state: Union[State,int], observation: Union[int,Observation]) -> float:
         state = self._resolve_to_state(state)
         observation = self._resolve_to_observation(observation)
         return self.observation_probs.get((state, observation), 0.0)


class FlexiblePOMDPRewardTask(FlexiblePOMDPTask, BasePOMDPRewardTask):
    def __init__(self, states: List[State],
                 actions: List[Action],
                 observations: List[Observation],
                 transitions: Dict[Tuple[State, Action, State], float],
                 action_map: Dict[State, List[Action]],
                 observation_probs: Dict[Tuple[State, Observation], float],*args, **kwargs):
        super().__init__(states=states,actions=actions,transitions=transitions, action_map=action_map,observations=observations,observation_probs=observation_probs,*args, **kwargs)  

