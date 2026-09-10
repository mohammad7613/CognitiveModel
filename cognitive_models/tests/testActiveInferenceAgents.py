import numpy as np
import matplotlib.pyplot as plt
import unittest

from cognitive_models.tasks.Tmaze_tasks import TMazeMini
from cognitive_models.learning.base_active_inference_agent import (
    SimpleActiveInferenceAgent,
    GammaUpdateActiveInferenceAgent,
)
from cognitive_models.learning.environment import POMDPEnvironment

def run_demo(seed=0, sample_actions=False):
    rng = np.random.default_rng(seed)

    # 1) build task
    task = TMazeMini(p_reward=0.98)   # exposes: O (S,O), T (U,S,S), D, Horizon, policies, C_log

    # 2) build agent (knows true A,B,C,D)
    agent = SimpleActiveInferenceAgent(
        task=task,
        policies=task.policies,   # (P,H)
        C_log=task.C_log,         # (H,O) or (O,)
        gamma=3.2
    )

    # 3) environment (true world)
    env = POMDPEnvironment(task=task, agent=agent)

    # choose a true initial hidden state s0 (CENTER, pick one context)
    # TMazeMini states are place×context; CENTER indices are 0 and 4 (for LCTX and RCTX).
    # Let's force R-context: CENTER,RCTX = 4
    Context = 0
    place = 0
    s0 = place  + 4 * Context  # CENTER + 4 * RCTX

    # 4) run episode (H decisions)
    out = env.run_episode(H=task.Horizon, TrialNumber=14, sample_actions=sample_actions)
    print()
    # 5) print quick monitors
    print("Observations:", out["observations"])
    print("Actions     :", out["actions"])
    print("Q(pi) shape :", out["Qpi"])  # (H,P)
    print("Q(u_t) shape:", out["Qa"].shape)   # (H,U)

    # 6) compute a simple performance score:
    # reward observations are "L_reward" or "R_reward"
    obs_names = [o.name for o in task.observations]
    print(obs_names)
    iL = obs_names.index("L_reward")
    iR = obs_names.index("R_reward")
    rewards = np.isin(out["observations"], [iL, iR]).astype(int)
    print(f"Rewarded outcomes: {rewards.tolist()}  (sum={rewards.sum()})")

    # 7) quick plots: policy posterior and action distribution over time
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    im0 = axes[0].imshow(out["Qpi"], aspect="auto")
    axes[0].set_title("Policy posterior Q(π) over time")
    axes[0].set_xlabel("π index")
    axes[0].set_ylabel("t")
    fig.colorbar(im0, ax=axes[0], shrink=0.8)

    U = out["Qa"].shape[1]
    im1 = axes[1].imshow(out["Qa"], aspect="auto")
    axes[1].set_title("Action distribution Q(u_t) over time")
    axes[1].set_xlabel("action index")
    axes[1].set_ylabel("t_tau")
    axes[1].set_xlim(0, U)
    fig.colorbar(im1, ax=axes[1], shrink=0.8)

    axes[2].plot(out["reward"], marker='o')
    axes[2].set_title("Cumulative Reward over time")
    axes[2].set_xlabel("time step")
    axes[2].set_ylabel("Cumulative Reward")

    plt.tight_layout()
    plt.show()

class TestGammaUpdateAgent(unittest.TestCase):
    def setUp(self):
        self.task = TMazeMini(p_reward=0.95)

    def test_gamma_delta_rule(self):
        agent = GammaUpdateActiveInferenceAgent(
            task=self.task,
            policies=self.task.policies,
            C_log=self.task.C_log,
            gamma=2.0,
            gamma_learning_rate=1.0,
            gamma_bounds=(0.1, 10.0),
        )
        start_gamma = agent.gamma
        G = np.linspace(0.0, 1.0, agent.P)
        prior = np.zeros(agent.P)
        prior[0] = 1.0
        posterior = np.zeros(agent.P)
        posterior[-1] = 1.0
        agent._prior_Q_pi = prior

        agent._update_gamma_precision(G, posterior)

        expected = np.clip(start_gamma + (G[0] - G[-1]), 0.1, 10.0)
        self.assertAlmostEqual(agent.gamma, expected)
        self.assertEqual(len(agent.gamma_history), 2)
        self.assertTrue(np.allclose(agent._prior_Q_pi, posterior))

    def test_update_beliefs_records_gamma_history(self):
        agent = GammaUpdateActiveInferenceAgent(
            task=self.task,
            policies=self.task.policies,
            C_log=self.task.C_log,
            gamma=1.5,
            gamma_learning_rate=0.3,
            gamma_bounds=(0.1, 10.0),
        )
        self.assertEqual(len(agent.gamma_history), 1)
        agent.update_beliefs(self.task.observations[0])
        self.assertEqual(len(agent.gamma_history), 2)
        self.assertTrue(0.1 <= agent.gamma <= 10.0)


if __name__ == "__main__":
    unittest.main()
