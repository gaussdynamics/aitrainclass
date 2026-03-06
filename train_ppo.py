"""
Train a PPO policy on TrainStopEnv (no rendering).
Saves the model to trainstop_ppo.zip. Run from project root:
  python train_ppo.py
"""

import os
import sys

# Add project root for imports
_root = os.path.dirname(os.path.abspath(__file__))
if _root not in sys.path:
    sys.path.insert(0, _root)

import numpy as np
from trainstop_env import TrainStopEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv


def make_env():
    return TrainStopEnv(render_mode=None)


def main():
    print("Training PPO on TrainStopEnv (4 envs, 50k steps, no render)...")
    vec_env = DummyVecEnv([make_env] * 4)
    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        seed=42,
    )
    model.learn(total_timesteps=50_000)
    vec_env.close()

    save_path = os.path.join(_root, "trainstop_ppo.zip")
    model.save(save_path)
    print(f"Model saved to {save_path}")

    # Quick eval
    eval_env = TrainStopEnv(render_mode=None)
    rewards, successes = [], []
    for ep in range(5):
        obs, _ = eval_env.reset(seed=100 + ep)
        done = False
        ep_rew = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = eval_env.step(int(action))
            ep_rew += reward
            done = terminated or truncated
        rewards.append(ep_rew)
        successes.append(info.get("success", False))
    eval_env.close()
    print(f"Eval (5 episodes): mean reward = {np.mean(rewards):.2f}, success rate = {np.mean(successes):.0%}")


if __name__ == "__main__":
    main()
