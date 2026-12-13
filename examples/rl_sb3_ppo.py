"""**PPO from Stable-Baselines3 on a Bentrix workbench**, in your own Python process.

    pip install "bentrix[gym]" stable-baselines3 mlflow   # mlflow optional
    python rl_sb3_ppo.py bentrix://lab/<lab>/bench/<bench>

The environment is ``bentrix.gym.TradingEnv`` over the workbench's own venue; the observation is
flattened for SB3. The evaluation uses the training seed plus one. Its ledger hash, reward plugin
and evaluation seed are passed to the tracker (``bentrix.track``) together; ``training_seed`` records the PPO seed
separately. Bentrix writes to MLflow when installed and to W&B when a run is active, so a result there
leads back to its deals.
"""

import sys

import gymnasium as gym
from stable_baselines3 import PPO

from bentrix.gym import TradingEnv
from bentrix.track import identity, log_run


def main(bench: str, steps: int = 5_000, seed: int = 7, local=None) -> dict:
    """Train PPO for ``steps`` and evaluate one episode; ``local`` an open ``bentrix.local.Local`` (yours
    when ``None``). Answers the evaluation's reward and ledger hash."""
    env = gym.wrappers.FlattenObservation(TradingEnv(bench, window=32, episode="window", episode_bars=200, local=local))
    rollout = min(2048, max(64, steps))  # a short run trains on a rollout as short as itself
    model = PPO("MlpPolicy", env, seed=seed, verbose=0, n_steps=rollout, batch_size=min(64, rollout)).learn(total_timesteps=steps)
    eval_seed = seed + 1
    obs, info = env.reset(seed=eval_seed)
    total, done = 0.0, False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        done = terminated or truncated
    log_run(
        identity(ledger_hash=info["ledger_hash"], reward=info["reward"], seed=eval_seed, bench=bench),
        {"algo": "PPO", "steps": steps, "training_seed": seed},
        {"eval_reward": total},
    )
    out = {"eval_reward": total, "ledger_hash": info["ledger_hash"]}
    print(out)
    return out


if __name__ == "__main__":
    main(sys.argv[1])
