"""Run a trained PPO policy with the correct VecNormalize stats."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from .common import ARTIFACTS_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Roll out a trained PPO Hopper policy.")
    parser.add_argument("--run-name", type=str, default=None, help="Name under artifacts/ to inspect.")
    parser.add_argument("--run-dir", type=str, default=None, help="Explicit path to a run directory.")
    parser.add_argument("--model-path", type=str, default=None, help="Override checkpoint to load.")
    parser.add_argument("--episodes", type=int, default=3, help="Episodes to run.")
    parser.add_argument("--seed", type=int, default=123, help="Seed for the evaluation environment.")
    parser.add_argument("--env-id", type=str, default="Hopper-v5", help="Env id to recreate for evaluation.")
    parser.add_argument("--render", action="store_true", help="Render using the environment GUI.")
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic actions instead of deterministic policy.",
    )
    return parser.parse_args()


def resolve_run_dir(args: argparse.Namespace) -> Path:
    if args.run_dir:
        return Path(args.run_dir).expanduser().resolve()
    if args.run_name:
        return (ARTIFACTS_ROOT / args.run_name).resolve()
    raise SystemExit("Please provide --run-name or --run-dir so we know which artifacts to inspect.")


def build_env(env_id: str, seed: int, render: bool) -> VecNormalize | object:
    env_kwargs = {"render_mode": "human"} if render else None
    vec_env = make_vec_env(env_id, n_envs=1, seed=seed, env_kwargs=env_kwargs)
    return vec_env


def load_checkpoint(run_dir: Path, model_path_arg: str | None) -> Path:
    if model_path_arg:
        return Path(model_path_arg)
    best = run_dir / "models" / "best_model.zip"
    if best.exists():
        return best
    return run_dir / "models" / "ppo_final.zip"


def main() -> None:
    args = parse_args()
    run_dir = resolve_run_dir(args)
    vecnorm_path = run_dir / "vecnormalize.pkl"
    model_path = load_checkpoint(run_dir, args.model_path)

    env = build_env(args.env_id, args.seed, args.render)
    if vecnorm_path.exists():
        env = VecNormalize.load(str(vecnorm_path), env)
        env.training = False
        env.norm_reward = False

    model = PPO.load(str(model_path), env=env)
    rewards: List[float] = []
    obs = env.reset()
    episode_reward = 0.0
    episodes_finished = 0
    deterministic = not args.stochastic

    while episodes_finished < args.episodes:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, done, _ = env.step(action)
        episode_reward += float(reward[0])
        if done[0]:
            rewards.append(episode_reward)
            episodes_finished += 1
            print(f"Episode {episodes_finished} reward: {episode_reward:.1f}")
            episode_reward = 0.0

    if rewards:
        rewards_arr = np.array(rewards)
        print(
            f"Mean reward over {len(rewards)} episodes: "
            f"{rewards_arr.mean():.1f} ± {rewards_arr.std():.1f}"
        )


if __name__ == "__main__":
    main()
