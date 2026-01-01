"""Entry point for training a PPO agent on Hopper-v5.

The script favors readability over clever abstractions so it doubles
as a mini-tutorial. Every major ingredient (seeding, env wrapping,
callbacks, checkpointing) is introduced alongside a short explanation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecNormalize, sync_envs_normalization
from stable_baselines3.common.env_util import make_vec_env

from .common import prepare_run_paths, set_global_seeds, timestamped_run_name


class NormalizedEvalCallback(EvalCallback):
    """EvalCallback that keeps observation normalization stats in sync."""

    def __init__(
        self,
        source_env: VecNormalize,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        # EvalCallback already exposes a read-only training_env property,
        # so we store our reference under a different name.
        self._source_env = source_env

    def _on_step(self) -> bool:
        if isinstance(self.eval_env, VecNormalize):
            sync_envs_normalization(self._source_env, self.eval_env)
        return super()._on_step()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO on Hopper-v5 with SB3.")
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=1_000_000,
        help="Overall training budget.",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=4,
        help="Parallel Hopper instances for faster data collection.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="Adam optimizer learning rate.",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=2048,
        help="Rollout horizon before each policy update.",
    )
    parser.add_argument(
        "--gamma", type=float, default=0.99, help="Discount factor for future rewards."
    )
    parser.add_argument(
        "--gae-lambda",
        type=float,
        default=0.95,
        help="Bias-variance trade-off parameter for GAE.",
    )
    parser.add_argument(
        "--clip-range", type=float, default=0.2, help="PPO ratio clipping parameter."
    )
    parser.add_argument(
        "--entropy-coef",
        type=float,
        default=0.0,
        help="Encourages exploration when > 0.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Override auto-generated run folder name.",
    )
    parser.add_argument(
        "--seed", type=int, default=7, help="Base RNG seed for Python/NumPy/Torch/Gym."
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Path to a PPO checkpoint (.zip) to keep training.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=250_000,
        help="Timesteps between checkpoint saves.",
    )
    parser.add_argument(
        "--eval-frequency",
        type=int,
        default=50_000,
        help="Timesteps between evaluation sweeps.",
    )
    parser.add_argument(
        "--eval-episodes", type=int, default=5, help="Episodes per evaluation call."
    )
    return parser.parse_args()


def build_training_env(
    env_id: str, num_envs: int, seed: int, monitor_dir: Path
) -> VecNormalize:
    """Create a vectorized Hopper env with monitoring + normalization."""
    vec_env = make_vec_env(
        env_id,
        n_envs=num_envs,
        seed=seed,
        monitor_dir=str(monitor_dir),
    )
    # VecNormalize normalizes observations/rewards which stabilizes PPO updates.
    return VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
    )


def build_eval_env(env_id: str, seed: int, monitor_dir: Path) -> VecNormalize:
    """Evaluation env mirrors training setup but freezes normalization stats."""
    eval_env = make_vec_env(
        env_id,
        n_envs=1,
        seed=seed,
        monitor_dir=str(monitor_dir),
    )
    eval_norm = VecNormalize(
        eval_env,
        training=False,
        norm_obs=True,
        norm_reward=False,  # Keep ground-truth reward for logs.
        clip_obs=10.0,
    )
    return eval_norm


def main() -> None:
    args = parse_args()
    run_name = args.run_name or timestamped_run_name()
    set_global_seeds(args.seed)
    paths = prepare_run_paths(run_name)
    env_id = "Hopper-v5"

    # Training env collects rollouts; evaluation env only runs in callbacks.
    train_env = build_training_env(
        env_id, args.num_envs, args.seed, paths.monitor_dir / "train"
    )
    eval_env = build_eval_env(env_id, args.seed + 1000, paths.monitor_dir / "eval")

    policy_kwargs = dict(
        net_arch=[dict(pi=[256, 256], vf=[256, 256])],
    )

    if args.resume_from:
        print(f"Resuming PPO from {args.resume_from}")
        model = PPO.load(
            args.resume_from,
            env=train_env,
            tensorboard_log=str(paths.tensorboard_dir),
        )
    else:
        model = PPO(
            "MlpPolicy",
            train_env,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.n_steps * args.num_envs // 4,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            ent_coef=args.entropy_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=policy_kwargs,
            verbose=1,
            tensorboard_log=str(paths.tensorboard_dir),
        )

    # SB3 writes a CSV called progress.csv in this folder; we plot it later.
    logger = configure(str(paths.metrics_dir), ["stdout", "csv"])
    model.set_logger(logger)

    checkpoint_callback = CheckpointCallback(
        save_freq=max(args.checkpoint_every // args.num_envs, 1),
        save_path=str(paths.models_dir),
        name_prefix="ppo_hopper",
        save_replay_buffer=False,
        save_vecnormalize=False,
        verbose=1,
    )

    eval_callback = NormalizedEvalCallback(
        source_env=train_env,
        eval_env=eval_env,
        best_model_save_path=str(paths.models_dir),
        log_path=str(paths.monitor_dir / "eval_metrics"),
        eval_freq=max(args.eval_frequency // args.num_envs, 1),
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
        render=False,
    )

    callbacks = CallbackList([checkpoint_callback, eval_callback])
    print(
        f"Starting training run '{run_name}' with total timesteps={args.total_timesteps:,}"
    )
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=callbacks,
        progress_bar=True,
    )

    final_model_path = paths.models_dir / "ppo_final"
    model.save(str(final_model_path))
    train_env.save(str(paths.vecnormalize_path))
    print(f"Finished run '{run_name}'. Final policy -> {final_model_path}.zip")
    print(f"VecNormalize stats stored at {paths.vecnormalize_path}")


if __name__ == "__main__":
    main()
