"""Utilities to inspect training runs and evaluate saved policies."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from .common import ARTIFACTS_ROOT  # sets MPLCONFIGDIR before matplotlib import

import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.env_util import make_vec_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot logs and evaluate a saved PPO policy.")
    parser.add_argument("--run-name", type=str, default=None, help="Name under artifacts/ to inspect.")
    parser.add_argument("--run-dir", type=str, default=None, help="Explicit path to a run directory.")
    parser.add_argument("--model-path", type=str, default=None, help="Optional override for the checkpoint to load.")
    parser.add_argument("--episodes", type=int, default=5, help="Episodes to average during model evaluation.")
    parser.add_argument("--seed", type=int, default=123, help="Seed for the evaluation environment.")
    parser.add_argument("--env-id", type=str, default="Hopper-v5", help="Env id to recreate for evaluation.")
    return parser.parse_args()


def resolve_run_dir(args: argparse.Namespace) -> Path:
    if args.run_dir:
        return Path(args.run_dir).expanduser().resolve()
    if args.run_name:
        return (ARTIFACTS_ROOT / args.run_name).resolve()
    raise SystemExit("Please provide --run-name or --run-dir so we know which artifacts to inspect.")


def load_monitor_dataframe(monitor_dir: Path) -> pd.DataFrame:
    """Load Gymnasium Monitor CSV files and return a single tidy frame."""
    csv_files = sorted(monitor_dir.glob("*.csv"))
    frames = []
    for csv_path in csv_files:
        # Each file starts with a JSON metadata line followed by the header row,
        # so we skip that metadata line and let pandas parse the header normally.
        df = pd.read_csv(csv_path, skiprows=1)
        df = df.rename(columns={"r": "r", "l": "l", "t": "t"})
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["r", "l", "t"])
    combined = pd.concat(frames, ignore_index=True)
    combined = combined[["r", "l", "t"]].apply(pd.to_numeric)
    combined.sort_values("t", inplace=True)
    combined.reset_index(drop=True, inplace=True)
    return combined


def load_progress(metrics_dir: Path) -> pd.DataFrame:
    csv_path = metrics_dir / "progress.csv"
    if not csv_path.exists():
        return pd.DataFrame()
    return pd.read_csv(csv_path)


def plot_training_curves(train_df: pd.DataFrame, progress_df: pd.DataFrame, output_path: Path) -> None:
    if train_df.empty:
        print("No monitor data found; skipping reward plot.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    steps = train_df["t"]
    rewards = train_df["r"]
    rolling = rewards.rolling(window=50, min_periods=1).mean()
    axes[0].plot(steps, rewards, alpha=0.3, label="Episodic reward")
    axes[0].plot(steps, rolling, label="Rolling mean (50 episodes)")
    axes[0].set_title("Training Reward vs. Timesteps")
    axes[0].set_xlabel("Timesteps")
    axes[0].set_ylabel("Episode reward")
    axes[0].legend()

    value_loss_col = None
    for candidate in ("train/value_loss", "value_loss"):
        if candidate in progress_df.columns:
            value_loss_col = candidate
            break

    if not progress_df.empty and value_loss_col:
        if "time/total_timesteps" in progress_df.columns:
            x_axis = progress_df["time/total_timesteps"]
        else:
            x_axis = progress_df.index
        axes[1].plot(x_axis, progress_df[value_loss_col])
        axes[1].set_title("Value Loss (from SB3 progress.csv)")
        axes[1].set_xlabel("Timesteps")
        axes[1].set_ylabel("Loss")
    else:
        axes[1].text(0.5, 0.5, "value_loss not logged to CSV.", ha="center", va="center")
        axes[1].set_axis_off()

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plots to {output_path}")


def summarize_rewards(train_df: pd.DataFrame) -> None:
    if train_df.empty:
        print("No training episodes logged yet.")
        return
    print(
        "Training reward stats -> "
        f"mean: {train_df['r'].mean():.1f}, "
        f"median: {train_df['r'].median():.1f}, "
        f"max: {train_df['r'].max():.1f}"
    )


def evaluate_checkpoint(model_path: Path, vecnormalize_path: Path, env_id: str, seed: int, episodes: int) -> Tuple[np.ndarray, np.ndarray]:
    if not model_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    model = PPO.load(str(model_path))
    eval_env = make_vec_env(env_id, n_envs=1, seed=seed)
    if vecnormalize_path.exists():
        eval_env = VecNormalize.load(str(vecnormalize_path), eval_env)
        eval_env.training = False
        eval_env.norm_reward = False
    rewards, lengths = evaluate_policy(
        model,
        eval_env,
        n_eval_episodes=episodes,
        deterministic=True,
        return_episode_rewards=True,
    )
    return np.array(rewards), np.array(lengths)


def main() -> None:
    args = parse_args()
    run_dir = resolve_run_dir(args)
    monitor_train_dir = run_dir / "monitor" / "train"
    metrics_dir = run_dir / "metrics"
    plots_dir = run_dir / "plots"
    vecnorm_path = run_dir / "vecnormalize.pkl"

    monitor_df = load_monitor_dataframe(monitor_train_dir)
    progress_df = load_progress(metrics_dir)
    summarize_rewards(monitor_df)
    plot_training_curves(monitor_df, progress_df, plots_dir / "training_diagnostics.png")

    if args.model_path:
        model_path = Path(args.model_path)
    else:
        candidate = run_dir / "models" / "best_model.zip"
        if candidate.exists():
            model_path = candidate
        else:
            model_path = run_dir / "models" / "ppo_final.zip"
    rewards, lengths = evaluate_checkpoint(model_path, vecnorm_path, args.env_id, args.seed, args.episodes)
    print(
        f"Evaluation -> model: {model_path.name}, "
        f"episodes: {len(rewards)}, "
        f"mean reward: {rewards.mean():.1f} ± {rewards.std():.1f}, "
        f"mean length: {lengths.mean():.1f}"
    )


if __name__ == "__main__":
    main()
