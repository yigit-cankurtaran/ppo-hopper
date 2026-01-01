"""Shared helpers for the Hopper PPO project."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import random
import torch

# Many plotting libs expect a writable config dir. Creating one here avoids
# noisy warnings when Matplotlib is imported indirectly (e.g., by SB3 helpers).
MPL_CACHE = Path(".mpl-cache")
MPL_CACHE.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE.resolve()))

LOCAL_CACHE = Path(".cache")
LOCAL_CACHE.mkdir(exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(LOCAL_CACHE.resolve()))

# Root directory that will host run artifacts (checkpoints, logs, plots).
ARTIFACTS_ROOT = Path("artifacts")


@dataclass
class RunPaths:
    """Convenience container for all directories used in a single run."""

    run_name: str
    run_dir: Path
    models_dir: Path
    monitor_dir: Path
    tensorboard_dir: Path
    plots_dir: Path
    metrics_dir: Path
    vecnormalize_path: Path


def timestamped_run_name(prefix: str = "ppo_hopper") -> str:
    """Return a human friendly run name with a timestamp suffix."""
    now = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{prefix}-{now}"


def prepare_run_paths(run_name: str) -> RunPaths:
    """Create the directory layout for a run and return handy references."""
    ARTIFACTS_ROOT.mkdir(parents=True, exist_ok=True)
    run_dir = ARTIFACTS_ROOT / run_name
    models_dir = run_dir / "models"
    monitor_dir = run_dir / "monitor"
    tensorboard_dir = run_dir / "tensorboard"
    plots_dir = run_dir / "plots"
    metrics_dir = run_dir / "metrics"
    for path in (run_dir, models_dir, monitor_dir, tensorboard_dir, plots_dir, metrics_dir):
        path.mkdir(parents=True, exist_ok=True)
    vecnormalize_path = run_dir / "vecnormalize.pkl"
    return RunPaths(
        run_name=run_name,
        run_dir=run_dir,
        models_dir=models_dir,
        monitor_dir=monitor_dir,
        tensorboard_dir=tensorboard_dir,
        plots_dir=plots_dir,
        metrics_dir=metrics_dir,
        vecnormalize_path=vecnormalize_path,
    )


def set_global_seeds(seed: Optional[int]) -> None:
    """Seed every RNG we rely on for reproducibility."""
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Running on GPU is optional, but seeding CUDA when available helps avoid drifts.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
