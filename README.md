Hopper PPO Training
====================

This repo trains a PPO agent on `Hopper-v5` using Stable-Baselines3 and Gymnasium.
It includes scripts for training, evaluation/plots, and rollout playback with the
correct `VecNormalize` statistics.

Requirements
------------

- Python 3.10+ recommended
- MuJoCo runtime for `Hopper-v5`
- Gymnasium with MuJoCo support

Install (example)
-----------------

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install "stable-baselines3[extra]" "gymnasium[mujoco]" pandas matplotlib
```

Project layout
--------------

- `src/train.py` training entry point
- `src/analyze.py` plot metrics and evaluate a saved model
- `src/play.py` rollout with the saved `VecNormalize` stats
- `artifacts/` run outputs (checkpoints, logs, plots)

Train
-----

```bash
python -m src.train --total-timesteps 5000000 --num-envs 8
```

Key flags (train)
-----------------

- `--total-timesteps` total training budget
- `--num-envs` number of parallel environments
- `--learning-rate` Adam learning rate
- `--n-steps` rollout length per update
- `--gamma` discount factor
- `--gae-lambda` GAE lambda
- `--clip-range` PPO clip range
- `--entropy-coef` entropy bonus
- `--seed` RNG seed
- `--run-name` override auto-generated run name
- `--resume-from` path to a `.zip` checkpoint
- `--checkpoint-every` timesteps between checkpoints
- `--eval-frequency` timesteps between eval sweeps
- `--eval-episodes` episodes per eval sweep

Analyze and evaluate
--------------------

```bash
python -m src.analyze --run-name ppo_hopper-YYYYMMDD-HHMMSS
```

Optional flags:

- `--run-dir` explicit path to a run directory
- `--model-path` override checkpoint to load
- `--episodes` evaluation episodes (default 5)
- `--seed` evaluation seed
- `--env-id` override env id

Rollout / play
--------------

```bash
python -m src.play --run-name ppo_hopper-YYYYMMDD-HHMMSS --render
```

Optional flags:

- `--run-dir` explicit path to a run directory
- `--model-path` override checkpoint to load
- `--episodes` rollout episodes
- `--seed` evaluation seed
- `--env-id` override env id
- `--render` enable GUI rendering
- `--stochastic` use stochastic actions (default is deterministic)

Notes
-----

- Always load `vecnormalize.pkl` for evaluation or rollouts; otherwise the
  observations are out-of-scale and the policy will look worse than it is.
- Artifacts live under `artifacts/<run-name>/` with subfolders for `models/`,
  `monitor/`, `metrics/`, and `plots/`.
