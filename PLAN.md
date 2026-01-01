# RL Project Plan: PPO on Hopper-v4

## Goal
- Build a learn-by-reading RL training script that teaches how to train a Stable-Baselines3 agent on a MuJoCo task.
- Highlight each stage with rich comments so every new concept is introduced alongside rationale.
- Produce reproducible plots/stats that help us reason about policy quality beyond raw episodic reward.

## Environment & Algorithm Choice
- **Environment**: `Hopper-v4` from Gymnasium's MuJoCo suite – single-leg hopping is quick to simulate, easier to debug, yet shows meaningful dynamics.
- **Algorithm**: `PPO` from Stable-Baselines3 – robust on MuJoCo tasks, well documented, and exposes interpretable hyperparameters for educational commentary.

## Work Breakdown
1. **Repo Scaffolding & Utilities**
   - Set up a `src/` package with modules for training (`train.py`), evaluation/visualization (`analyze.py`), and shared helpers (`common.py`).
   - Configure deterministic seeding helpers and a stats directory for saved checkpoints, tensorboard logs, and plots.
2. **Training Script**
   - Instantiate Hopper with Gymnasium, wrap with Monitor/VecNormalize for logging & normalization.
   - Configure PPO hyperparameters that balance learning speed and stability; explain every key knob in comments.
   - Implement callback(s) for model checkpointing and evaluation during training.
3. **Evaluation & Visualization**
   - Load the best checkpoint, run deterministic rollouts with video or state logging, and compute summary metrics (mean reward, episode length, return variance).
   - Generate Matplotlib plots for training reward vs. timesteps and value-loss trends (pull data from SB3 monitor logs).
4. **User-Facing Entry Points**
   - Provide CLI instructions (`python -m src.train --total-timesteps …`) plus config presets for quick experiments.
   - Document how to continue training from checkpoints and how to launch analysis.

## Stretch Ideas (time permitting)
- Add a reward normalization toggle and show its impact.
- Log additional diagnostics (e.g., joint positions) for educational plots.
- Experiment with another MuJoCo task (Ant-v4) using the same scaffold to compare learning curves.
