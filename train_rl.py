"""Train a centralised policy with Stable-Baselines3 through the simulator's Gymnasium adapter.

    python train_rl.py --output-dir results/rl/tiny-ppo-0              # PPO, 20,000 steps on 'tiny'
    python train_rl.py --algo maskable_ppo --output-dir results/rl/m0  # PPO that samples only legal values
    python train_rl.py --timesteps 2048 --n-steps 256 --output-dir results/rl/smoke   # a quick smoke run

Needs the optional RL packages (README.md, "Reinforcement learning"). Writes into ``--output-dir``:
``model.zip`` (the trained policy), ``training.json`` (settings, versions, training statistics) and
``monitor.csv`` (one row per training episode). The directory must not exist yet unless ``--overwrite``.

This performs real gradient updates (``training.json`` records their number and how far the network
parameters moved), but the default budget is tiny: expect a policy that is not good. Evaluate it on
separate seeds with ``evaluate_rl.py``; do not tune against the simulator's held-out benchmark seeds.
"""
import os
import sys
import time

import click

import rl_example

MAX_TIMESTEPS = 5_000_000


def prepare_output_dir(output_dir, overwrite=False):
    """Reserve an output directory; replacement may touch only known training files."""
    from pathlib import Path
    path = Path(output_dir)
    if path.exists():
        if not overwrite:
            raise click.UsageError("{} already exists; choose a new --output-dir or pass --overwrite".format(path))
        if path.is_symlink() or not path.is_dir():
            raise click.UsageError("--output-dir must be a real directory")
        allowed = {"model.zip", "training.json", "monitor.csv"}
        entries = list(path.iterdir())
        if any(p.name not in allowed or p.is_symlink() or not p.is_file() for p in entries):
            raise click.UsageError("Refusing to overwrite a directory containing unrelated files or links; choose a new --output-dir")
        for entry in entries:
            entry.unlink()
    else:
        path.mkdir(parents=True)


def _parameters(model):
    import torch
    return torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach().clone()


def train(scenario, algo, timesteps, seed, output_dir, n_steps=512, batch_size=128, learning_rate=3e-4,
          adapter_options=None):
    """Train and save a policy; return the training record (also written to ``training.json``)."""
    from stable_baselines3.common.monitor import Monitor
    from airlift.rl import OBSERVATION_VERSION

    algo_class = rl_example.algorithm_class(algo)
    # Given a directory, Monitor writes <dir>/monitor.csv.
    env = Monitor(rl_example.make_gym_env(scenario, adapter_options), filename=output_dir)
    if algo == "maskable_ppo":
        from sb3_contrib.common.wrappers import ActionMasker
        env = ActionMasker(env, lambda e: e.unwrapped.action_masks())
    model = algo_class("MultiInputPolicy", env, seed=seed, n_steps=n_steps, batch_size=batch_size,
                       learning_rate=learning_rate, device="cpu", verbose=0)
    before = _parameters(model)
    started = time.perf_counter()
    model.learn(total_timesteps=timesteps)
    seconds = time.perf_counter() - started
    change = float((_parameters(model) - before).norm())
    model.save(os.path.join(output_dir, "model.zip"))

    returns = [float(r) for r in env.get_wrapper_attr("get_episode_rewards")()]
    record = {
        "scenario": scenario,
        "algo": algo,
        "seed": seed,
        "timesteps_requested": timesteps,
        "timesteps_done": int(model.num_timesteps),
        "hyperparameters": {"n_steps": n_steps, "batch_size": batch_size, "learning_rate": learning_rate,
                            "n_epochs": model.n_epochs, "gamma": model.gamma},
        "adapter_options": dict(adapter_options or {}),
        "observation_version": OBSERVATION_VERSION,
        # SB3 counts optimisation epochs (n_epochs per rollout); each epoch takes one gradient step per minibatch.
        "optimisation_epochs": int(model._n_updates),
        "gradient_steps": int(model._n_updates) * -(-n_steps // batch_size),
        "parameter_change_l2": change,
        "training_episodes": len(returns),
        "training_episode_returns": returns,
        "train_seconds": seconds,
        "versions": rl_example.versions(),
        "note": "Training statistics only; evaluate with evaluate_rl.py on separate seeds.",
    }
    rl_example.write_json_new(os.path.join(output_dir, "training.json"), record, overwrite=True)
    env.close()
    return record


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--scenario", type=click.Choice(rl_example.scenario_names()), default="tiny", show_default=True)
@click.option("--algo", type=click.Choice(rl_example.ALGORITHMS), default="ppo", show_default=True,
              help="ppo ignores the action masks (the adapter drops illegal parts); maskable_ppo (sb3-contrib) "
                   "samples only values the masks allow.")
@click.option("--timesteps", type=click.IntRange(1, MAX_TIMESTEPS), default=20_000, show_default=True,
              help="Simulator steps to train for (bounded at {:,}).".format(MAX_TIMESTEPS))
@click.option("--seed", type=click.IntRange(min=0), default=0, show_default=True,
              help="Seeds the network, PPO and the first training episode; later episodes continue the "
                   "simulator's random stream.")
@click.option("--output-dir", type=click.Path(file_okay=False), required=True,
              help="New directory for model.zip, training.json and monitor.csv.")
@click.option("--overwrite", is_flag=True, default=False,
              help="Replace training artifacts only; refuses directories containing unrelated files or links.")
@click.option("--n-steps", type=click.IntRange(min=2), default=512, show_default=True,
              help="Steps collected per PPO update.")
@click.option("--batch-size", type=click.IntRange(min=2), default=128, show_default=True)
@click.option("--learning-rate", type=click.FloatRange(min=0, min_open=True), default=3e-4, show_default=True)
@click.option("--max-cargo-slots", type=click.IntRange(min=1), default=None,
              help="Adapter cargo slots (default: the scenario's maximum cargo per episode).")
def main(scenario, algo, timesteps, seed, output_dir, overwrite, n_steps, batch_size, learning_rate,
         max_cargo_slots):
    """Train a policy for the Gymnasium adapter and save it."""
    try:
        rl_example.algorithm_class(algo)
        import airlift.rl  # noqa: F401
    except ImportError as exc:
        raise click.ClickException("{}\nInstall the optional RL packages: see README.md, "
                                   "'Reinforcement learning'.".format(exc))
    if seed in rl_example.DEFAULT_EVAL_SEEDS:
        click.echo("Warning: --seed {} is one of evaluate_rl.py's default evaluation seeds.".format(seed), err=True)
    prepare_output_dir(output_dir, overwrite)
    options = {"max_cargo_slots": max_cargo_slots} if max_cargo_slots else {}
    record = train(scenario, algo, timesteps, seed, output_dir, n_steps=n_steps, batch_size=batch_size,
                   learning_rate=learning_rate, adapter_options=options)
    click.echo("trained {} on '{}' for {} steps: {} gradient steps, parameter change {:.4f}, {} training "
               "episodes, {:.1f} s".format(algo, scenario, record["timesteps_done"], record["gradient_steps"],
                                          record["parameter_change_l2"], record["training_episodes"],
                                          record["train_seconds"]))
    click.echo("saved {}; evaluate with: python evaluate_rl.py --model {}".format(
        os.path.join(output_dir, "model.zip"), os.path.join(output_dir, "model.zip")))


if __name__ == "__main__":
    sys.exit(main())
