"""Train a centralised policy with Stable-Baselines3 through the simulator's Gymnasium adapter.

    python train_rl.py --output-dir results/rl/tiny-ppo-0              # PPO, 20,000 steps on 'tiny'
    python train_rl.py --algo maskable_ppo --output-dir results/rl/m0  # PPO that samples only legal values
    python train_rl.py --timesteps 2048 --n-steps 256 --output-dir results/rl/smoke   # a quick smoke run

    # The three configurations compared in README.md, "Learning methods":
    python train_rl.py --preset masked-ppo --timesteps 100000 --output-dir results/rl/mppo-s0
    python train_rl.py --preset masked-ppo-shaped --timesteps 100000 --output-dir results/rl/shaped-s0
    python train_rl.py --preset bc-masked-ppo --timesteps 100000 --output-dir results/rl/bc-s0

Needs the optional RL packages (README.md, "Reinforcement learning"). Writes into ``--output-dir``:
``model.zip`` (the trained policy), ``training.json`` (settings, versions, training statistics) and
``monitor.csv`` (one row per training episode); with a teacher also ``demonstrations.npz`` and ``model_bc.zip``
(the policy after behaviour cloning, before PPO). The directory must not exist yet unless ``--overwrite``.

Without ``--preset`` or the learning options below, training is exactly the original example. Evaluate on
separate seeds with ``evaluate_rl.py``; do not tune against the simulator's held-out benchmark seeds.
"""
import os
import sys
import time

import click

import rl_example

MAX_TIMESTEPS = 5_000_000

# Output files train_rl.py may replace with --overwrite.
TRAINING_FILES = {"model.zip", "model_bc.zip", "training.json", "monitor.csv", "demonstrations.npz"}

# The original example (no preset).
VANILLA = {"algo": "ppo", "n_steps": 512, "batch_size": 128, "learning_rate": 3e-4, "n_epochs": 10,
           "gamma": 0.99, "ent_coef": 0.0, "net_arch": None, "shaping": "none", "shaping_weight": 1.0,
           "time_limit_as_terminal": False, "teacher": None, "demo_episodes": 200, "bc_epochs": 30,
           "bc_aux_weight": 0.0, "bc_aux_decay": 0.95, "seeded_resets": False}

_MASKED = dict(VANILLA, algo="maskable_ppo", n_steps=2048, batch_size=256, gamma=0.995, ent_coef=0.01,
               net_arch=[128, 128], time_limit_as_terminal=True, seeded_resets=True)
PRESETS = {
    # MaskablePPO with a per-step discount suited to 300-step episodes and the step limit treated as terminal.
    "masked-ppo": _MASKED,
    # The same plus potential-based shaping by estimated remaining delivery time (rl_methods.CargoProgressPotential).
    "masked-ppo-shaped": dict(_MASKED, shaping="cargo-progress"),
    # The same as masked-ppo, warm-started by behaviour cloning DeadlineAware, with a decaying imitation term.
    "bc-masked-ppo": dict(_MASKED, teacher="deadline_aware", bc_aux_weight=1.0),
}

# Training episode i of training seed s resets with TRAIN_SEED_BASE + s * SEED_STRIDE + i, demonstration
# episodes with DEMO_SEED_BASE + ... (presets only). These ranges are disjoint from every evaluation range in
# README.md and from the simulator benchmark's seeds.
TRAIN_SEED_BASE = 10_000_000
DEMO_SEED_BASE = 20_000_000
SEED_STRIDE = 100_000


def prepare_output_dir(output_dir, overwrite=False):
    """Reserve an output directory; replacement may touch only known training files."""
    from pathlib import Path
    path = Path(output_dir)
    if path.exists():
        if not overwrite:
            raise click.UsageError("{} already exists; choose a new --output-dir or pass --overwrite".format(path))
        if path.is_symlink() or not path.is_dir():
            raise click.UsageError("--output-dir must be a real directory")
        entries = list(path.iterdir())
        if any(p.name not in TRAINING_FILES or p.is_symlink() or not p.is_file() for p in entries):
            raise click.UsageError("Refusing to overwrite a directory containing unrelated files or links; choose a new --output-dir")
        for entry in entries:
            entry.unlink()
    else:
        path.mkdir(parents=True)


def resolve_config(preset=None, **overrides):
    """Settings from the preset (or the original example) with explicitly given options on top."""
    if preset is not None and preset not in PRESETS:
        raise ValueError("Unknown preset {!r}; choose from {}".format(preset, ", ".join(PRESETS)))
    config = dict(PRESETS[preset] if preset else VANILLA)
    for key, value in overrides.items():
        if key not in config:
            raise ValueError("Unknown setting {!r}".format(key))
        if value is not None:
            config[key] = value
    if config["teacher"] is not None and config["algo"] != "maskable_ppo":
        raise ValueError("behaviour cloning (--teacher) needs --algo maskable_ppo")
    if config["shaping"] != "none":
        if overrides.get("time_limit_as_terminal") is False:
            raise ValueError("reward shaping requires --time-limit-as-terminal; bootstrapping at the "
                             "time limit is incompatible with this finite-horizon potential")
        config["time_limit_as_terminal"] = True
    return config


def _parameters(model):
    import torch
    return torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach().clone()


def _learning_env(scenario, config, adapter_options, seed_base):
    import rl_methods
    gym_env = rl_example.make_gym_env(scenario, adapter_options)
    if not (config["shaping"] != "none" or config["time_limit_as_terminal"] or config["seeded_resets"]):
        return gym_env  # the original example: the adapter as is
    return rl_methods.wrap_for_learning(gym_env, gamma=config["gamma"], shaping=config["shaping"],
                                        shaping_weight=config["shaping_weight"],
                                        time_limit_as_terminal=config["time_limit_as_terminal"],
                                        reset_seed_base=seed_base)


def train(scenario, algo, timesteps, seed, output_dir, n_steps=None, batch_size=None, learning_rate=None,
          adapter_options=None, preset=None, **settings):
    """Train and save a policy; return the training record (also written to ``training.json``).

    Settings left as ``None`` come from ``preset`` (or the original example without one)."""
    from stable_baselines3.common.monitor import Monitor
    from airlift.rl import OBSERVATION_VERSION
    import rl_methods

    config = resolve_config(preset, algo=algo, n_steps=n_steps, batch_size=batch_size,
                            learning_rate=learning_rate, **settings)
    algo = config["algo"]
    if config["seeded_resets"] and not 0 <= seed < 100:
        raise ValueError("with seeded training resets, seed must be in 0..99 (seed ranges are {:,} apart)".format(SEED_STRIDE))
    algo_class = rl_example.algorithm_class(algo)
    train_base = TRAIN_SEED_BASE + seed * SEED_STRIDE if config["seeded_resets"] else None
    wrapped = config["shaping"] != "none" or config["time_limit_as_terminal"] or config["seeded_resets"]
    # Given a directory, Monitor writes <dir>/monitor.csv. "r" is the reward the learner sees (shaped if shaping).
    env = Monitor(_learning_env(scenario, config, adapter_options, train_base), filename=output_dir,
                  info_keywords=rl_methods.EpisodeOutcome.KEYS if wrapped else ())
    if algo == "maskable_ppo":
        from sb3_contrib.common.wrappers import ActionMasker
        env = ActionMasker(env, lambda e: e.unwrapped.action_masks())
    kwargs = {}
    if config["net_arch"] is not None:
        kwargs["policy_kwargs"] = {"net_arch": {"pi": list(config["net_arch"]), "vf": list(config["net_arch"])}}
    model = algo_class("MultiInputPolicy", env, seed=seed, n_steps=config["n_steps"], batch_size=config["batch_size"],
                       learning_rate=config["learning_rate"], n_epochs=config["n_epochs"], gamma=config["gamma"],
                       ent_coef=config["ent_coef"], device="cpu", verbose=0, **kwargs)
    if train_base is not None:
        # SB3 queues seed=seed for its first reset. Override only that environment
        # seed, retaining the network's seed and the wrapper's episode counter.
        model.get_env().seed(train_base)
    record = {"scenario": scenario, "algo": algo, "seed": seed, "preset": preset, "config": config,
              "timesteps_requested": timesteps, "adapter_options": dict(adapter_options or {}),
              "observation_version": OBSERVATION_VERSION,
              "training_reset_seeds": None if train_base is None else
              "{} + episode index".format(train_base)}

    callback = None
    started = time.perf_counter()
    if config["teacher"] is not None:
        demo_base = DEMO_SEED_BASE + seed * SEED_STRIDE
        demos = rl_methods.collect_demonstrations(
            lambda: rl_methods.wrap_for_learning(
                rl_example.make_gym_env(scenario, adapter_options), gamma=config["gamma"], shaping=config["shaping"],
                shaping_weight=config["shaping_weight"], time_limit_as_terminal=config["time_limit_as_terminal"],
                reset_seed_base=demo_base),
            config["teacher"], config["demo_episodes"], config["gamma"])
        rl_methods.save_demonstrations(os.path.join(output_dir, "demonstrations.npz"), demos)
        before_bc = rl_methods.demonstration_log_likelihood(model.policy, demos)
        history = rl_methods.behaviour_clone(model, demos, config["bc_epochs"], seed=seed)
        model.save(os.path.join(output_dir, "model_bc.zip"))
        record["demonstrations"] = {
            "teacher": config["teacher"], "episodes": config["demo_episodes"], "env_steps": int(len(demos["actions"])),
            "decision_steps": int(demos["decision"].sum()), "reset_seeds": "{} + episode index".format(demo_base),
            "teacher_outcomes": demos["outcomes"],
            "log_likelihood_before_bc": before_bc,
            "log_likelihood_after_bc": rl_methods.demonstration_log_likelihood(model.policy, demos),
            "bc_history": history,
            "note": "Environment steps used for demonstrations are not counted in timesteps_done."}
        if config["bc_aux_weight"] > 0:
            callback = rl_methods.make_demonstration_callback(demos, config["bc_aux_weight"], config["bc_aux_decay"],
                                                              learning_rate=config["learning_rate"], seed=seed)

    before = _parameters(model)
    learn_started = time.perf_counter()
    model.learn(total_timesteps=timesteps, callback=callback)
    seconds = time.perf_counter() - learn_started
    change = float((_parameters(model) - before).norm())
    model.save(os.path.join(output_dir, "model.zip"))

    returns = [float(r) for r in env.get_wrapper_attr("get_episode_rewards")()]
    record.update({
        "timesteps_done": int(model.num_timesteps),
        "hyperparameters": {"n_steps": config["n_steps"], "batch_size": config["batch_size"],
                            "learning_rate": config["learning_rate"], "n_epochs": model.n_epochs, "gamma": model.gamma,
                            "ent_coef": config["ent_coef"], "net_arch": config["net_arch"]},
        # SB3 counts optimisation epochs (n_epochs per rollout); each epoch takes one gradient step per minibatch.
        "optimisation_epochs": int(model._n_updates),
        "gradient_steps": int(model._n_updates) * -(-config["n_steps"] // config["batch_size"]),
        "parameter_change_l2": change,
        "training_episodes": len(returns),
        "training_episode_returns": returns,
        "training_episode_returns_are": "shaped (learner reward)" if config["shaping"] != "none" else "raw adapter reward",
        "train_seconds": seconds,
        "total_seconds": time.perf_counter() - started,
        "versions": rl_example.versions(),
        "note": "Training statistics only; evaluate with evaluate_rl.py on separate seeds.",
    })
    if callback is not None:
        record["demonstration_loss_updates"] = callback.history
    rl_example.write_json_new(os.path.join(output_dir, "training.json"), record, overwrite=True)
    env.close()
    return record


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--scenario", type=click.Choice(rl_example.scenario_names()), default="tiny", show_default=True)
@click.option("--preset", type=click.Choice(sorted(PRESETS)), default=None,
              help="A predefined learning configuration (README.md, 'Learning methods'); options given "
                   "explicitly override it.")
@click.option("--algo", type=click.Choice(rl_example.ALGORITHMS), default=None,
              help="ppo ignores the action masks (the adapter drops illegal parts); maskable_ppo (sb3-contrib) "
                   "samples only values the masks allow.  [default: ppo, or the preset's]")
@click.option("--timesteps", type=click.IntRange(1, MAX_TIMESTEPS), default=20_000, show_default=True,
              help="Simulator steps to train for (bounded at {:,}).".format(MAX_TIMESTEPS))
@click.option("--seed", type=click.IntRange(min=0), default=0, show_default=True,
              help="Seeds the network and PPO. Without a preset it also seeds the first training episode and later "
                   "episodes continue the simulator's random stream; with a preset (seed 0-99) training episode i uses "
                   "scenario seed {:,} + seed * {:,} + i.".format(TRAIN_SEED_BASE, SEED_STRIDE))
@click.option("--output-dir", type=click.Path(file_okay=False), required=True,
              help="New directory for the model, training.json and monitor.csv.")
@click.option("--overwrite", is_flag=True, default=False,
              help="Replace training artifacts only; refuses directories containing unrelated files or links.")
@click.option("--n-steps", type=click.IntRange(min=2), default=None, help="Steps collected per PPO update.  [default: 512]")
@click.option("--batch-size", type=click.IntRange(min=2), default=None, help="[default: 128]")
@click.option("--learning-rate", type=click.FloatRange(min=0, min_open=True), default=None, help="[default: 3e-4]")
@click.option("--gamma", type=click.FloatRange(0, 1, min_open=True), default=None, help="Discount per simulator step.  [default: 0.99]")
@click.option("--ent-coef", type=click.FloatRange(min=0), default=None, help="Entropy bonus.  [default: 0]")
@click.option("--shaping", type=click.Choice(("none", "cargo-progress")), default=None,
              help="Potential-based reward shaping for the learner (evaluation always uses the native reward).")
@click.option("--shaping-weight", type=click.FloatRange(min=0, min_open=True), default=None)
@click.option("--time-limit-as-terminal/--bootstrap-at-time-limit", default=None,
              help="Treat reaching max_cycles as the end of the task (no value bootstrapping).")
@click.option("--teacher", type=click.Choice(("deadline_aware",)), default=None,
              help="Warm-start by behaviour cloning this observation-only planner (maskable_ppo only).")
@click.option("--demo-episodes", type=click.IntRange(min=1), default=None)
@click.option("--bc-epochs", type=click.IntRange(min=1), default=None)
@click.option("--bc-aux-weight", type=click.FloatRange(min=0), default=None,
              help="Initial weight of the imitation term kept during PPO (0 = none).")
@click.option("--max-cargo-slots", type=click.IntRange(min=1), default=None,
              help="Adapter cargo slots (default: the scenario's maximum cargo per episode).")
def main(scenario, preset, algo, timesteps, seed, output_dir, overwrite, n_steps, batch_size, learning_rate, gamma,
         ent_coef, shaping, shaping_weight, time_limit_as_terminal, teacher, demo_episodes, bc_epochs, bc_aux_weight,
         max_cargo_slots):
    """Train a policy for the Gymnasium adapter and save it."""
    settings = dict(gamma=gamma, ent_coef=ent_coef, shaping=shaping, shaping_weight=shaping_weight,
                    time_limit_as_terminal=time_limit_as_terminal, teacher=teacher, demo_episodes=demo_episodes,
                    bc_epochs=bc_epochs, bc_aux_weight=bc_aux_weight)
    try:
        config = resolve_config(preset, algo=algo, n_steps=n_steps, batch_size=batch_size,
                                learning_rate=learning_rate, **settings)
        if config["seeded_resets"] and seed >= 100:
            raise ValueError("--seed must be 0-99 with --preset")
    except ValueError as exc:
        raise click.UsageError(str(exc))
    try:
        rl_example.algorithm_class(config["algo"])
        import airlift.rl  # noqa: F401
    except ImportError as exc:
        raise click.ClickException("{}\nInstall the optional RL packages: see README.md, "
                                   "'Reinforcement learning'.".format(exc))
    if seed in rl_example.DEFAULT_EVAL_SEEDS:
        click.echo("Warning: --seed {} is one of evaluate_rl.py's default evaluation seeds.".format(seed), err=True)
    prepare_output_dir(output_dir, overwrite)
    options = {"max_cargo_slots": max_cargo_slots} if max_cargo_slots else {}
    record = train(scenario, algo, timesteps, seed, output_dir, n_steps=n_steps, batch_size=batch_size,
                   learning_rate=learning_rate, adapter_options=options, preset=preset, **settings)
    click.echo("trained {} on '{}' for {} steps: {} gradient steps, parameter change {:.4f}, {} training "
               "episodes, {:.1f} s".format(record["algo"], scenario, record["timesteps_done"], record["gradient_steps"],
                                          record["parameter_change_l2"], record["training_episodes"],
                                          record["train_seconds"]))
    click.echo("saved {}; evaluate with: python evaluate_rl.py --model {}".format(
        os.path.join(output_dir, "model.zip"), os.path.join(output_dir, "model.zip")))


if __name__ == "__main__":
    sys.exit(main())
