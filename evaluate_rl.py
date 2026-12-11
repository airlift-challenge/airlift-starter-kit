"""Evaluate a policy saved by ``train_rl.py`` on fixed scenario seeds that training did not use.

    python evaluate_rl.py --model results/rl/tiny-ppo-0/model.zip
    python evaluate_rl.py --model results/rl/tiny-ppo-0/model.zip --seeds 900001-900010 --output eval.json
    python evaluate_rl.py --model ... --reference     # also run DeadlineAware on the same seeds, for context

The scenario, algorithm and adapter options are read from ``training.json`` next to the model, so the
observation and action spaces match the ones the policy was trained with. Actions are chosen
deterministically (``model.predict(deterministic=True)``). A handful of episodes says little about policy
quality; the per-episode results are printed so that the spread is visible.
"""
import json
import os
import sys

import click

import rl_example


def parse_seeds(text):
    """``"900001-900005"`` or ``"1,5,9"`` -> list of ints."""
    seeds = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            first, last = (int(x) for x in part.split("-", 1))
            if last < first:
                raise ValueError("empty seed range {}".format(part))
            seeds.extend(range(first, last + 1))
        elif part:
            seeds.append(int(part))
    if not seeds or any(s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct non-negative integers")
    return seeds


def evaluate(model_path, seeds, reference=False):
    record_path = os.path.join(os.path.dirname(os.path.abspath(model_path)), "training.json")
    with open(record_path, encoding="utf-8") as f:
        training = json.load(f)
    algo = training["algo"]
    model = rl_example.algorithm_class(algo).load(model_path, device="cpu")
    gym_env = rl_example.make_gym_env(training["scenario"], training.get("adapter_options"))
    episodes = [rl_example.run_policy_episode(model, gym_env, seed, masked=(algo == "maskable_ppo"))
                for seed in seeds]
    result = {"model": os.path.abspath(model_path), "scenario": training["scenario"], "algo": algo,
              "training_seed": training["seed"], "training_timesteps": training["timesteps_done"],
              "seeds": list(seeds), "episodes": episodes, "versions": rl_example.versions()}
    if reference:
        result["reference_deadline_aware"] = [rl_example.run_reference_episode(training["scenario"], seed)
                                               for seed in seeds]
    return result


def _line(name, episode):
    return "{:<14} seed={} end={} steps={} delivered={}/{} missed={} score={:.3f}".format(
        name, episode["seed"], episode["end_reason"], episode["steps"], episode["delivered"],
        episode["cargo_total"], episode["missed"], episode["score"])


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--model", "model_path", type=click.Path(exists=True, dir_okay=False), required=True,
              help="model.zip written by train_rl.py (training.json must be next to it).")
@click.option("--seeds", default="{}-{}".format(rl_example.DEFAULT_EVAL_SEEDS[0], rl_example.DEFAULT_EVAL_SEEDS[-1]),
              show_default=True, help="Scenario seeds: a range 'a-b' and/or a comma-separated list.")
@click.option("--reference", is_flag=True, default=False,
              help="Also run DeadlineAware on the same seeds, for context.")
@click.option("--output", type=click.Path(dir_okay=False), default=None,
              help="Write the JSON result here. Existing files are not replaced unless --overwrite.")
@click.option("--overwrite", is_flag=True, default=False)
def main(model_path, seeds, reference, output, overwrite):
    """Evaluate a saved policy on fixed seeds."""
    try:
        seed_list = parse_seeds(seeds)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--seeds")
    if output is not None and os.path.exists(output) and not overwrite:
        raise click.UsageError("{} already exists; choose another path or pass --overwrite".format(output))
    try:
        result = evaluate(model_path, seed_list, reference=reference)
    except ImportError as exc:
        raise click.ClickException("{}\nInstall the optional RL packages: see README.md, "
                                   "'Reinforcement learning'.".format(exc))
    except FileNotFoundError as exc:
        raise click.ClickException("{} (was the model written by train_rl.py?)".format(exc))
    for episode in result["episodes"]:
        click.echo(_line("policy", episode))
    for episode in result.get("reference_deadline_aware", []):
        click.echo(_line("DeadlineAware", episode))
    if output is not None:
        rl_example.write_json_new(output, result, overwrite=overwrite)


if __name__ == "__main__":
    sys.exit(main())
