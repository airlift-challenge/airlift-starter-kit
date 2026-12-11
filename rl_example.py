"""Shared pieces of the reinforcement-learning example (``train_rl.py`` and ``evaluate_rl.py``).

The example trains one *centralised* policy that orders every plane at once, through the simulator's
opt-in Gymnasium adapter ``airlift.rl.AirliftGymnasiumEnv`` (contract: ``docs/RL-INTERFACE.md`` in the
simulator). It is an example of the plumbing, not a competitive solution: see README.md,
"Reinforcement learning", for what the short default run does and does not show.

Importing this module needs only the simulator. Gymnasium, Stable-Baselines3 and PyTorch are imported
by the functions that use them, so the rest of the kit works without the optional RL packages.
"""
import json
import platform
import sys
from importlib import metadata

from check_setup import require_simulator

require_simulator()

from airlift.envs import PlaneType  # noqa: E402
from airlift.envs.airlift_env import AirliftEnv  # noqa: E402
from airlift.envs.generators.airplane_generators import AirplaneGenerator  # noqa: E402
from airlift.envs.generators.airport_generators import RandomAirportGenerator  # noqa: E402
from airlift.envs.generators.cargo_generators import StaticCargoGenerator  # noqa: E402
from airlift.envs.generators.map_generators import PlainMapGenerator  # noqa: E402
from airlift.envs.generators.route_generators import RouteByDistanceGenerator  # noqa: E402
from airlift.envs.generators.world_generators import AirliftWorldGenerator  # noqa: E402

ALGORITHMS = ("ppo", "maskable_ppo")

# Evaluation seeds. They are disjoint from the simulator benchmark's development (1001-1010, 5001-5010)
# and held-out (7001-7010, 9001-9010) seeds, and training never resets with them (training resets once
# with --seed and then continues the simulator's random stream).
DEFAULT_EVAL_SEEDS = tuple(range(900_001, 900_006))


def _tiny_world():
    """One plane, five airports, three static cargo items, no disruptions, at most 300 steps."""
    return AirliftWorldGenerator(
        plane_types=[PlaneType(id=0, max_range=1.0, speed=0.05, max_weight=3)],
        airport_generator=RandomAirportGenerator(max_airports=5, mapgen=PlainMapGenerator(), processing_time=2),
        route_generator=RouteByDistanceGenerator(route_ratio=2),
        cargo_generator=StaticCargoGenerator(3, soft_deadline_multiplier=4, hard_deadline_multiplier=8,
                                             max_stagger_steps=20, max_weight=2),
        airplane_generator=AirplaneGenerator(1),
        max_cycles=300,
    )


def make_airlift_env(scenario):
    """A new, un-reset ``AirliftEnv``. ``tiny`` is defined here; the others come from run_custom_scenario.py."""
    if scenario == "tiny":
        return AirliftEnv(world_generator=_tiny_world())
    from run_custom_scenario import make_env
    return make_env(scenario)


def scenario_names():
    from run_custom_scenario import SCENARIOS
    return ("tiny",) + tuple(sorted(SCENARIOS))


def make_gym_env(scenario, adapter_options=None):
    """The Gymnasium adapter around a new environment for ``scenario``."""
    from airlift.rl import AirliftGymnasiumEnv
    return AirliftGymnasiumEnv(make_airlift_env(scenario), **(adapter_options or {}))


def algorithm_class(name):
    if name == "ppo":
        from stable_baselines3 import PPO
        return PPO
    if name == "maskable_ppo":
        from sb3_contrib import MaskablePPO
        return MaskablePPO
    raise ValueError("Unknown algorithm {!r}; choose from {}".format(name, ", ".join(ALGORITHMS)))


def versions():
    result = {"python": sys.version.split()[0], "platform": platform.platform()}
    for dist in ("airlift-challenge", "gymnasium", "stable-baselines3", "sb3-contrib", "torch", "numpy"):
        try:
            result[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            result[dist] = None
    return result


def episode_outcome(env):
    """Cargo outcome of the finished (or stopped) episode of an ``AirliftEnv``."""
    delivered = sum(1 for c in env.cargo if env.cargo_delivered(c))
    missed = sum(1 for c in env.cargo if env.cargo_missed(c))
    metrics = env.metrics
    return {"cargo_total": len(env.cargo), "delivered": delivered, "missed": missed,
            "pending": len(env.cargo) - delivered - missed,
            "delivered_late": sum(1 for c in env.cargo if env.cargo_delivered(c)
                                  and c.delivery_time > c.soft_deadline),
            "score": metrics.score, "total_cost": metrics.total_cost}


def run_policy_episode(model, gym_env, seed, masked):
    """Run one episode with ``model.predict(deterministic=True)``; return its summary."""
    obs, info = gym_env.reset(seed=seed)
    total_reward, steps, invalid = 0.0, 0, 0
    while True:
        if masked:
            action, _ = model.predict(obs, deterministic=True, action_masks=gym_env.action_masks())
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = gym_env.step(action)
        total_reward += reward
        steps += 1
        invalid += sum(info["invalid_action_parts"].values())
        if terminated or truncated:
            break
    summary = {"seed": seed, "return": total_reward, "steps": steps, "end_reason": info["end_reason"],
               "invalid_action_parts": invalid}
    summary.update(episode_outcome(gym_env.airlift_env))
    return summary


def run_reference_episode(scenario, seed):
    """DeadlineAware on the same scenario seed, for context (not a target to tune against)."""
    from airlift.runner import run_episode
    from airlift.solutions.deadline_aware import DeadlineAware
    env = make_airlift_env(scenario)
    result = run_episode(env, DeadlineAware(), env_seed=seed, solution_seed=0)
    summary = {"seed": seed, "steps": result["steps"], "end_reason": result["status"]}
    summary.update(episode_outcome(env))
    return summary


def write_json_new(path, data, overwrite=False):
    """Write JSON, refusing to replace an existing file unless ``overwrite``."""
    with open(path, "w" if overwrite else "x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
