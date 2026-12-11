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


def _tiny_world(planes=1, airports=5, cargo=3, soft=4, hard=8):
    """Static cargo, no disruptions, at most 300 steps. The defaults are ``tiny``."""
    return AirliftWorldGenerator(
        plane_types=[PlaneType(id=0, max_range=1.0, speed=0.05, max_weight=3)],
        airport_generator=RandomAirportGenerator(max_airports=airports, mapgen=PlainMapGenerator(), processing_time=2),
        route_generator=RouteByDistanceGenerator(route_ratio=2),
        cargo_generator=StaticCargoGenerator(cargo, soft_deadline_multiplier=soft, hard_deadline_multiplier=hard,
                                             max_stagger_steps=20, max_weight=2),
        airplane_generator=AirplaneGenerator(planes),
        max_cycles=300,
    )


# Small scenarios defined here (the others come from run_custom_scenario.py).
TINY_SCENARIOS = {
    # One plane, five airports, three cargo items; hard deadlines usually fall after step 300.
    "tiny": dict(),
    # A modest variation: two planes that share the cargo, six airports, five items and tighter deadlines,
    # so missed deliveries and two planes choosing the same item can happen.
    "tiny_2p": dict(planes=2, airports=6, cargo=5, soft=3, hard=6),
}


def make_airlift_env(scenario):
    """A new, un-reset ``AirliftEnv`` for ``scenario`` (see :func:`scenario_names`)."""
    if scenario in TINY_SCENARIOS:
        return AirliftEnv(world_generator=_tiny_world(**TINY_SCENARIOS[scenario]))
    from run_custom_scenario import make_env
    return make_env(scenario)


def scenario_names():
    from run_custom_scenario import SCENARIOS
    return tuple(TINY_SCENARIOS) + tuple(sorted(SCENARIOS))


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
    late = sum(1 for c in env.cargo if env.cargo_delivered(c) and c.delivery_time > c.soft_deadline)
    return {"cargo_total": len(env.cargo), "delivered": delivered, "missed": missed,
            "pending": len(env.cargo) - delivered - missed,
            "delivered_late": late, "delivered_on_time": delivered - late,
            "score": metrics.score, "total_cost": metrics.total_cost}


def run_policy_episode(model, gym_env, seed, masked, sampling_seed=None):
    """Run one episode with ``model.predict``; return its summary.

    Actions are the most likely value of each component (``deterministic=True``) unless ``sampling_seed`` is given:
    then they are sampled from the policy, with PyTorch's generator seeded with ``sampling_seed`` and the scenario
    seed so that the episode is repeatable. A factored policy's per-component most likely values need not be a
    likely joint action (for example "keep" can be the most likely value at every decision even when the policy
    issues orders often), so both are worth reporting.

    ``gym_env`` is the adapter, possibly wrapped (e.g. by ``rl_methods.PotentialShaping``). ``return`` is always the
    adapter's raw reward; ``shaped_return`` is added when the wrapper reports shaping rewards."""
    adapter = gym_env.unwrapped
    deterministic = sampling_seed is None
    if not deterministic:
        import torch
        torch.manual_seed(sampling_seed * 1_000_003 + seed)
    obs, info = gym_env.reset(seed=seed)
    total_reward, shaped, steps, invalid = 0.0, 0.0, 0, 0
    has_shaping = False
    while True:
        if masked:
            action, _ = model.predict(obs, deterministic=deterministic, action_masks=adapter.action_masks())
        else:
            action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = gym_env.step(action)
        total_reward += info.get("raw_reward", reward)
        if "shaping_reward" in info:
            has_shaping = True
            shaped += info["raw_reward"] + info["shaping_reward"]
        steps += 1
        invalid += sum(info["invalid_action_parts"].values())
        if terminated or truncated:
            break
    summary = {"seed": seed, "return": total_reward, "steps": steps, "end_reason": info["end_reason"],
               "invalid_action_parts": invalid, "actions": "most likely" if deterministic else
               "sampled (sampling seed {})".format(sampling_seed)}
    if has_shaping:
        summary["shaped_return"] = shaped
    summary.update(episode_outcome(adapter.airlift_env))
    return summary


BASELINES = ("random", "shortest_path", "deadline_aware")


def make_baseline(name):
    from airlift.solutions.baselines import RandomAgent, ShortestPath
    from airlift.solutions.deadline_aware import DeadlineAware
    classes = {"random": RandomAgent, "shortest_path": ShortestPath, "deadline_aware": DeadlineAware}
    if name not in classes:
        raise ValueError("Unknown baseline {!r}; choose from {}".format(name, ", ".join(BASELINES)))
    return classes[name]()


def run_baseline_episode(scenario, name, seed, solution_seed=0):
    """One episode of a built-in planner through the native interface (the loop of ``airlift.runner.run_episode``),
    also summing the adapter's reward (shared cargo penalty once plus every plane's movement cost) as ``return``."""
    env = make_airlift_env(scenario)
    solution = make_baseline(name)
    obs = env.reset(seed=seed)
    solution.reset(obs, env.observation_spaces, env.action_spaces, solution_seed)
    total, steps, infos = 0.0, 0, None
    while True:
        actions = solution.policies(env.observe(), env.dones, infos=infos)
        _, _, dones, infos = env.step(actions)
        components = env.reward_components
        total -= components["cargo_penalty"] + sum(components["movement_penalty"].values())
        steps += 1
        if all(dones.values()):
            break
    summary = {"seed": seed, "policy": name, "return": total, "steps": steps, "end_reason": env.episode_end_reason()}
    summary.update(episode_outcome(env))
    env.close()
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
