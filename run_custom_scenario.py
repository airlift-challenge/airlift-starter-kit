"""Run MySolution on a scenario defined in Python, without scenario files.

    python run_custom_scenario.py                       # headless, prints a summary
    python run_custom_scenario.py --output result.json  # also write the JSON result
    python run_custom_scenario.py --render              # watch it in a window
    python run_custom_scenario.py --scenario historical # the original starter-kit scenario

The episode is driven by the simulator's ``airlift.runner.run_episode``; its JSON
result (``status``, ``cargo``, ``metrics``, ``scenario``, ``seeds``, ``versions``,
``timing``) is reproducible for fixed seeds and package versions, except for the
wall-clock ``timing`` section.

Status values: ``completed`` (all cargo delivered or missed and no more cargo will
appear), ``truncated`` (the scenario's ``max_cycles`` ran out first), ``step_limit``
(``--max-steps`` ran out first; metrics are partial), ``window_closed`` and
``interrupted``.

Edit :func:`make_env` (or add an entry to ``SCENARIOS``) to try other scenarios.
"""
import contextlib
import json
import os
import sys

import click

from check_setup import require_simulator

require_simulator()

from airlift.envs import PlaneType  # noqa: E402
from airlift.envs.airlift_env import AirliftEnv  # noqa: E402
from airlift.envs.events.event_interval_generator import EventIntervalGenerator  # noqa: E402
from airlift.envs.generators.airplane_generators import AirplaneGenerator  # noqa: E402
from airlift.envs.generators.airport_generators import RandomAirportGenerator  # noqa: E402
from airlift.envs.generators.cargo_generators import DynamicCargoGenerator  # noqa: E402
from airlift.envs.generators.map_generators import PlainMapGenerator  # noqa: E402
from airlift.envs.generators.route_generators import RouteByDistanceGenerator  # noqa: E402
from airlift.envs.generators.world_generators import AirliftWorldGenerator  # noqa: E402
from airlift.runner import COMPLETED, INTERRUPTED, run_episode  # noqa: E402

# Seeds of the original starter-kit example.
DEFAULT_ENV_SEED = 100
DEFAULT_SOLUTION_SEED = 200

EXIT_INCOMPLETE = 3
EXIT_INTERRUPTED = 130


def _make_world(max_cycles, num_initial_cargo, max_dynamic_cargo, max_stagger_steps):
    """Two planes, eight airports on a plain map, light route disruptions, dynamic cargo.

    The episode has ``num_initial_cargo`` cargo items at the start plus at most
    ``max_dynamic_cargo`` created during the episode (about one per 100 steps), so
    ``result["cargo"]["total"]`` is at most their sum. No new cargo appears after 90%
    of ``max_cycles``.
    """
    return AirliftWorldGenerator(
        plane_types=[PlaneType(id=0, max_range=1.0, speed=0.05, max_weight=5)],
        airport_generator=RandomAirportGenerator(
            max_airports=8,
            make_drop_off_area=True,
            make_pick_up_area=True,
            num_drop_off_airports=2,
            num_pick_up_airports=2,
            mapgen=PlainMapGenerator(),  # fast to generate; keeps the essential elements
        ),
        route_generator=RouteByDistanceGenerator(
            route_ratio=2,
            poisson_lambda=1 / 2,
            malfunction_generator=EventIntervalGenerator(min_duration=10, max_duration=30),
        ),
        cargo_generator=DynamicCargoGenerator(
            num_initial_tasks=num_initial_cargo,
            max_cargo_to_create=max_dynamic_cargo,
            cargo_creation_rate=1 / 100,
            max_weight=3,
            max_stagger_steps=max_stagger_steps,
            soft_deadline_multiplier=10,
            hard_deadline_multiplier=20,
        ),
        airplane_generator=AirplaneGenerator(num_of_agents=2),
        max_cycles=max_cycles,
    )


SCENARIOS = {
    # Default: small enough to finish in well under a second.
    "small": dict(max_cycles=1500, num_initial_cargo=8, max_dynamic_cargo=4, max_stagger_steps=100),
    # The dynamic scenario the original starter kit ran (same generator parameters):
    # 40 initial + up to 10 dynamic cargo for two planes over at most 5000 steps.
    "historical": dict(max_cycles=5000, num_initial_cargo=40, max_dynamic_cargo=10, max_stagger_steps=2500),
}
DEFAULT_SCENARIO = "small"


def make_env(scenario=DEFAULT_SCENARIO):
    """Return a new, un-reset ``AirliftEnv`` for one of ``SCENARIOS``."""
    if scenario not in SCENARIOS:
        raise ValueError("Unknown scenario {!r}; choose from {}".format(scenario, ", ".join(sorted(SCENARIOS))))
    return AirliftEnv(world_generator=_make_world(**SCENARIOS[scenario]))


def run(scenario=DEFAULT_SCENARIO, env_seed=DEFAULT_ENV_SEED, solution_seed=DEFAULT_SOLUTION_SEED,
        max_steps=None, render=False, frame_pause_time=0.0, solution=None):
    """Run one episode and return the ``run_episode`` result with a ``starter_kit`` section added."""
    if solution is None:
        from solution.mysolution import MySolution
        solution = MySolution()
    env = make_env(scenario)
    try:
        result = run_episode(env, solution, env_seed=env_seed, solution_seed=solution_seed,
                             max_steps=max_steps, render=render, frame_pause_time=frame_pause_time)
    finally:
        env.close()
    result["starter_kit"] = {"script": "run_custom_scenario", "scenario": scenario,
                             "scenario_parameters": dict(SCENARIOS[scenario])}
    return result


def summary_line(result):
    cargo = result["cargo"]
    return ("status={} steps={} delivered={}/{} (on time {}) missed={} pending={} "
            "lateness={} cost={:.1f} score={:.4f}").format(
        result["status"], result["steps"], cargo["delivered"], cargo["total"], cargo["delivered_on_time"],
        cargo["missed"], cargo["pending"], result["metrics"]["total_lateness"], result["metrics"]["total_cost"],
        result["metrics"]["score"])


def check_display():
    """Fail early, with a usable message, when no window can be opened."""
    try:
        import pyglet.window  # noqa: F401
        try:
            from pyglet.display import get_display  # pyglet 2
        except ImportError:
            from pyglet.canvas import get_display  # pyglet 1.5
        get_display()
    except Exception as exc:
        raise click.ClickException("Cannot open a window for --render ({}: {}). Run without --render."
                                   .format(type(exc).__name__, exc))


def write_json(result, output, overwrite):
    text = json.dumps(result, indent=2, sort_keys=True)
    if output == "-":
        click.echo(text)
        return
    mode = "w" if overwrite else "x"
    try:
        with open(output, mode, encoding="utf-8") as f:
            f.write(text + "\n")
    except FileExistsError:
        raise click.UsageError("{} already exists; choose another path or pass --overwrite".format(output))
    except OSError as exc:
        raise click.ClickException("Cannot write result to {}: {}".format(output, exc)) from exc


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--scenario", type=click.Choice(sorted(SCENARIOS)), default=DEFAULT_SCENARIO, show_default=True,
              help="Scenario definition to run (see SCENARIOS in this file).")
@click.option("--env-seed", type=int, default=DEFAULT_ENV_SEED, show_default=True,
              help="Seed for the scenario (airports, routes, cargo, disruptions).")
@click.option("--solution-seed", type=int, default=DEFAULT_SOLUTION_SEED, show_default=True,
              help="Seed passed to MySolution.reset().")
@click.option("--max-steps", type=click.IntRange(min=0), default=None,
              help="Stop after this many steps (status 'step_limit'). Default: run until the episode ends, "
                   "at most the scenario's max_cycles.")
@click.option("--render", is_flag=True, default=False, help="Draw the episode in a window (needs a display).")
@click.option("--frame-pause-time", type=click.FloatRange(min=0), default=0.0, show_default=True,
              help="Seconds to pause after each rendered frame, e.g. 0.05 to slow it down.")
@click.option("--output", type=click.Path(dir_okay=False, allow_dash=True), default=None,
              help="Write the JSON result to this file ('-' for stdout). Existing files are not replaced "
                   "unless --overwrite is given.")
@click.option("--overwrite", is_flag=True, default=False, help="Allow --output to replace an existing file.")
@click.option("--require-complete", is_flag=True, default=False,
              help="Exit with code {} unless the status is 'completed'.".format(EXIT_INCOMPLETE))
def main(scenario, env_seed, solution_seed, max_steps, render, frame_pause_time, output, overwrite,
         require_complete):
    """Run MySolution on a scenario built in Python and report how the episode ended."""
    if output not in (None, "-") and not overwrite:
        if os.path.exists(output):
            raise click.UsageError("{} already exists; choose another path or pass --overwrite".format(output))
    if render:
        check_display()

    # Keep stdout clean for '--output -': simulation messages go to stderr.
    with contextlib.redirect_stdout(sys.stderr):
        result = run(scenario, env_seed=env_seed, solution_seed=solution_seed, max_steps=max_steps,
                     render=render, frame_pause_time=frame_pause_time)

    if output is not None:
        write_json(result, output, overwrite)
    click.echo(summary_line(result), err=(output == "-"))

    if result["status"] == INTERRUPTED:
        sys.exit(EXIT_INTERRUPTED)
    if require_complete and result["status"] != COMPLETED:
        sys.exit(EXIT_INCOMPLETE)


if __name__ == "__main__":
    main()
