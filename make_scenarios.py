"""Generate a small local scenario folder for ``eval_solution.py``.

    python make_scenarios.py                          # writes scenarios/generated
    python make_scenarios.py --output my_set --tests 2 --levels 3

This uses the simulator's ``airlift.evaluators.utils.generate_scenarios``, the same
function that produced the competition test sets. For every scenario it saves
``Test_<t>/Level_<l>.pkl``, runs ``RandomAgent`` and ``ShortestPath`` on it, and
records their scores and the environment seed in ``metadata.csv``. The folder
evaluator needs those reference scores to compute normalised scores.

As in the competition, a scenario in which ``RandomAgent`` scores as well as
``ShortestPath`` is dropped by the historical competition filter (only equal
reference scores make normalisation undefined), so a folder
can contain fewer scenarios than requested. That selection depends on policy
results; keep it in mind before comparing policies on such a folder.

The scenarios use ``make_env`` from ``run_custom_scenario.py``; edit that to change them.
Scenario files are Python pickles: only load files you created or trust.
"""
import pathlib
import sys

import click

from check_setup import require_simulator

require_simulator()

from airlift.evaluators.utils import ScenarioInfo, generate_scenarios  # noqa: E402

from run_custom_scenario import DEFAULT_SCENARIO, SCENARIOS, make_env  # noqa: E402

DEFAULT_OUTPUT = "scenarios/generated"
DEFAULT_BASE_ENV_SEED = 44
DEFAULT_BASE_SOLUTION_SEED = 33


def make_scenarios(output, tests=1, levels=2, scenario=DEFAULT_SCENARIO,
                   base_env_seed=DEFAULT_BASE_ENV_SEED, base_solution_seed=DEFAULT_BASE_SOLUTION_SEED):
    """Write ``tests * levels`` scenarios to ``output`` and return the number kept in ``metadata.csv``."""
    output = pathlib.Path(output)
    infos = [ScenarioInfo(testnum=t, levelnum=l, env=make_env(scenario))
             for t in range(tests) for l in range(levels)]
    generate_scenarios(output, infos, multiprocess=False,
                       base_env_seed=base_env_seed, base_solution_seed=base_solution_seed)
    with open(output / "metadata.csv", encoding="utf-8") as f:
        return max(sum(1 for line in f if line.strip()) - 1, 0)


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--output", type=click.Path(file_okay=False), default=DEFAULT_OUTPUT, show_default=True,
              help="Folder to create. It must not exist yet or be empty.")
@click.option("--scenario", type=click.Choice(sorted(SCENARIOS)), default=DEFAULT_SCENARIO, show_default=True,
              help="Scenario definition from run_custom_scenario.py.")
@click.option("--tests", type=click.IntRange(min=1), default=1, show_default=True,
              help="Number of Test_<n> folders. The evaluator stops after a test whose missed-delivery "
                   "rate exceeds 30%.")
@click.option("--levels", type=click.IntRange(min=1), default=2, show_default=True,
              help="Scenarios (Level_<n>.pkl) per test.")
@click.option("--base-env-seed", type=int, default=DEFAULT_BASE_ENV_SEED, show_default=True,
              help="Scenario i (in order) is evaluated with environment seed base + i.")
@click.option("--base-solution-seed", type=int, default=DEFAULT_BASE_SOLUTION_SEED, show_default=True,
              help="Seed base for the reference RandomAgent/ShortestPath runs.")
def main(output, scenario, tests, levels, base_env_seed, base_solution_seed):
    """Generate scenario files and metadata.csv for eval_solution.py."""
    path = pathlib.Path(output)
    if path.exists() and any(path.iterdir()):
        raise click.UsageError("{} is not empty; choose a new folder".format(path))
    kept = make_scenarios(path, tests=tests, levels=levels, scenario=scenario,
                          base_env_seed=base_env_seed, base_solution_seed=base_solution_seed)
    click.echo("{} of {} scenarios written to {} (see metadata.csv)".format(kept, tests * levels, path))
    if kept == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
