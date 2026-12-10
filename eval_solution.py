"""Evaluate MySolution on saved scenarios.

    python make_scenarios.py      # once: writes scenarios/generated
    python eval_solution.py       # evaluates the folder scenarios/generated
    python eval_solution.py --scenarios scenarios/generated/Test_0/Level_0.pkl   # one scenario

Results go to ``--output-dir`` (default ``results``). Existing result files are never
replaced unless ``--overwrite`` is given.

Folder evaluation
-----------------
Uses the simulator's ``LocalEvaluationService``, the local version of the competition
evaluator. The folder must contain ``metadata.csv`` (as written by
``make_scenarios.py``, i.e. by ``airlift.evaluators.utils.generate_scenarios``): each row names a
scenario file, its environment seed and the RandomAgent/ShortestPath reference
scores. Scenario ``i`` (in metadata order) is run with environment seed from the
metadata and solution seed ``--solution-seed + i``. The evaluator writes
``breakdown_results.csv`` (one row per episode), ``results_summary_-1.csv`` and
``scores.txt``. It stops early when, in one ``Test_<n>`` folder, the average share of
missed deliveries exceeds 30%.

Single-scenario evaluation
--------------------------
Runs the file with ``airlift.runner.run_episode``. If the file is listed in a
``metadata.csv`` next to its ``Test_<n>`` folder, the episode uses exactly the seeds
the folder evaluation would use, so the score matches that episode's row in
``breakdown_results.csv``. Otherwise pass ``--env-seed``. Writes
``<name>_result.json`` (status, cargo, metrics, seeds, versions, timing) and
``<name>_envinfo.csv``; ``--capture-step-metrics`` adds ``<name>_step_metrics.csv``.

Scenario files are Python pickles. Loading one can run arbitrary code: only evaluate
files you generated yourself or obtained from a source you trust.
"""
import contextlib
import csv
import io
import json
import os
import pathlib
import sys

import click

from check_setup import require_simulator

require_simulator()

from airlift.envs.airlift_env import AirliftEnv  # noqa: E402
from airlift.evaluators.local_evaluator import LocalEvaluationService, Status  # noqa: E402
from airlift.runner import INTERRUPTED, run_episode  # noqa: E402

DEFAULT_SCENARIOS = "scenarios/generated"  # what make_scenarios.py writes by default
DEFAULT_OUTPUT_DIR = "results"
DEFAULT_SOLUTION_SEED = 123
# Files LocalEvaluationService writes (submission_id is left at its default, -1).
FOLDER_RESULT_FILES = ("scores.txt", "breakdown_results.csv", "results_summary_-1.csv")
METADATA_COLUMNS = ("test_id", "level_id", "filename", "seed", "random_score", "baseline_score")

EXIT_INTERRUPTED = 130


def _new_solution():
    from solution.mysolution import MySolution
    return MySolution()


# ----------------------------------------------------------------------------- inputs

def read_metadata(folder):
    """Return the rows of ``folder/metadata.csv`` as dictionaries.

    :raises click.ClickException: with instructions when the file is missing, has the
        wrong columns, or lists no scenarios.
    """
    folder = pathlib.Path(folder)
    metadata = folder / "metadata.csv"
    if not metadata.is_file():
        raise click.ClickException(
            "{} has no metadata.csv, so it cannot be evaluated as a scenario set. Pass a folder written by "
            "make_scenarios.py, or a single .pkl file.".format(folder))
    with open(metadata, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in METADATA_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise click.ClickException("{} lacks the column(s) {}; it was not written by generate_scenarios."
                                       .format(metadata, ", ".join(missing)))
        rows = list(reader)
    if not rows:
        raise click.ClickException(
            "{} lists no scenarios. make_scenarios.py drops scenarios where RandomAgent scores as well as "
            "ShortestPath; generate more levels or use other seeds.".format(metadata))
    absent = [r["filename"] for r in rows if not (folder / r["filename"]).is_file()]
    if absent:
        raise click.ClickException("{} lists scenario files that do not exist: {}"
                                   .format(metadata, ", ".join(absent[:5])))
    return rows


def find_metadata_seeds(pkl_file, start_solution_seed):
    """Seeds the folder evaluator would use for ``pkl_file``, or ``None`` if it is not listed.

    Looks for ``metadata.csv`` in the parent of the file's ``Test_<n>`` folder (the
    layout ``generate_scenarios`` writes).
    """
    pkl_file = pathlib.Path(pkl_file).resolve()
    folder = pkl_file.parent.parent
    metadata = folder / "metadata.csv"
    if not metadata.is_file():
        return None
    with open(metadata, newline="", encoding="utf-8") as f:
        for index, row in enumerate(csv.DictReader(f)):
            if (folder / row.get("filename", "")).resolve() == pkl_file:
                return {"env": int(row["seed"]), "solution": start_solution_seed + index,
                        "source": str(metadata), "row": index}
    return None


def _check_outputs(paths, overwrite):
    existing = [str(p) for p in paths if p.exists()]
    if existing and not overwrite:
        raise click.UsageError("Result file(s) already exist: {}. Choose another --output-dir or pass --overwrite."
                               .format(", ".join(existing)))


def _prepare_output_dir(output_dir):
    output_dir = pathlib.Path(output_dir)
    if output_dir.exists() and not output_dir.is_dir():
        raise click.UsageError("--output-dir {} is a file".format(output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


# ----------------------------------------------------------------------------- folder

def evaluate_folder(folder, output_dir, solution, start_solution_seed=DEFAULT_SOLUTION_SEED):
    """Evaluate ``solution`` on a scenario folder; return the per-episode rows written.

    This is the loop of ``airlift.evaluators.utils.doeval``, which cannot be used
    directly because it does not pass an output directory to the evaluator (its
    files would land in the current directory).
    """
    evaluator = LocalEvaluationService(test_env_folder=str(folder), output_dir=str(output_dir) + os.sep)
    solution_seed = start_solution_seed
    while True:
        observation, infos, status = evaluator.env_create()
        if status == Status.FINISHED_ALL_SCENARIOS:
            break
        if status == Status.STOPPED_TOO_MANY_MISSED:
            print("Evaluation stopped early: too many missed deliveries in the last test.")
            break
        solution.reset(observation, seed=solution_seed)
        dones = {agent: False for agent in observation}
        while True:
            actions = solution.policies(observation, dones, infos=infos)
            observation, _, dones, infos = evaluator.env_step(actions)
            if all(dones.values()):
                break
        solution_seed += 1
    evaluator.submit()
    evaluator.print_stats()
    with open(pathlib.Path(output_dir) / "breakdown_results.csv", newline="", encoding="utf-8") as f:
        return list(csv.reader(f))[1:]


# ----------------------------------------------------------------------------- single file

class _StepMetricsRecorder:
    """Wraps a solution to record ``env.metrics`` before every step (and once at the end)."""

    def __init__(self, solution, env):
        self._solution = solution
        self._env = env
        self.records = []

    @property
    def name(self):
        return self._solution.name

    def reset(self, *args, **kwargs):
        self.records = []
        return self._solution.reset(*args, **kwargs)

    def policies(self, obs, dones, infos=None):
        with contextlib.redirect_stdout(io.StringIO()):
            self.records.append(self._env.metrics)
        return self._solution.policies(obs, dones, infos=infos)

    def finish(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.records.append(self._env.metrics)


def single_output_paths(output_dir, pkl_file, capture_step_metrics):
    stem = pathlib.Path(pkl_file).stem
    parent = pathlib.Path(pkl_file).parent.name
    if parent.startswith("Test_"):
        stem = "{}_{}".format(parent, stem)  # Level_0.pkl exists in every Test_<n> folder
    paths = {"result": output_dir / "{}_result.json".format(stem),
             "envinfo": output_dir / "{}_envinfo.csv".format(stem)}
    if capture_step_metrics:
        paths["step_metrics"] = output_dir / "{}_step_metrics.csv".format(stem)
    return paths


def evaluate_single(pkl_file, solution, env_seed, solution_seed, max_steps=None, render=False,
                    frame_pause_time=0.0, capture_step_metrics=False):
    """Run one scenario file; return ``(result, env_info, step_metrics or None)``."""
    env = AirliftEnv.load(str(pkl_file))
    recorder = _StepMetricsRecorder(solution, env) if capture_step_metrics else None
    try:
        result = run_episode(env, recorder or solution, env_seed=env_seed, solution_seed=solution_seed,
                             max_steps=max_steps, render=render, frame_pause_time=frame_pause_time)
        if recorder is not None:
            recorder.finish()
        with contextlib.redirect_stdout(io.StringIO()):
            env_info = env.env_info
    finally:
        env.close()
    result["starter_kit"] = {"script": "eval_solution", "scenario_file": str(pkl_file)}
    return result, env_info, (recorder.records if recorder is not None else None)


def write_env_info(path, env_info, overwrite=False):
    with open(path, "w" if overwrite else "x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(env_info._fields)
        writer.writerow(env_info)


def write_step_metrics(path, step_metrics, overwrite=False):
    """One row per step (row 0 is before the first action). Writes only a header if there are none."""
    with open(path, "w" if overwrite else "x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not step_metrics:
            writer.writerow(("step",))
            return
        writer.writerow(("step",) + tuple(step_metrics[0]._fields))
        for step, metrics in enumerate(step_metrics):
            writer.writerow((step,) + tuple(metrics))


# ----------------------------------------------------------------------------- CLI

@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--scenarios", type=click.Path(), default=DEFAULT_SCENARIOS, show_default=True,
              help="Folder containing metadata.csv and Test_<n>/Level_<m>.pkl files, or a single .pkl file.")
@click.option("--output-dir", type=click.Path(), default=DEFAULT_OUTPUT_DIR, show_default=True,
              help="Folder for the result files (created if needed).")
@click.option("--overwrite", is_flag=True, default=False, help="Replace existing result files.")
@click.option("--solution-seed", type=int, default=DEFAULT_SOLUTION_SEED, show_default=True,
              help="Folder: seed for the first scenario (+1 per scenario). Single file: used when the file is "
                   "listed in metadata.csv the same way; otherwise the seed itself.")
@click.option("--env-seed", type=int, default=None,
              help="Single file only: environment seed. Default: the seed in metadata.csv.")
@click.option("--max-steps", type=click.IntRange(min=0), default=None,
              help="Single file only: stop after this many steps (status 'step_limit').")
@click.option("--render", is_flag=True, default=False, help="Single file only: draw the episode in a window.")
@click.option("--frame-pause-time", "--render-sleep-time", type=click.FloatRange(min=0), default=0.0,
              show_default=True, help="Single file only: seconds to pause after each rendered frame.")
@click.option("--capture-step-metrics", is_flag=True, default=False,
              help="Single file only: also write the metrics before every step.")
def run_evaluation(scenarios, output_dir, overwrite, solution_seed, env_seed, max_steps, render,
                   frame_pause_time, capture_step_metrics):
    """Evaluate MySolution on a scenario folder or a single scenario file."""
    path = pathlib.Path(scenarios)
    if not path.exists():
        hint = ("Run 'python make_scenarios.py' first to create it." if scenarios == DEFAULT_SCENARIOS
                else "Check the path.")
        raise click.UsageError("Scenario path {} does not exist. {}".format(path, hint))
    if path.is_dir():
        single_only = {"--env-seed": env_seed is not None, "--max-steps": max_steps is not None,
                       "--render": render, "--capture-step-metrics": capture_step_metrics}
        used = [name for name, given in single_only.items() if given]
        if used:
            raise click.UsageError("{} only apply to a single .pkl file".format(", ".join(used)))
        rows = read_metadata(path)
        output_path = pathlib.Path(output_dir)
        _check_outputs([output_path / name for name in FOLDER_RESULT_FILES], overwrite)
        output_path = _prepare_output_dir(output_path)
        click.echo("Evaluating {} scenario(s) from {}".format(len(rows), path))
        episodes = evaluate_folder(path, output_path, _new_solution(), start_solution_seed=solution_seed)
        click.echo("{} episode(s) evaluated; results in {}".format(len(episodes), output_path))
        return

    seeds = find_metadata_seeds(path, solution_seed)
    if env_seed is None:
        if seeds is None:
            raise click.UsageError(
                "{} is not listed in a metadata.csv next to its Test_<n> folder, so its evaluation seed is "
                "unknown. Pass --env-seed.".format(path))
        env_seed, solution_seed = seeds["env"], seeds["solution"]
        click.echo("Seeds from {} (row {}): env {}, solution {}".format(
            seeds["source"], seeds["row"], env_seed, solution_seed), err=True)

    output_path = pathlib.Path(output_dir)
    paths = single_output_paths(output_path, path, capture_step_metrics)
    _check_outputs(paths.values(), overwrite)
    output_path = _prepare_output_dir(output_path)
    if render:
        from run_custom_scenario import check_display
        check_display()

    result, env_info, step_metrics = evaluate_single(
        path, _new_solution(), env_seed, solution_seed, max_steps=max_steps, render=render,
        frame_pause_time=frame_pause_time, capture_step_metrics=capture_step_metrics)

    with open(paths["result"], "w" if overwrite else "x", encoding="utf-8") as f:
        f.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    write_env_info(paths["envinfo"], env_info, overwrite)
    if step_metrics is not None:
        write_step_metrics(paths["step_metrics"], step_metrics, overwrite)

    from run_custom_scenario import summary_line
    click.echo(summary_line(result))
    click.echo("Results in {}".format(", ".join(str(p) for p in paths.values())))
    if result["status"] == INTERRUPTED:
        sys.exit(EXIT_INTERRUPTED)


if __name__ == "__main__":
    run_evaluation()
