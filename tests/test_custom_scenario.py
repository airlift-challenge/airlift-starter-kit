"""run_custom_scenario.py: headless, seeded, deterministic runs of MySolution."""
import json

import pytest

import run_custom_scenario as rcs
from airlift.envs.airlift_env import ActionHelper
from airlift.runner import COMPLETED, STEP_LIMIT
from conftest import run_script
from solution.mysolution import MySolution


def _without_timing(result):
    return {k: v for k, v in result.items() if k != "timing"}


@pytest.fixture(scope="module")
def default_result():
    return rcs.run()


def test_default_run_completes_with_my_solution(default_result):
    result = default_result
    assert result["status"] == COMPLETED
    assert result["policy"] == "MySolution"
    assert result["seeds"] == {"env": rcs.DEFAULT_ENV_SEED, "solution": rcs.DEFAULT_SOLUTION_SEED}
    assert result["starter_kit"]["scenario"] == rcs.DEFAULT_SCENARIO
    assert result["cargo"]["pending"] == 0
    assert result["cargo"]["delivered"] > 0


def test_cargo_counts_match_the_scenario_definition(default_result):
    params = rcs.SCENARIOS[rcs.DEFAULT_SCENARIO]
    metrics, cargo = default_result["metrics"], default_result["cargo"]
    assert cargo["total"] == metrics["total_cargo_generated"]
    assert metrics["total_cargo_generated"] == params["num_initial_cargo"] + metrics["dynamic_cargo_generated"]
    assert 0 <= metrics["dynamic_cargo_generated"] <= params["max_dynamic_cargo"]
    assert cargo["delivered"] + cargo["missed"] + cargo["pending"] == cargo["total"]


def test_repeated_runs_are_identical_apart_from_timing(default_result):
    again = rcs.run()
    assert _without_timing(again) == _without_timing(default_result)
    assert set(default_result["timing"]) == {"reset_seconds", "total_seconds", "policy_seconds"}


def test_different_env_seed_gives_a_different_scenario(default_result):
    other = rcs.run(env_seed=rcs.DEFAULT_ENV_SEED + 1)
    assert other["scenario"] != default_result["scenario"]


def test_max_steps_stops_early_with_step_limit_status():
    result = rcs.run(max_steps=25)
    assert result["status"] == STEP_LIMIT
    assert result["steps"] == 25
    assert result["max_steps"] == 25


class _CheckingSolution(MySolution):
    """MySolution that asserts every action it sends is valid for the observation."""

    def __init__(self):
        super().__init__()
        self.env_warnings = []

    def policies(self, obs, dones, infos=None):
        for info in (infos or {}).values():
            self.env_warnings.extend(info["warnings"])
        actions = super().policies(obs, dones, infos)
        for agent, action in actions.items():
            valid, warnings = ActionHelper.is_action_valid(action, obs[agent])
            assert valid, (agent, action, warnings)
        return actions


def test_my_solution_sends_only_valid_actions():
    solution = _CheckingSolution()
    result = rcs.run(solution=solution)
    assert result["status"] == COMPLETED
    assert solution.warnings_seen == len(solution.env_warnings)
    # The only warnings come from stored take-off orders whose route was disrupted after
    # the order was given; the policy re-plans those planes on the next step.
    assert all("currently unavailable" in w for w in solution.env_warnings), solution.env_warnings


def test_my_solution_accepts_missing_infos_and_spaces():
    env = rcs.make_env()
    obs = env.reset(seed=1)
    solution = MySolution()
    solution.reset(obs, seed=2)  # the evaluators pass no spaces
    actions = solution.policies(env.observe(), env.dones)  # infos omitted
    assert set(actions) == set(obs)
    env.close()


def test_unknown_scenario_is_rejected():
    with pytest.raises(ValueError, match="Unknown scenario"):
        rcs.make_env("nope")


def test_cli_writes_json_and_refuses_to_overwrite(tmp_path):
    out = tmp_path / "result.json"
    proc = run_script("run_custom_scenario.py", "--output", out, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "status=completed" in proc.stdout
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["status"] == COMPLETED and result["policy"] == "MySolution"
    original = out.read_text(encoding="utf-8")

    proc = run_script("run_custom_scenario.py", "--output", out, "--env-seed", 5, cwd=tmp_path)
    assert proc.returncode == 2
    assert "already exists" in proc.stderr
    assert out.read_text(encoding="utf-8") == original

    proc = run_script("run_custom_scenario.py", "--output", out, "--env-seed", 5, "--overwrite", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["seeds"]["env"] == 5
    assert sorted(p.name for p in tmp_path.iterdir()) == ["result.json"]


def test_cli_json_to_stdout_is_clean(tmp_path):
    proc = run_script("run_custom_scenario.py", "--output", "-", "--max-steps", 10, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["status"] == STEP_LIMIT
    assert "status=step_limit" in proc.stderr


def test_cli_require_complete_fails_on_step_limit(tmp_path):
    proc = run_script("run_custom_scenario.py", "--max-steps", 5, "--require-complete", cwd=tmp_path)
    assert proc.returncode == rcs.EXIT_INCOMPLETE


def test_cli_missing_output_directory_has_actionable_error(tmp_path):
    out = tmp_path / "missing" / "result.json"
    proc = run_script("run_custom_scenario.py", "--max-steps", 0, "--output", out, cwd=tmp_path)
    assert proc.returncode == 1
    assert "Cannot write result" in proc.stderr
    assert "Traceback" not in proc.stderr
    assert not out.exists()
