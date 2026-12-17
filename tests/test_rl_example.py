"""The optional RL example: a short real training run, saving, loading and evaluation on other seeds.

Skipped unless the optional RL packages are installed (requirements-rl.txt and the simulator's rl extra).
The runs are deliberately tiny; they check the plumbing, not the policy's quality.
"""
import json

import pytest

from conftest import run_script

# importorskip skips only on ModuleNotFoundError; airlift.rl raises a plain ImportError without Gymnasium.
pytest.importorskip("gymnasium")
pytest.importorskip("airlift.rl")
pytest.importorskip("stable_baselines3")


def _train(tmp_path, name, *extra):
    out = tmp_path / name
    proc = run_script("train_rl.py", "--timesteps", "1024", "--n-steps", "256", "--batch-size", "64",
                      "--seed", "3", "--output-dir", out, *extra, cwd=tmp_path)
    return out, proc


@pytest.mark.parametrize("algo", ["ppo", "maskable_ppo"])
def test_training_updates_saves_and_evaluates_on_other_seeds(tmp_path, algo):
    if algo == "maskable_ppo":
        pytest.importorskip("sb3_contrib")
    out, proc = _train(tmp_path, algo, "--algo", algo)
    assert proc.returncode == 0, proc.stderr
    record = json.loads((out / "training.json").read_text(encoding="utf-8"))
    assert record["timesteps_done"] >= 1024
    assert record["gradient_steps"] > 0 and record["parameter_change_l2"] > 0
    assert (out / "model.zip").is_file() and (out / "monitor.csv").is_file()

    result_path = tmp_path / "eval.json"
    proc = run_script("evaluate_rl.py", "--model", out / "model.zip", "--seeds", "900001-900002",
                      "--reference", "--output", result_path, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert [e["seed"] for e in result["episodes"]] == [900001, 900002]
    assert all(e["end_reason"] in ("completed", "truncated") for e in result["episodes"])
    if algo == "maskable_ppo":
        assert all(e["invalid_action_parts"] == 0 for e in result["episodes"])
    assert len(result["reference_deadline_aware"]) == 2

    # Evaluation is deterministic for a saved model and fixed seeds.
    again = tmp_path / "again.json"
    assert run_script("evaluate_rl.py", "--model", out / "model.zip", "--seeds", "900001-900002",
                      "--output", again, cwd=tmp_path).returncode == 0
    assert json.loads(again.read_text(encoding="utf-8"))["episodes"] == result["episodes"]


def test_outputs_are_not_overwritten_by_default(tmp_path):
    out = tmp_path / "existing"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    _, proc = _train(tmp_path, "existing")
    assert proc.returncode != 0 and "already exists" in proc.stderr
    assert (out / "keep.txt").read_text() == "x"


def test_bad_seed_lists_are_rejected(tmp_path):
    proc = run_script("evaluate_rl.py", "--model", __file__, "--seeds", "5-1", cwd=tmp_path)
    assert proc.returncode != 0 and "seed" in proc.stderr
