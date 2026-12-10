"""eval_solution.py and make_scenarios.py on locally generated scenarios."""
import csv
import json
import shutil

import pytest

import eval_solution
from airlift.runner import COMPLETED, STEP_LIMIT
from conftest import run_script

METADATA_HEADER = "test_id,level_id,filename,seed,random_score,baseline_score\n"


def _rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _breakdown(path):
    """breakdown_results.csv has spaces after some commas in its header."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]]
    return [dict(zip(header, row)) for row in rows[1:]]


@pytest.fixture(scope="module")
def folder_results(scenario_folder, tmp_path_factory):
    cwd = tmp_path_factory.mktemp("cwd")
    out = cwd / "out"
    proc = run_script("eval_solution.py", "--scenarios", scenario_folder, "--output-dir", out, cwd=cwd)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return cwd, out, proc


def test_folder_evaluation_writes_only_to_the_output_dir(folder_results, scenario_folder):
    cwd, out, proc = folder_results
    assert sorted(p.name for p in cwd.iterdir()) == ["out"]
    assert sorted(p.name for p in out.iterdir()) == sorted(eval_solution.FOLDER_RESULT_FILES)
    breakdown = _breakdown(out / "breakdown_results.csv")
    assert [r["Filename"] for r in breakdown] == [r["filename"] for r in _rows(scenario_folder / "metadata.csv")]
    assert "2 episode(s) evaluated" in proc.stdout


def test_folder_evaluation_refuses_to_overwrite(folder_results, scenario_folder):
    cwd, out, _ = folder_results
    before = (out / "breakdown_results.csv").read_bytes()
    proc = run_script("eval_solution.py", "--scenarios", scenario_folder, "--output-dir", out, cwd=cwd)
    assert proc.returncode == 2
    assert "already exist" in proc.stderr and "--overwrite" in proc.stderr
    assert (out / "breakdown_results.csv").read_bytes() == before


def test_single_scenario_reproduces_the_folder_episode(folder_results, scenario_folder, tmp_path):
    _, out, _ = folder_results
    metadata = _rows(scenario_folder / "metadata.csv")
    breakdown = _breakdown(out / "breakdown_results.csv")
    index = 1
    pkl = scenario_folder / metadata[index]["filename"]

    proc = run_script("eval_solution.py", "--scenarios", pkl, "--output-dir", tmp_path / "single", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    result = json.loads((tmp_path / "single" / "Test_0_Level_1_result.json").read_text(encoding="utf-8"))
    assert result["seeds"] == {"env": int(metadata[index]["seed"]),
                               "solution": eval_solution.DEFAULT_SOLUTION_SEED + index}
    assert result["status"] == COMPLETED
    assert result["metrics"]["score"] == pytest.approx(float(breakdown[index]["score"]), rel=1e-12)
    assert result["steps"] == int(breakdown[index]["Simulation Steps"])
    assert (tmp_path / "single" / "Test_0_Level_1_envinfo.csv").is_file()


def test_single_scenario_step_metrics_and_step_limit(scenario_folder, tmp_path):
    pkl = scenario_folder / "Test_0" / "Level_0.pkl"
    proc = run_script("eval_solution.py", "--scenarios", pkl, "--output-dir", tmp_path, "--max-steps", 7,
                      "--capture-step-metrics", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    result = json.loads((tmp_path / "Test_0_Level_0_result.json").read_text(encoding="utf-8"))
    assert result["status"] == STEP_LIMIT and result["steps"] == 7
    rows = _rows(tmp_path / "Test_0_Level_0_step_metrics.csv")
    assert [int(r["step"]) for r in rows] == list(range(8))  # before step 1 ... after step 7


def test_single_scenario_without_metadata_needs_an_env_seed(scenario_folder, tmp_path):
    lone = tmp_path / "lone.pkl"
    shutil.copy(scenario_folder / "Test_0" / "Level_0.pkl", lone)
    proc = run_script("eval_solution.py", "--scenarios", lone, "--output-dir", tmp_path / "out", cwd=tmp_path)
    assert proc.returncode == 2
    assert "--env-seed" in proc.stderr
    assert not (tmp_path / "out").exists()

    proc = run_script("eval_solution.py", "--scenarios", lone, "--output-dir", tmp_path / "out",
                      "--env-seed", 3, "--solution-seed", 4, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    result = json.loads((tmp_path / "out" / "lone_result.json").read_text(encoding="utf-8"))
    assert result["seeds"] == {"env": 3, "solution": 4}


@pytest.mark.parametrize("metadata,message", [
    (None, "has no metadata.csv"),
    (METADATA_HEADER, "lists no scenarios"),
    ("a,b\n1,2\n", "lacks the column"),
    (METADATA_HEADER + "0,0,Test_0/Level_0.pkl,1,2.0,1.0\n", "do not exist"),
], ids=["no-metadata", "empty", "wrong-columns", "missing-file"])
def test_unusable_scenario_folders_give_actionable_errors(tmp_path, metadata, message):
    folder = tmp_path / "set"
    folder.mkdir()
    if metadata is not None:
        (folder / "metadata.csv").write_text(metadata, encoding="utf-8")
    proc = run_script("eval_solution.py", "--scenarios", folder, "--output-dir", tmp_path / "out", cwd=tmp_path)
    assert proc.returncode == 1
    assert message in proc.stderr
    assert not (tmp_path / "out").exists()


def test_missing_paths_and_misplaced_options(scenario_folder, tmp_path):
    proc = run_script("eval_solution.py", cwd=tmp_path)  # the default folder does not exist here
    assert proc.returncode == 2 and "make_scenarios.py" in proc.stderr

    proc = run_script("eval_solution.py", "--scenarios", tmp_path / "missing.pkl", cwd=tmp_path)
    assert proc.returncode == 2 and "does not exist" in proc.stderr

    proc = run_script("eval_solution.py", "--scenarios", scenario_folder, "--env-seed", 1, cwd=tmp_path)
    assert proc.returncode == 2 and "only apply to a single .pkl file" in proc.stderr

    afile = tmp_path / "afile"
    afile.write_text("x")
    proc = run_script("eval_solution.py", "--scenarios", scenario_folder / "Test_0" / "Level_0.pkl",
                      "--output-dir", afile, cwd=tmp_path)
    assert proc.returncode == 2 and "is a file" in proc.stderr


def test_write_step_metrics_handles_no_records(tmp_path):
    path = tmp_path / "m.csv"
    eval_solution.write_step_metrics(path, [])
    assert path.read_text(encoding="utf-8").strip() == "step"
    with pytest.raises(FileExistsError):
        eval_solution.write_step_metrics(path, [])


def test_make_scenarios_refuses_a_non_empty_folder(tmp_path):
    (tmp_path / "keep.txt").write_text("x")
    proc = run_script("make_scenarios.py", "--output", tmp_path, cwd=tmp_path)
    assert proc.returncode == 2 and "not empty" in proc.stderr
