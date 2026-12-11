"""Importing the kit has no side effects, and the simulator check gives useful errors."""
import os
import subprocess
import sys

import pytest

import check_setup
from conftest import ROOT, run_script

MODULES = ["check_setup", "run_custom_scenario", "eval_solution", "make_scenarios", "solution.mysolution",
           "rl_example", "train_rl", "evaluate_rl"]


def _kit_files():
    return sorted(p for p in os.listdir(ROOT) if p not in ("__pycache__", ".pytest_cache"))


def test_importing_the_kit_writes_nothing_and_prints_nothing(tmp_path):
    before = _kit_files()
    code = "import sys; sys.path.insert(0, {!r}); import {}".format(str(ROOT), ", ".join(MODULES))
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), capture_output=True, text=True,
                          timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ""
    assert list(tmp_path.iterdir()) == []
    assert _kit_files() == before


def test_check_setup_script_reports_ok(tmp_path):
    proc = run_script("check_setup.py", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


@pytest.mark.parametrize("older,newer", [
    ("1.0.0", "1.1.0.dev2"), ("1.1.0.dev1", "1.1.0.dev2"), ("1.1.0.dev2", "1.1.0a1"),
    ("1.1.0rc1", "1.1.0"), ("1.1.0", "1.1.1"), ("1.1", "1.2.0.dev0"),
])
def test_parse_version_orders_releases(older, newer):
    assert check_setup.parse_version(older) < check_setup.parse_version(newer)


def test_require_simulator_rejects_an_old_version(monkeypatch):
    import airlift
    monkeypatch.setattr(airlift, "__version__", "1.0.0")
    with pytest.raises(check_setup.SimulatorSetupError,
                       match=r"(?s)needs Airlift simulator 1\.1\.0\.dev2.*pip install ../airlift"):
        check_setup.require_simulator()


def test_require_simulator_reports_missing_api(monkeypatch):
    monkeypatch.setattr(check_setup, "REQUIRED_API", (("airlift.runner", "no_such_function"),))
    with pytest.raises(check_setup.SimulatorSetupError, match="no_such_function"):
        check_setup.require_simulator()


def test_require_simulator_explains_a_missing_simulator(monkeypatch):
    monkeypatch.setitem(sys.modules, "airlift", None)  # makes "import airlift" raise ImportError
    with pytest.raises(check_setup.SimulatorSetupError, match="not installed"):
        check_setup.require_simulator()


def test_optional_rl_packages_are_reported_but_not_required(monkeypatch, capsys):
    monkeypatch.setattr(check_setup, "OPTIONAL_RL_PACKAGES",
                        (("no_such_rl_module", None, "a test", "pip install nothing"),))
    assert check_setup.main([]) == 0
    out = capsys.readouterr().out
    assert "no_such_rl_module" in out and "missing" in out and "everything else works" in out
    assert check_setup.main(["--require-rl"]) == 1


def test_importing_the_rl_example_does_not_import_the_rl_packages(tmp_path):
    code = ("import sys; sys.path.insert(0, {!r}); import rl_example, train_rl, evaluate_rl; "
            "print(sorted(m for m in ('gymnasium', 'stable_baselines3', 'torch', 'sb3_contrib') if m in sys.modules))"
            ).format(str(ROOT))
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), capture_output=True, text=True,
                          timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "[]"
