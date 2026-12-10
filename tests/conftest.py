import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run_script(script, *args, cwd):
    """Run one of the kit's scripts with this interpreter from ``cwd``; return the CompletedProcess."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], cwd=str(cwd),
                          capture_output=True, text=True, encoding="utf-8", env=env, timeout=600)


@pytest.fixture(scope="session")
def scenario_folder(tmp_path_factory):
    """A small generated scenario folder: 1 test x 2 levels of the 'small' scenario."""
    from make_scenarios import make_scenarios
    folder = tmp_path_factory.mktemp("scenarios") / "generated"
    kept = make_scenarios(folder, tests=1, levels=2)
    assert kept == 2, "the default seeds should keep both scenarios"
    return folder
