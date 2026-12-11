"""Check that the installed Airlift simulator is new enough for this starter kit.

Run ``python check_setup.py`` after installing the simulator. The scripts in this kit
call :func:`require_simulator` before importing anything else from ``airlift`` so
that an old or missing simulator fails with an explanation rather than an obscure
``ImportError`` or ``AttributeError`` halfway through an episode.

The kit was developed and tested against simulator version ``1.1.0.dev2``
(``improve/research-toolkit`` branch, commit ``772109f``). That revision is not
published on PyPI or GitHub; see the README for how to install it from a local
checkout and how to switch to a release pin once one exists.
"""
import importlib
import re
import sys

MINIMUM_VERSION = "1.1.0.dev2"
TESTED_VERSION = "1.1.0.dev4"
TESTED_REVISION = ("the 1.1.0.dev4 commit on branch improve/research-toolkit; 1.1.0.dev4 fixes delivered "
                   "cargo being loaded again, which changes RandomAgent results and random_score values")

# Modules and attributes the kit relies on that older simulators do not have.
REQUIRED_API = (
    ("airlift.runner", "run_episode"),
    ("airlift.solutions.deadline_aware", "DeadlineAware"),
    ("airlift.evaluators.local_evaluator", "LocalEvaluationService"),
    ("airlift.evaluators.utils", "generate_scenarios"),
)

_INSTALL_HINT = (
    "Install the reviewed simulator from a local checkout, for example\n"
    "    python -m pip install ../airlift\n"
    "With pip on Python 3.11-3.13, first run\n"
    "    python -m pip install --ignore-requires-python \"pettingzoo==1.18.1\"\n"
    "See 'Setup' in README.md. Do not install the simulator from the upstream Git main branch: "
    "it is older than {minimum}.".format(minimum=MINIMUM_VERSION))

_PRE_RELEASE_ORDER = {"dev": 0, "a": 1, "b": 2, "rc": 3, None: 4}
_VERSION_RE = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?(?:\.?(dev|a|b|rc)(\d+))?")


# Optional reinforcement-learning path (train_rl.py, evaluate_rl.py). Missing pieces are reported, never
# required, unless --require-rl is given. (module, distribution, what needs it, install hint)
RL_MINIMUM_VERSION = "1.1.0.dev3"
OPTIONAL_RL_PACKAGES = (
    ("gymnasium", "gymnasium", "the simulator's Gymnasium adapter", 'python -m pip install "../airlift[rl]"'),
    ("airlift.rl", None, "the Gymnasium adapter (simulator 1.1.0.dev3 or newer)", 'python -m pip install "../airlift[rl]"'),
    ("stable_baselines3", "stable-baselines3", "train_rl.py --algo ppo", "python -m pip install -r requirements-rl.txt"),
    ("torch", "torch", "Stable-Baselines3", "python -m pip install -r requirements-rl.txt"),
    ("sb3_contrib", "sb3-contrib", "train_rl.py --algo maskable_ppo", "python -m pip install -r requirements-rl.txt"),
)


class SimulatorSetupError(ImportError):
    """The Airlift simulator is missing, too old, or lacks an API this kit needs."""


def parse_version(text):
    """Return a sortable key for simple PEP 440 versions such as ``1.1.0``, ``1.1.0.dev2``, ``1.2rc1``.

    Local version labels (``+...``) are ignored. Raises ``ValueError`` for other forms.
    """
    match = _VERSION_RE.match(text.strip())
    if match is None:
        raise ValueError("Unrecognised version string {!r}".format(text))
    major, minor, micro, pre, pre_number = match.groups()
    return (int(major), int(minor), int(micro or 0),
            _PRE_RELEASE_ORDER[pre], int(pre_number or 0))


def require_simulator(minimum=MINIMUM_VERSION):
    """Import ``airlift`` and verify its version and the APIs this kit uses.

    :return: the imported ``airlift`` module.
    :raises SimulatorSetupError: with an explanation of what to install.
    """
    try:
        airlift = importlib.import_module("airlift")
    except ImportError as exc:
        raise SimulatorSetupError(
            "The Airlift simulator (package 'airlift-challenge') is not installed in this Python "
            "environment ({}): {}.\n{}".format(sys.executable, exc, _INSTALL_HINT)) from exc

    version = getattr(airlift, "__version__", None)
    try:
        too_old = version is None or parse_version(version) < parse_version(minimum)
    except ValueError:
        too_old = True
    if too_old:
        raise SimulatorSetupError(
            "This starter kit needs Airlift simulator {} or newer, but found version {} at {}.\n{}".format(
                minimum, version, getattr(airlift, "__file__", "?"), _INSTALL_HINT))

    missing = []
    for module_name, attribute in REQUIRED_API:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            missing.append(module_name)
            continue
        if not hasattr(module, attribute):
            missing.append("{}.{}".format(module_name, attribute))
    if missing:
        raise SimulatorSetupError(
            "Airlift simulator {} at {} is missing APIs this kit uses: {}.\n{}".format(
                version, getattr(airlift, "__file__", "?"), ", ".join(missing), _INSTALL_HINT))
    return airlift


def check_optional_rl():
    """Return ``[(module, ok, detail)]`` for the optional RL packages. Never raises; imports nothing else."""
    from importlib import metadata
    results = []
    for module_name, dist, needed_by, hint in OPTIONAL_RL_PACKAGES:
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # ImportError, or a broken install
            results.append((module_name, False, "missing ({}); needed by {}. Install: {}".format(
                type(exc).__name__, needed_by, hint)))
            continue
        version = None
        if dist is not None:
            try:
                version = metadata.version(dist)
            except metadata.PackageNotFoundError:
                pass
        results.append((module_name, True, version or "available"))
    return results


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    require_rl = "--require-rl" in argv
    try:
        airlift = require_simulator()
    except SimulatorSetupError as exc:
        print("Setup problem: {}".format(exc), file=sys.stderr)
        return 1
    print("Python {} ({})".format(sys.version.split()[0], sys.executable))
    print("Airlift simulator {} at {}".format(airlift.__version__, airlift.__file__))
    if airlift.__version__ != TESTED_VERSION:
        print("Note: the kit was tested with simulator {} ({}).".format(TESTED_VERSION, TESTED_REVISION))
    print("OK: the simulator provides everything this starter kit uses.")

    rl = check_optional_rl()
    print("Optional reinforcement-learning path (train_rl.py, evaluate_rl.py):")
    for module_name, ok, detail in rl:
        print("  {:<18} {}".format(module_name, detail))
    if all(ok for _, ok, _ in rl):
        print("OK: the optional RL path is available.")
    elif require_rl:
        print("Setup problem: --require-rl was given but the optional RL path is incomplete.", file=sys.stderr)
        return 1
    else:
        print("The optional RL path is not fully installed; everything else works without it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
