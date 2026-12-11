# Starter kit validation

## RL follow-up review

The RL example at `5c05cd3` was independently tested with Python 3.10 and its
optional learning dependencies, using the current simulator source through
`PYTHONPATH`. All 43 starter-kit tests passed, including actual short PPO and
MaskablePPO training, saving, loading and evaluation, plus two output-safety tests.
This run validates source integration, not a newly built wheel or policy quality.

Review fixed `train_rl.py --overwrite`: it formerly recursively removed the chosen
directory. It now replaces only `model.zip`, `training.json` and `monitor.csv`, and
refuses directories containing unrelated files, subdirectories or links. Regression
tests verify refusal leaves all existing contents unchanged. Choose a separate new
directory for each training run.

## Independent review

Codex reviewed the implementation through `82ac551` against simulator `772109f`.
Independent Windows/Python 3.12 validation: all 34 starter-kit tests passed.
The reviewer then added a regression for missing JSON output directories and a
readable CLI error in place of a traceback; all 12 custom-scenario tests passed.
The release example now uses an exact hypothetical version pin, and scenario
generation documentation distinguishes the historical policy-ranking filter from
undefined normalization (equal reference scores only).

The installed PettingZoo 1.18.1 metadata independently confirms
`Requires-Python: >=3.7, <3.11`. The pip workaround below is required on newer
interpreters; it does not change upstream compatibility metadata. The clean-install
results below were obtained by the implementation agent, not repeated by the reviewer.
The known limitations at the end of this document remain open.

## RL example (simulator 1.1.0.dev3)

Added after the review above: `rl_example.py`, `train_rl.py`, `evaluate_rl.py`, `requirements-rl.txt`,
`tests/test_rl_example.py`, an optional-RL report in `check_setup.py` (`--require-rl` makes it
mandatory), and the README section "Reinforcement learning". Simulator: `airlift-challenge`
1.1.0.dev3, branch `improve/research-toolkit`, commit `3df1d70` (validation record `82edab1`,
`docs/RL-VALIDATION.md` in the simulator). Windows 11, CPU only. Implementation-agent evidence; not
yet reviewed.

| Environment | How it was installed | Result |
|---|---|---|
| Fresh `python -m venv`, Python 3.10.20, **plain pip** | `pip install --upgrade pip`; `pip install "<simulator>[rl,remote]" fakeredis pytest`; `pip install -r requirements-rl.txt -r requirements-dev.txt` (gymnasium 1.4.0, torch 2.14.1 CPU, stable-baselines3 2.9.2, sb3-contrib 2.9.2, numpy 2.2.6); `pip check` clean | `check_setup.py --require-rl` OK; `run_custom_scenario.py` printed the README line; `python -m pytest tests`: 41 passed (including PPO and MaskablePPO training, save, reload and evaluation) |
| Fresh `uv venv`, Python 3.12, simulator without extras | `uv pip install <simulator> -r requirements-dev.txt` | `check_setup.py` lists the five missing optional packages and exits 0; `--require-rl` exits 1; 37 passed, 1 skipped (the RL example); README line reproduced |
| Simulator development venv, Python 3.12.13 (gymnasium, no Stable-Baselines3) | existing | 37 passed, 1 skipped |
| Fresh venv, Python 3.11.15, plain pip | `pip install --dry-run "<simulator>[rl]"` | refused: `No matching distribution found for pettingzoo==1.18.1` (unchanged simulator packaging issue) |

Training smoke in the 3.10 environment, `train_rl.py --timesteps 2048 --seed 0`, then
`evaluate_rl.py --reference` on seeds 900001-900005: PPO 160 gradient steps (parameter change 2.65,
3.7 s), MaskablePPO 160 (2.62, 5.2 s); both policies delivered 0 of 15 items (every episode
truncated at 300 steps), DeadlineAware 15 of 15. 50,000-step runs of both algorithms (3,920 gradient
steps each) also delivered nothing on those seeds. The example demonstrates real training, saving and
evaluation; it does not produce a useful policy at these budgets, and none is claimed. An existing
`--output-dir` was refused without `--overwrite`.

Found and fixed during this validation: `pytest.importorskip("airlift.rl")` does not skip on the plain
`ImportError` that `airlift.rl` raises without Gymnasium (pytest 8+ skips only on
`ModuleNotFoundError`); the test now checks `gymnasium` first.

Not verified for the RL example: Linux and macOS (including the CUDA-sized default PyTorch wheel on
Linux), Python 3.11-3.13, conda, GPUs, and training budgets beyond 50,000 steps.

What was run to check this version of the starter kit, on which versions, and what was not covered.

## Versions

| Item | Version |
|---|---|
| Starter kit base | upstream `287856b` ("Do not capture step metrics by default...") |
| Simulator | `airlift-challenge` 1.1.0.dev2, branch `improve/research-toolkit`, commit `772109f` (local checkout, not published) |
| Machine | Windows 11 Home 10.0.26300 (x86-64); CPython provisioned with uv |

## Environments

| Environment | How it was installed | Packages | Result |
|---|---|---|---|
| Simulator development venv, Python 3.12.13 | editable simulator install (existing) | numpy 2.5.5, networkx 3.7, gym 0.23.1, PettingZoo 1.18.1, pytest 9.2.0 | `python -m pytest tests`: 34 passed |
| Fresh `python -m venv`, Python 3.10.20 | `pip install --upgrade pip`, `pip install <simulator checkout>`, `pip install -r requirements-dev.txt` | numpy 2.2.6, networkx 3.4.2, pyglet 2.1.19 | `check_setup.py` OK; `run_custom_scenario.py` printed the README line; 34 passed |
| Fresh `python -m venv`, Python 3.13.13 | same as 3.10 | — | **pip refused the simulator**: `No matching distribution found for pettingzoo==1.18.1` (PettingZoo 1.18.1 declares `Requires-Python <3.11`) |
| Same 3.13 venv | `pip install --ignore-requires-python "pettingzoo==1.18.1"`, then the simulator | numpy 2.5.5, networkx 3.7 | `check_setup.py` OK; same `run_custom_scenario.py` line; 34 passed |
| Fresh `uv venv`, Python 3.13 | `uv pip install <simulator checkout> pytest` | numpy 2.5.5, PettingZoo 1.18.1 | 34 passed |

The default custom episode gave the same result everywhere it ran:
`status=completed steps=420 delivered=12/12 (on time 12) missed=0 pending=0 lateness=0 cost=20.2 score=0.1277`.

## What the tests check (`tests/`)

- Importing every kit module (`check_setup`, `run_custom_scenario`, `eval_solution`, `make_scenarios`, `solution.mysolution`) in a fresh interpreter prints nothing to stdout and creates no files in the working directory or the kit.
- `check_setup`: version ordering (dev < alpha < rc < final), and clear errors for an old version (1.0.0, as on upstream `main`), a missing API and a missing simulator.
- `run_custom_scenario`: the default episode completes with `MySolution`; cargo totals equal the initial count plus the dynamic cargo generated, within the configured maximum; two runs with the same seeds are identical except for `timing`; another environment seed gives a different scenario; `--max-steps` gives `step_limit`; every action `MySolution` sends passes `ActionHelper.is_action_valid`, and the only environment warnings are for stored take-off orders whose route was disrupted later; `MySolution` works with no spaces and no `infos`; the CLI writes JSON, refuses to overwrite without `--overwrite`, keeps stdout clean with `--output -`, and `--require-complete` exits 3 on an incomplete episode.
- `make_scenarios` + `eval_solution`: a generated 1 x 2 folder evaluates with all result files in `--output-dir` and nothing in the working directory; a second run into the same directory is refused and leaves the files unchanged; evaluating one file from that folder uses the metadata seeds and reproduces its `breakdown_results.csv` score and step count; step-metrics capture with `--max-steps`; a file outside any metadata requires `--env-seed`; folders with no, empty, malformed or dangling `metadata.csv` give specific errors and write nothing; missing paths, folder-only misuse of single-file options and an `--output-dir` that is a file are rejected; `make_scenarios.py` refuses a non-empty folder.

Also run by hand: `airlift-benchmark --config smoke --output benchmark-smoke.json --quiet` (15 episodes of the three built-in policies, about 3 seconds); `run_custom_scenario.py --scenario historical` (completed, 2542 steps, 41/50 delivered).

## Behaviour changes from the upstream starter kit

- `run_custom_scenario.py` is headless by default (`--render` to draw), uses `airlift.runner.run_episode`, exposes the seeds, `--max-steps` and the scenario as options, and no longer writes CSV files into the working directory (`--output` writes the JSON result). The default scenario is a small one; the original one is `--scenario historical`.
- `MySolution` is now `DeadlineAware` plus a customisation hook, instead of a random policy.
- `eval_solution.py`: results go to `--output-dir` (default `results/`) and are never overwritten without `--overwrite`; the default scenario folder is `scenarios/generated`; single-file runs take their seeds from `metadata.csv` when the file is listed there (previously the fixed default 44 was used, which matched the folder evaluation only for the first scenario); single-file output files have fixed names instead of timestamps; `--render-mode` (human/video) was removed because `run_episode` renders to a window only; `--render-sleep-time` remains as an alias of `--frame-pause-time`, whose default is now 0.
- New: `check_setup.py`, `make_scenarios.py`, `environment-local.yml`, `requirements-dev.txt`, `tests/`.

## Not verified, and known limitations

- `--render` was not run in this validation pass (no visual episode was run). It goes through `run_episode(render=True)`, which the simulator tests on Windows.
- The conda route (`environment-local.yml`) was not run: conda is not installed on the validation machine. Linux and macOS were not tested for the kit.
- The historical submission files (`environment.yml`, `postBuild`), the CodaLab submission flow and the Docker Evaluator were not tested. `MySolution` needs simulator 1.1.0.dev2, which that environment does not install.
- The original competition test set (`airlift_test_scenarios.zip`, pickled by simulator 1.0) was not downloaded or evaluated.
- `--capture-step-metrics` reads `env.metrics` before each policy call, so that time is included in the result's `timing.policy_seconds`.
- Inherited from the simulator: `LocalEvaluationService` stops after a test folder whose mean missed-delivery share exceeds 30%, prints progress to stdout with no quiet option, and names its summary `results_summary_-1.csv`. `generate_scenarios` asserts (rather than skipping) if the first scenario is dropped by the random-versus-baseline filter; the kit's default seeds keep every scenario, which the tests check.
- Simulator packaging: with pip, the simulator cannot be installed on Python 3.11-3.13 without the PettingZoo workaround above. This is a simulator issue (its exact PettingZoo pin conflicts with that release's `Requires-Python`) and was not changed here.
- No CI: the reviewed simulator is only available as a local checkout, so a hosted workflow could not install it.
