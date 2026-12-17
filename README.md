# ✈️ Airlift Challenge Starter Kit

This starter kit is part of the Airlift Challenge, in which participants design agents that plan and execute an airlift operation.
Quick decision-making is needed to rapidly adjust plans in the face of disruptions along the delivery routes.
The decision-maker will also need to incorporate new cargo delivery requests that appear during the episode.
The primary objective is to meet the specified deadlines, with a secondary goal of minimizing cost.
Solutions can incorporate machine learning, optimization, path planning heuristics, or any other technique.

The kit gives you a solution class to edit (`solution/mysolution.py`), a script that runs it on a scenario defined in Python, a script that generates scenario files, and a local evaluator.

> **Which simulator?** This version of the kit targets the reviewed Airlift simulator **1.1.0.dev4** (branch `improve/research-toolkit`). The planner scripts also accept 1.1.0.dev2; the reinforcement-learning example needs 1.1.0.dev3. Use 1.1.0.dev4 for new results: earlier versions let a plane load delivered cargo again (and load cargo past its hard deadline), so RandomAgent episodes, and the `random_score` values that `make_scenarios.py` stores in `metadata.csv`, differ from 1.1.0.dev3. Regenerate scenario sets made with an older simulator before comparing normalised scores. That revision is not published on PyPI or GitHub yet, so you install it from a local checkout (below). The upstream Git `main` branch still has simulator 1.0, which this kit refuses with an explanation. The original competition submission files are kept and described under [Historical competition submission](#historical-competition-submission).

## Setup

Requirements: Python 3.10, 3.11, 3.12 or 3.13 (the simulator does not support 3.14 yet), and a C compiler for the simulator's `noise` dependency if pip cannot find a prebuilt wheel for your platform (build-essential on Linux, the Xcode command-line tools on macOS, Microsoft C++ Build Tools on Windows).

Put the two checkouts side by side:

```
some-folder/
├── airlift/                 # the simulator, at the reviewed revision
└── airlift-starter-kit/     # this repository
```

### With venv and pip

```bash
cd airlift-starter-kit
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
# Python 3.11-3.13 only (not needed on 3.10), see the note below:
python -m pip install --ignore-requires-python "pettingzoo==1.18.1"
python -m pip install ../airlift   # or the explicit path of your simulator checkout
python -m pip install -r requirements-dev.txt
python check_setup.py
```

**Note on Python 3.11-3.13 with pip.** The simulator pins PettingZoo 1.18.1, whose package metadata declares `Requires-Python <3.11`. pip therefore refuses to install the simulator on Python 3.11 or newer ("No matching distribution found for pettingzoo==1.18.1") unless PettingZoo is installed first with `--ignore-requires-python`, as above. This kit's tests pass that way on Python 3.13, and local simulator tests have also passed with PettingZoo 1.18.1 on 3.10-3.13. [uv](https://docs.astral.sh/uv/) does not apply such upper bounds, so `uv venv` followed by `uv pip install ../airlift -r requirements-dev.txt` works on 3.10-3.13 without the extra step.

`check_setup.py` prints the Python and simulator versions and confirms that the simulator has the APIs the kit uses. Every script runs the same check first, so a missing or old simulator stops with instructions instead of a confusing error.

`pip install ../airlift` copies the simulator into the environment, so later changes to the checkout do not affect the kit until you reinstall. If you want to step into or edit simulator code while debugging, use `python -m pip install -e ../airlift` instead.

### With conda

```bash
cd airlift-starter-kit
conda env create -f environment-local.yml
conda activate airlift-starter-kit
python -m pip install --ignore-requires-python "pettingzoo==1.18.1"
python -m pip install ../airlift
python check_setup.py
```

`environment-local.yml` only provides Python 3.12, pip and pytest; the simulator still comes from your local checkout, and the PettingZoo step is needed for the reason given above. (Do not use `environment.yml` for this: it is the historical submission environment.) The conda route has not been tested: conda was not available on the validation machine.

### When a release is published

Once the reviewed simulator is released, replace the local install with a version pin, for example `python -m pip install "airlift-challenge==1.1.0"` if that exact release is published and validated. The kit only checks for version 1.1.0.dev2 or newer and the APIs it uses, so no code change is needed. Until then, avoid `pip install git+https://github.com/airlift-challenge/airlift`: it installs the older upstream `main` and replaces the reviewed simulator in that environment.

## Quickstart

```bash
python run_custom_scenario.py     # run MySolution once, headless, and print a summary
python make_scenarios.py          # generate a small scenario set in scenarios/generated
python eval_solution.py           # evaluate MySolution on it; results go to results/
python -m pytest tests            # the kit's integration tests (about 30 seconds)
```

Expected output of the first command, with the tested simulator revision:

```
status=completed steps=420 delivered=12/12 (on time 12) missed=0 pending=0 lateness=0 cost=20.2 score=0.1277
```

## Write your solution

Edit [`solution/mysolution.py`](solution/mysolution.py). Keep the class name `MySolution`; the scripts import it.

`MySolution` starts as a subclass of the simulator's `DeadlineAware` reference policy, which already delivers cargo using only its observations: it assigns each idle plane the most urgent cargo it can still deliver before the hard deadline and waits out route disruptions when that is faster than a detour. Change its decisions in `MySolution.adjust_actions()`, or replace `policies()` entirely with your own algorithm. The `DeadlineAware` module docstring (`airlift/solutions/deadline_aware.py` in the simulator) lists its rules and its known weaknesses, which are good places to start.

The contract the runner and evaluators rely on:

- `reset(obs, observation_spaces=None, action_spaces=None, seed=None)` starts each episode. The evaluators pass no spaces. Seed all randomness from `seed`.
- `policies(obs, dones, infos=None)` is called once per step and returns `{agent_id: action or None}`. `infos` is `None` on the first step; afterwards each agent's `"warnings"` list says which orders the environment could not carry out.
- Use only the observations, not the environment object.

Two details that trip people up, explained further in the file's docstring:

- **`None` versus a no-op.** Orders persist until replaced. `None` (or omitting an agent) keeps the current orders; `ActionHelper.noop_action()` replaces them with "stay and do nothing", which cancels a pending take-off. A `priority` of `None` keeps the current priority.
- **Shared, live observation data.** `obs[agent]["globalstate"]` is one dictionary shared by all agents. The route graphs in `globalstate["route_map"]` are updated in place each step: treat them as read-only and `copy()` them to keep a snapshot.

More background: the [documentation](https://airlift-challenge.github.io/) ([model](https://airliftchallenge.com/chapters/ch2_model/main.html), [interface](https://airliftchallenge.com/chapters/ch3_interface/main.html), [essential API](https://airliftchallenge.com/chapters/API/essential_api.html)). It describes the original 1.0 simulator; where it differs from the reviewed simulator, the simulator's own README and docstrings are authoritative.

## Run a scenario defined in Python

[`run_custom_scenario.py`](run_custom_scenario.py) builds an environment from generator settings and runs one episode with the simulator's `airlift.runner.run_episode`, so its statuses and JSON fields are those of the simulator's runner.

```bash
python run_custom_scenario.py --env-seed 7 --solution-seed 1
python run_custom_scenario.py --output result.json     # also save the JSON result
python run_custom_scenario.py --output -               # JSON to stdout, summary to stderr
python run_custom_scenario.py --max-steps 200          # stop early (status step_limit)
python run_custom_scenario.py --render --frame-pause-time 0.05   # watch it (needs a display)
python run_custom_scenario.py --scenario historical    # the original starter-kit scenario
```

- **Scenarios.** `small` (default): 8 airports, 2 planes, light route disruptions, 8 initial cargo plus at most 4 created during the episode, at most 1500 steps. `historical`: the dynamic scenario the original kit ran, 40 initial plus at most 10 dynamic cargo over at most 5000 steps. Edit `SCENARIOS` or `make_env()` to add your own.
- **Status.** `completed` (all cargo delivered or missed and no more will appear), `truncated` (the scenario's step limit came first), `step_limit` (`--max-steps` came first; metrics are partial), `window_closed`, `interrupted`. `--require-complete` exits with code 3 unless the status is `completed`.
- **Reproducibility.** With the same seeds, scenario definition and package versions, the JSON result is identical except for its `timing` section. The result records the seeds and the versions of Python, the simulator and key packages.
- `--output` never replaces an existing file unless you pass `--overwrite`.

## Evaluate locally

### Generate scenarios

```bash
python make_scenarios.py                                   # 1 test x 2 levels -> scenarios/generated
python make_scenarios.py --output scenarios/bigger --tests 3 --levels 4
```

This calls the simulator's `generate_scenarios`, which saves each scenario as `Test_<t>/Level_<l>.pkl`, runs `RandomAgent` and `ShortestPath` on it, and writes their scores and the environment seed to `metadata.csv`. As in the competition, a scenario where `RandomAgent` scores as well as `ShortestPath` is dropped, so you can get fewer scenarios than requested. The kit's tests check that the default settings keep both scenarios.

### Evaluate a folder

```bash
python eval_solution.py --scenarios scenarios/generated --output-dir results/run1
```

This runs the simulator's `LocalEvaluationService`, the local version of the competition evaluator. Scenario *i* in `metadata.csv` gets the environment seed from the metadata and solution seed `--solution-seed + i` (default 123). It writes `breakdown_results.csv` (one row per episode, including its normalised score), `results_summary_-1.csv` and `scores.txt` into the output directory. The normalised score of an episode is `(random_score - score) / (random_score - baseline_score)`: 0 matches `RandomAgent`, 1 matches `ShortestPath`, higher is better. Behaviour inherited from the evaluator:

- It stops early once the average share of missed deliveries in a `Test_<n>` folder exceeds 30%.
- It prints progress to stdout; there is no quiet mode.
- The simulator's `doeval` helper cannot choose an output directory, so `eval_solution.py` drives `LocalEvaluationService` itself with the same loop.

### Evaluate one scenario file

```bash
python eval_solution.py --scenarios scenarios/generated/Test_0/Level_1.pkl --output-dir results/single
python eval_solution.py --scenarios my.pkl --env-seed 5 --capture-step-metrics --render
```

If the file is listed in a `metadata.csv` next to its `Test_<n>` folder, the episode uses exactly the seeds the folder evaluation uses, so its score matches that file's row in `breakdown_results.csv`. Otherwise pass `--env-seed`. It writes `<name>_result.json` (the runner's JSON result), `<name>_envinfo.csv` and, with `--capture-step-metrics`, `<name>_step_metrics.csv`. `--max-steps`, `--render` and `--frame-pause-time` work as in `run_custom_scenario.py`.

Result files are never replaced unless you pass `--overwrite`; choose a new `--output-dir` per run instead.

**Scenario files are Python pickles.** Loading one can run arbitrary code, so only evaluate files you generated or obtained from a source you trust. Nothing in the quickstart needs downloaded files. The original competition test set ([airlift_test_scenarios.zip](https://airliftchallenge.com/scenarios/airlift_test_scenarios.zip)) was generated by simulator 1.0; it has not been tested with this kit and the reviewed simulator.

## Reinforcement learning (optional)

The planner path above is the main way to use the kit. The kit also has a short reinforcement-learning example that trains a neural policy with [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) PPO through the simulator's opt-in Gymnasium adapter `airlift.rl.AirliftGymnasiumEnv`. The adapter's contract (observations, actions, masks, reward, termination, what it does not support) is `docs/RL-INTERFACE.md` in the simulator.

**What it is.** One *centralised* policy orders every plane at every simulator step: per plane, "keep the current orders" or "issue one order" (unload some items, load some items, fly to an airport). It is not decentralised multi-agent RL. The reward is the fleet's: the shared late/missed cargo penalty counted once plus every plane's movement cost.

**Install** (Python 3.10 with plain pip; the RL packages are not needed for anything else in the kit):

```bash
python -m pip install "../airlift[rl]"        # the simulator with Gymnasium
python -m pip install -r requirements-rl.txt  # Stable-Baselines3, sb3-contrib, PyTorch (CPU on Windows/macOS)
python check_setup.py --require-rl
```

On Linux, PyPI's default PyTorch wheel includes CUDA (several GB); install `torch` from `https://download.pytorch.org/whl/cpu` first for a CPU-only setup. On Python 3.11-3.13 plain pip refuses the simulator's PettingZoo pin (see Setup); this RL path was validated with plain pip on Python 3.10 only.

**Train and evaluate:**

```bash
python train_rl.py --output-dir results/rl/ppo-0                    # PPO, 20,000 steps on 'tiny' (about 40 s on the validation machine's CPU)
python train_rl.py --algo maskable_ppo --output-dir results/rl/mppo-0
python evaluate_rl.py --model results/rl/ppo-0/model.zip --reference  # 5 fixed evaluation seeds, plus DeadlineAware for context
```

- `train_rl.py` writes `model.zip`, `training.json` (settings, package versions, number of gradient steps, how far the network parameters moved, per-episode training returns) and `monitor.csv` into a new `--output-dir`; it refuses an existing directory unless `--overwrite`. `--timesteps` (bounded at 5,000,000), `--seed`, `--scenario` (`tiny` by default: one plane, five airports, three cargo items, 300 steps; `tiny_2p`; or the kit's `small`/`historical`), and PPO's `--n-steps`, `--batch-size`, `--learning-rate` are options.
- `evaluate_rl.py` loads the model, rebuilds the environment from `training.json`, and runs episodes on seeds 900001-900005 by default (`--seeds`); these defaults have been looked at during development, so pick a fresh range for any comparison you report. Training never resets with those seeds: it seeds its first episode with `--seed` and then continues the simulator's random stream. They are also disjoint from the simulator benchmark's development and held-out seeds; do not tune against the held-out seeds.

**Action masks.** The adapter provides `action_masks()`: which values of each action component are legal now (for example, a plane that is flying can only keep its orders, and only items at its airport can be loaded). Plain `PPO` ignores masks: it samples illegal values, the adapter drops those parts (no penalty; counted in `info["invalid_action_parts"]`), and a lot of exploration is wasted. `--algo maskable_ppo` uses sb3-contrib's `MaskablePPO`, which samples only legal values. Masks are per component, so a joint choice can still exceed a plane's weight limit or collide with another plane's claim; the adapter resolves those in slot and plane order.

**What to expect.** The default run is a smoke-scale example of real training (gradient updates on collected experience), not a good policy. In local trials, 2,048 and even 50,000 steps of PPO and MaskablePPO on `tiny` delivered no cargo on the evaluation seeds, while DeadlineAware delivered all of it. Rewards are penalties only (delivering ends future penalties but earns nothing), and on `tiny` the penalties for late cargo start 150-200 steps after the decisions that cause them, so learning to load, fly and unload is a hard exploration and credit-assignment problem. The presets below address this in different ways. Judge a policy by the native score and cargo outcome on separate seeds, not by its training return.

### Learning methods

`train_rl.py --preset` selects one of three configurations. All three use MaskablePPO on the adapter's full action space (one native order per plane per decision; nothing is restricted or decided by a heuristic at run time) and change only what the learner is given, never the simulator, its rewards or its score:

```bash
python train_rl.py --preset masked-ppo        --timesteps 100000 --seed 0 --output-dir results/rl/mppo-s0
python train_rl.py --preset masked-ppo-shaped --timesteps 100000 --seed 0 --output-dir results/rl/shaped-s0
python train_rl.py --preset bc-masked-ppo     --timesteps 100000 --seed 0 --output-dir results/rl/bc-s0
python evaluate_rl.py --model results/rl/bc-s0/model.zip --seeds 600001-600030 --baselines random,shortest_path,deadline_aware
python evaluate_rl.py --model results/rl/bc-s0/model.zip --seeds 600001-600030 --sample 0
```

Preset | What the learner gets
--- | ---
`masked-ppo` | MaskablePPO (samples only legal values), discount 0.995 per step, 2,048 steps per update, entropy bonus 0.01, 128x128 networks. Reaching `max_cycles` is reported to the learner as the end of the task, because the step limit is part of Airlift's task and the observation contains the time; Stable-Baselines3 would otherwise bootstrap a value after it. Training episode `i` of `--seed s` (0-99) uses scenario seed 10,000,000 + 100,000·s + i.
`masked-ppo-shaped` | The same, plus potential-based reward shaping: `gamma·Phi(s') - Phi(s)` where `Phi` is minus the estimated number of steps until every item is delivered (nominal route and processing times; a missed item counts `max_cycles`), and `Phi = 0` after the last step. Over any episode the shaped discounted return is the raw discounted return minus `Phi` of the first state, so the learner's objective ranks policies as without shaping; it does not make the discounted return equal to the native score, and the potential uses simulator state, as rewards do. `monitor.csv` has both the shaped (`r`) and raw (`episode_raw_return`) returns.
`bc-masked-ppo` | The same as `masked-ppo`, warm-started from demonstrations: 200 episodes of the `DeadlineAware` planner (scenario seeds 20,000,000 + 100,000·s + i), which decides from the native observations only. The policy is first trained to imitate its orders (and the critic to predict the returns), saved as `model_bc.zip`, then trained with PPO while a decaying imitation term (weight 0.95^k after k updates) keeps it near the demonstrations. The result is a hybrid of imitation and reinforcement learning: compare it with `model_bc.zip` (imitation only) and with `DeadlineAware` itself. Demonstration steps are reported in `training.json` and are not counted in `--timesteps`.

Each setting can also be given on its own (`--gamma`, `--ent-coef`, `--shaping cargo-progress`, `--shaping-weight`, `--time-limit-as-terminal`, `--teacher deadline_aware`, `--demo-episodes`, `--bc-epochs`, `--bc-aux-weight`); explicit options override the preset, and without a preset or these options training is the original example. `--scenario tiny_2p` is a modest variation of `tiny` (two planes, six airports, five items, tighter deadlines). A model only runs on the scenario and adapter options it was trained with; `evaluate_rl.py` refuses others.

Shaping automatically enables terminal treatment of the time limit. Combining shaping with
`--bootstrap-at-time-limit` is rejected because this potential is zeroed at the episode boundary.

**Evaluating.** `evaluate_rl.py` reports, per episode, the native score, delivered / on time / missed / pending cargo, the raw adapter return (and the shaped return for shaped training) and invalid action parts. `--baselines` runs the built-in planners on the same seeds. By default each action component takes its most likely value; `--sample N` samples actions from the policy instead (repeatable for the same `N`). Report both: a factored policy can issue orders often when sampled while "keep" is the most likely value at every single decision, in which case its deterministic version never moves. Use evaluation seeds disjoint from the training ranges above and from the simulator benchmark's held-out seeds, and fix them before comparing.

**What the presets did in local trials** (100,000 PPO steps, three training seeds, `tiny` and `tiny_2p`; CPU, 6-14 minutes per run): none matched `DeadlineAware` or `ShortestPath`, which deliver every item. `masked-ppo` behaved like the original example. `masked-ppo-shaped` delivered clearly more cargo than `masked-ppo` on `tiny` when actions were sampled (still improving when training stopped), not on `tiny_2p`, and its deterministic version barely moved. `bc-masked-ppo` delivered most cargo in both modes, but almost all of that came from imitation: PPO fine-tuning did not improve on `model_bc.zip` and sometimes made the deterministic policy worse. Treat these as starting points for experiments, not as solutions.

Those trials predate a correction to SB3's first environment reset: their first training
episode used the network seed (`s`), followed by `10,000,000 + 100,000*s + i` for
episodes `i >= 1`. New runs use the declared range from episode zero. The old
checkpoints and results remain historical evidence; the full experiment has not
been repeated with this correction.

## Compare the reference policies

The simulator includes a benchmark of its built-in policies on fixed scenario suites:

```bash
airlift-benchmark --list
airlift-benchmark --config smoke --output benchmark-smoke.json   # about 3 seconds; also writes benchmark-smoke.md
```

It runs `RandomAgent`, `ShortestPath` and `DeadlineAware` only. **It does not run or score `MySolution`.** Use it to see how the reference policies behave on the suites; evaluate your own solution with `eval_solution.py`. See `docs/BENCHMARKS.md` in the simulator for the suites and result format.

## Tests

```bash
python -m pytest tests
```

The RL example's tests (`tests/test_rl_example.py`, `tests/test_rl_methods.py`) are skipped unless the optional RL packages are installed (the shaping, mask and demonstration checks need only Gymnasium). With them they train PPO, MaskablePPO and each preset briefly, save, reload and evaluate, and check the action masks, the shaping arithmetic at termination and at the step limit, that demonstrations contain only the learner's observations and replay exactly, that behaviour cloning updates the network, that evaluation is repeatable and that incompatible models are refused (about two minutes).

The tests check that importing the kit has no side effects, that the setup check rejects old or incomplete simulators, that the default custom episode completes with `MySolution` and is repeatable apart from timing, that `MySolution` only sends valid actions, that the CLIs handle bad paths and existing outputs, and that a generated scenario folder and one of its files evaluate consistently.

There is no CI workflow: CI would need to install the reviewed simulator, which is only available as a local checkout. Add one that installs a published release once it exists.

## Historical competition submission

The 2022-2023 competition ran on [CodaLab][codalab] in a Docker image built from a submission zip. These files are kept for that workflow and are not used for local development:

**File** | **Role in the historical submission**
--- | ---
[`environment.yml`](environment.yml) | Conda environment `airlift-solution`: Python 3.9 and the simulator from the upstream Git `main` branch (simulator 1.0).
[`postBuild`](postBuild) | Extra build commands for the image; installs the simulator package. Also where apt packages were specified.
[`solution/mysolution.py`](solution/mysolution.py) | The agent code.

The starter `MySolution` now subclasses `DeadlineAware`, which simulator 1.0 does not have, so it would not import in that historical environment as is. Neither the historical submission environment nor the [Docker Evaluator](https://github.com/airlift-challenge/DockerEvaluator) that mimicked the competition server has been tested with this version of the kit.

## Links

- Competition documentation: https://airlift-challenge.github.io/
- Simulator: https://github.com/airlift-challenge/airlift (upstream; the reviewed revision is local, see [Setup](#setup))
- Competition platform: [CodaLab][codalab]

Distribution Statement A: Approved for Public Release; Distribution Unlimited: Case Number: AFRL-2022-5074, CLEARED on 19 Oct 2022

[codalab]: https://codalab.lisn.upsaclay.fr/competitions/8335
