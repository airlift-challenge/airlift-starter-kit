"""Contracts of the learning aids in rl_methods.py and the matched-baseline evaluation.

Needs Gymnasium and the simulator's rl extra; tests that train or load models also need Stable-Baselines3.
"""
import json

import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("airlift.rl")

import rl_example  # noqa: E402
import rl_methods  # noqa: E402

GAMMA = 0.995


def _masked_random_action(adapter, rng):
    mask = adapter.action_masks()
    action, i = [], 0
    for n in adapter.action_space.nvec:
        action.append(rng.choice(np.flatnonzero(mask[i:i + n])))
        i += n
    return np.asarray(action)


@pytest.mark.parametrize("scenario", ["tiny", "tiny_2p"])
def test_masked_sampling_only_hits_joint_limits(scenario):
    """Per-component masks rule out every per-item invalid part; only the joint limits remain possible."""
    adapter = rl_example.make_gym_env(scenario)
    rng = np.random.default_rng(0)
    counts = {r: 0 for r in ("busy", "destination", "load", "unload", "claimed", "capacity")}
    for seed in (11, 12):
        adapter.reset(seed=seed)
        while True:
            _, _, terminated, truncated, info = adapter.step(_masked_random_action(adapter, rng))
            for reason, n in info["invalid_action_parts"].items():
                counts[reason] += n
            if terminated or truncated:
                break
    assert counts["busy"] == counts["destination"] == counts["load"] == counts["unload"] == 0


def test_effective_action_zeroes_masked_parts_and_unissued_planes():
    nvec = np.array([2, 3, 2, 2, 3, 2])  # two planes of width 3: issue, destination, one load bit
    mask = np.array([1, 1, 1, 0, 1, 1, 1,    # plane 0: may issue; destination 1 illegal
                     1, 0, 1, 1, 1, 1, 1],   # plane 1: may not issue
                    dtype=bool)
    assert rl_methods.effective_action([1, 1, 1, 1, 2, 1], mask, nvec, 3).tolist() == [1, 0, 1, 0, 0, 0]
    assert rl_methods.effective_action([1, 2, 1, 0, 0, 0], mask, nvec, 3).tolist() == [1, 2, 1, 0, 0, 0]
    assert rl_methods.effective_action([0, 2, 1, 0, 1, 1], mask, nvec, 3).tolist() == [0, 0, 0, 0, 0, 0]


def _shaped_episode(scenario, seed, policy, gamma=GAMMA, steps=None):
    env = rl_methods.wrap_for_learning(rl_example.make_gym_env(scenario), gamma=gamma, shaping="cargo-progress",
                                       time_limit_as_terminal=True)
    shaping_env = env
    while not isinstance(shaping_env, rl_methods.PotentialShaping):
        shaping_env = shaping_env.env
    obs, info = env.reset(seed=seed)
    phi0 = shaping_env.initial_potential
    raw, shaped, infos = [], [], []
    rng = np.random.default_rng(seed)
    while True:
        obs, reward, terminated, truncated, info = env.step(policy(env.unwrapped, rng))
        raw.append(info["raw_reward"])
        shaped.append(reward)
        infos.append(info)
        if terminated or truncated:
            break
    return phi0, np.asarray(raw), np.asarray(shaped), infos, (terminated, truncated)


def _discounted(rewards, gamma):
    return float(sum(r * gamma ** t for t, r in enumerate(rewards)))


def test_shaping_telescopes_over_a_truncated_episode():
    """Keep forever: the episode reaches max_cycles. Shaped discounted return = raw discounted return - Phi(s0)."""
    phi0, raw, shaped, infos, (terminated, truncated) = _shaped_episode("tiny", 5, lambda a, r: a.keep_action())
    assert len(raw) == 300
    assert infos[-1]["time_limit_reached"] and terminated and not truncated  # reported as terminal to the learner
    assert phi0 < 0
    np.testing.assert_allclose(shaped, raw + np.array([i["shaping_reward"] for i in infos]), rtol=0, atol=1e-9)
    assert _discounted(shaped, GAMMA) == pytest.approx(_discounted(raw, GAMMA) - phi0, rel=1e-9, abs=1e-6)
    assert infos[-1]["episode_raw_return"] == pytest.approx(raw.sum())
    assert infos[-1]["episode_shaped_return"] == pytest.approx(shaped.sum())


def test_shaping_telescopes_over_a_terminated_episode_and_rewards_progress():
    """The teacher delivers everything (termination). The same identity holds, and delivering raises Phi."""
    teacher = {}

    def policy(adapter, rng):
        if "t" not in teacher:
            teacher["t"] = rl_methods.make_teacher("deadline_aware")
            env = adapter.airlift_env
            teacher["t"].reset(env.observe(), env.observation_spaces, env.action_spaces, 0)
        return rl_methods.teacher_action(teacher["t"], adapter)

    phi0, raw, shaped, infos, (terminated, _) = _shaped_episode("tiny", 6, policy)
    assert terminated and infos[-1]["end_reason"] == "completed" and "time_limit_reached" not in infos[-1]
    assert _discounted(shaped, GAMMA) == pytest.approx(_discounted(raw, GAMMA) - phi0, rel=1e-9, abs=1e-6)
    # With the true terminal potential 0 the last step refunds the remaining potential: total shaping is positive.
    assert sum(i["shaping_reward"] for i in infos) > 0


def test_potential_counts_delivered_as_zero_and_missed_as_horizon(monkeypatch):
    adapter = rl_example.make_gym_env("tiny")
    adapter.reset(seed=3)
    env = adapter.airlift_env
    potential = rl_methods.CargoProgressPotential(env, weight=2.0)
    potential.reset()
    full = potential()
    assert full < 0
    # Every item counts at most max_cycles; a missed item counts exactly max_cycles (never less than when active).
    assert -2.0 * 300 * len(env.cargo) <= full
    monkeypatch.setattr(type(env), "cargo_missed", lambda self, c: True)
    monkeypatch.setattr(env, "state", lambda real=env.state: dict(real(), active_cargo=[]))
    assert potential() == pytest.approx(-2.0 * 300 * len(env.cargo))
    # Delivered (neither missed nor active) items count 0.
    monkeypatch.setattr(type(env), "cargo_missed", lambda self, c: False)
    assert potential() == 0


def test_time_limit_as_terminal_leaves_real_terminations_alone():
    env = rl_methods.TimeLimitAsTerminal(rl_example.make_gym_env("tiny"))
    env.reset(seed=4)
    for _ in range(299):
        _, _, terminated, truncated, info = env.step(env.unwrapped.keep_action())
        assert not (terminated or truncated) and "time_limit_reached" not in info
    _, _, terminated, truncated, info = env.step(env.unwrapped.keep_action())
    assert terminated and not truncated and info["time_limit_reached"] and info["end_reason"] == "truncated"


def test_seeded_resets_use_consecutive_seeds_and_explicit_seeds_win():
    env = rl_methods.SeededResets(rl_example.make_gym_env("tiny"), 10_000_000)
    env.reset()
    env.reset()
    assert env.last_seed == 10_000_001
    env.reset(seed=7)
    assert env.last_seed == 7
    reference = rl_example.make_gym_env("tiny")
    obs_a, _ = rl_methods.SeededResets(rl_example.make_gym_env("tiny"), 123).reset()
    obs_b, _ = reference.reset(seed=123)
    for key in obs_a:
        np.testing.assert_array_equal(obs_a[key], obs_b[key])


def test_demonstrations_record_only_the_learners_observations_and_replay_exactly():
    make = lambda: rl_methods.wrap_for_learning(rl_example.make_gym_env("tiny_2p"), gamma=GAMMA,
                                                time_limit_as_terminal=True, reset_seed_base=20_000_000)
    demos = rl_methods.collect_demonstrations(make, "deadline_aware", 2, GAMMA)
    adapter = rl_example.make_gym_env("tiny_2p")
    assert set(demos) == {"observations", "actions", "masks", "rewards", "returns", "decision", "episode_index",
                          "outcomes"}
    assert set(demos["observations"]) == set(adapter.observation_space.spaces)
    # Replaying the labels from the same seeds reproduces every stored observation and mask exactly, so the stored
    # observations are the adapter's own (no extra simulator state), and labels respect the masks.
    offsets = np.concatenate([[0], np.cumsum(adapter.action_space.nvec)[:-1]])
    for e in range(2):
        rows = np.flatnonzero(demos["episode_index"] == e)
        obs, _ = adapter.reset(seed=20_000_000 + e)
        for row in rows:
            for key, value in obs.items():
                np.testing.assert_array_equal(demos["observations"][key][row], value)
            np.testing.assert_array_equal(demos["masks"][row], adapter.action_masks())
            assert demos["masks"][row][offsets + demos["actions"][row]].all()
            obs, reward, terminated, truncated, _ = adapter.step(demos["actions"][row])
            assert reward == pytest.approx(demos["rewards"][row])
        assert terminated or truncated
    # Return-to-go: discounted, restarted at every episode, no bootstrap after the end.
    last = np.flatnonzero(demos["episode_index"] == 0)[-1]
    assert demos["returns"][last] == pytest.approx(demos["rewards"][last])
    assert demos["returns"][0] == pytest.approx(_discounted(demos["rewards"][:last + 1], GAMMA))


def test_teacher_through_the_adapter_reproduces_the_native_episode():
    """DeadlineAware's orders, encoded for the adapter, give exactly its native episode (so labels are faithful)."""
    from airlift.runner import run_episode
    for scenario in ("tiny", "tiny_2p"):
        demos = rl_methods.collect_demonstrations(
            lambda: rl_methods.wrap_for_learning(rl_example.make_gym_env(scenario), gamma=GAMMA,
                                                 reset_seed_base=4242), "deadline_aware", 1, GAMMA)
        env = rl_example.make_airlift_env(scenario)
        native = run_episode(env, rl_methods.make_teacher("deadline_aware"), env_seed=4242, solution_seed=0)
        assert demos["outcomes"][0]["score"] == pytest.approx(native["metrics"]["score"], abs=1e-12)
        assert len(demos["actions"]) == native["steps"]


def test_baseline_episodes_match_the_runner():
    from airlift.runner import run_episode
    for name in rl_example.BASELINES:
        ours = rl_example.run_baseline_episode("tiny", name, 31)
        env = rl_example.make_airlift_env("tiny")
        theirs = run_episode(env, rl_example.make_baseline(name), env_seed=31, solution_seed=0)
        assert ours["steps"] == theirs["steps"]
        assert ours["score"] == pytest.approx(theirs["metrics"]["score"], abs=1e-12)
        assert ours["delivered"] == theirs["cargo"]["delivered"]


def test_configuration_defaults_are_the_original_example():
    from train_rl import resolve_config, PRESETS
    vanilla = resolve_config()
    assert (vanilla["algo"], vanilla["n_steps"], vanilla["batch_size"], vanilla["learning_rate"], vanilla["gamma"],
            vanilla["ent_coef"], vanilla["shaping"], vanilla["teacher"]) == ("ppo", 512, 128, 3e-4, 0.99, 0.0, "none", None)
    assert not vanilla["time_limit_as_terminal"] and not vanilla["seeded_resets"]
    assert resolve_config("masked-ppo", gamma=0.9)["gamma"] == 0.9
    assert PRESETS["masked-ppo-shaped"]["shaping"] == "cargo-progress"
    with pytest.raises(ValueError, match="maskable_ppo"):
        resolve_config("bc-masked-ppo", algo="ppo")


def test_standalone_shaping_uses_terminal_time_limits():
    from train_rl import resolve_config
    assert resolve_config(shaping="cargo-progress")["time_limit_as_terminal"]
    with pytest.raises(ValueError, match="bootstrapping"):
        resolve_config("masked-ppo-shaped", time_limit_as_terminal=False)
    assert not resolve_config(shaping="none", time_limit_as_terminal=False)["time_limit_as_terminal"]


def test_training_uses_declared_seed_range_from_first_episode(tmp_path, monkeypatch):
    _sb3()
    import torch
    from train_rl import train, TRAIN_SEED_BASE, SEED_STRIDE
    seeds = []
    original = rl_methods.SeededResets.reset

    def record_reset(self, **kwargs):
        result = original(self, **kwargs)
        seeds.append(self.last_seed)
        return result

    monkeypatch.setattr(rl_methods.SeededResets, "reset", record_reset)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        record = train("tiny", None, 320, 2, str(tmp_path), preset="masked-ppo",
                       n_steps=32, batch_size=16, n_epochs=1)
    finally:
        torch.set_num_threads(threads)
    base = TRAIN_SEED_BASE + 2 * SEED_STRIDE
    assert len(seeds) >= 2
    assert seeds == list(range(base, base + len(seeds)))
    assert record["training_reset_seeds"] == "{} + episode index".format(base)


# ---------------------------------------------------------------------------------------------- with SB3

def _sb3():
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("sb3_contrib")


def test_behaviour_cloning_updates_parameters_and_fits_the_teacher():
    _sb3()
    import torch
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.wrappers import ActionMasker
    make = lambda base: rl_methods.wrap_for_learning(rl_example.make_gym_env("tiny"), gamma=GAMMA,
                                                     time_limit_as_terminal=True, reset_seed_base=base)
    demos = rl_methods.collect_demonstrations(lambda: make(20_000_000), "deadline_aware", 20, GAMMA)
    model = MaskablePPO("MultiInputPolicy", ActionMasker(make(0), lambda e: e.unwrapped.action_masks()), seed=0,
                        device="cpu")
    before = torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach().clone()
    ll_before = rl_methods.demonstration_log_likelihood(model.policy, demos)
    history = rl_methods.behaviour_clone(model, demos, epochs=15, seed=0)
    after = torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach()
    assert float((after - before).norm()) > 0
    assert rl_methods.demonstration_log_likelihood(model.policy, demos) > ll_before + 1.0
    assert history[-1]["policy_loss"] < history[0]["policy_loss"]


def test_preset_training_saves_bc_and_final_models_that_evaluate_repeatably(tmp_path):
    _sb3()
    from conftest import run_script
    out = tmp_path / "bc"
    proc = run_script("train_rl.py", "--preset", "bc-masked-ppo", "--timesteps", "2048", "--n-steps", "1024",
                      "--demo-episodes", "5", "--bc-epochs", "3", "--seed", "1", "--output-dir", out, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    record = json.loads((out / "training.json").read_text(encoding="utf-8"))
    assert record["preset"] == "bc-masked-ppo" and record["config"]["teacher"] == "deadline_aware"
    assert record["timesteps_done"] >= 2048 and record["parameter_change_l2"] > 0
    assert record["demonstrations"]["log_likelihood_after_bc"] > record["demonstrations"]["log_likelihood_before_bc"]
    assert record["demonstration_loss_updates"], "the imitation term was applied during PPO"
    assert record["training_reset_seeds"] == "10100000 + episode index"
    for name in ("model.zip", "model_bc.zip", "demonstrations.npz", "monitor.csv"):
        assert (out / name).is_file()
    results = []
    for i in range(2):
        path = tmp_path / "eval{}.json".format(i)
        proc = run_script("evaluate_rl.py", "--model", out / "model_bc.zip", "--seeds", "600001-600002",
                          "--baselines", "deadline_aware", "--output", path, cwd=tmp_path)
        assert proc.returncode == 0, proc.stderr
        results.append(json.loads(path.read_text(encoding="utf-8")))
    assert results[0]["episodes"] == results[1]["episodes"]
    assert [e["seed"] for e in results[0]["baselines"]["deadline_aware"]] == [600001, 600002]


def test_shaped_training_reports_raw_and_shaped_returns(tmp_path):
    _sb3()
    from conftest import run_script
    out = tmp_path / "shaped"
    proc = run_script("train_rl.py", "--preset", "masked-ppo-shaped", "--timesteps", "1024", "--n-steps", "512",
                      "--output-dir", out, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    header = (out / "monitor.csv").read_text(encoding="utf-8").splitlines()[1]
    assert header.split(",")[:4] == ["r", "l", "t", "episode_raw_return"]
    path = tmp_path / "eval.json"
    proc = run_script("evaluate_rl.py", "--model", out / "model.zip", "--seeds", "600001", "--output", path,
                      cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    episode = json.loads(path.read_text(encoding="utf-8"))["episodes"][0]
    assert "shaped_return" in episode and "return" in episode and episode["return"] <= 0


def test_incompatible_models_are_refused(tmp_path):
    _sb3()
    from conftest import run_script
    out = tmp_path / "m"
    assert run_script("train_rl.py", "--algo", "maskable_ppo", "--timesteps", "256", "--n-steps", "128",
                      "--batch-size", "64", "--output-dir", out, cwd=tmp_path).returncode == 0
    record_path = out / "training.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["scenario"] = "tiny_2p"  # different numbers of planes, airports and cargo slots
    record_path.write_text(json.dumps(record), encoding="utf-8")
    proc = run_script("evaluate_rl.py", "--model", out / "model.zip", "--seeds", "600001", cwd=tmp_path)
    assert proc.returncode != 0 and "Incompatible model" in proc.stderr
    record["scenario"] = "tiny"
    record["observation_version"] = "airlift-centralized-v0"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    proc = run_script("evaluate_rl.py", "--model", out / "model.zip", "--seeds", "600001", cwd=tmp_path)
    assert proc.returncode != 0 and "observation version" in proc.stderr
