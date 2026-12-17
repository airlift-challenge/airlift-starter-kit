"""Learning aids for the RL example: training-episode seeding, potential-based reward shaping, time-limit
handling, teacher demonstrations and behaviour cloning.

Everything here is opt-in (``train_rl.py`` without these options trains exactly as before) and changes only
what the *learner* is given. The simulator's dynamics, native rewards and score are never changed; evaluation
(``evaluate_rl.py``) always reports the native score, cargo outcome and the adapter's raw return.

* :class:`SeededResets` resets training episode ``i`` with seed ``base + i``, so training scenarios are
  reproducible and provably disjoint from evaluation seed ranges.
* :class:`PotentialShaping` adds ``F = gamma * Phi(s') - Phi(s)`` (Ng, Harada and Russell, 1999) with
  ``Phi = 0`` once the episode has ended (terminated *or* truncated). Over an episode of length ``T`` the shaped
  discounted return is the raw discounted return minus ``Phi(s_0)``, which does not depend on the policy, so the
  learner's discounted objective ranks policies exactly as without shaping. That is all it guarantees: it does
  not make the discounted objective equal to the native score, and it does not make PPO with function
  approximation behave the same (that is the point of shaping).
* :class:`TimeLimitAsTerminal` reports reaching ``max_cycles`` as a termination to the learner. In Airlift the
  step limit is part of the task (the score is taken there) and the observation contains ``t / max_cycles``, so
  the value after the limit is zero (Pardo et al., 2018, case "time limits part of the task"). Without it,
  Stable-Baselines3 bootstraps from the critic's value of the final state at every truncation.
* :func:`collect_demonstrations` runs an observation-only teacher (``DeadlineAware`` uses only the native
  observations it is given) and records the adapter observation the learner would see, the action mask and the
  *effective* teacher action (parts the adapter would drop are zeroed). Nothing else from the simulator is stored.
* :func:`behaviour_clone` pre-trains a MaskablePPO policy (masked cross-entropy) and its critic (discounted
  return-to-go of the demonstrations); :class:`DemonstrationLossCallback` keeps a decaying behaviour-cloning term
  during PPO, after Rajeswaran et al. (2018, "DAPG"), applied as separate gradient steps between PPO updates.

The ``tiny``-scale defaults were chosen for this example; see README.md, "Reinforcement learning".
"""
import numpy as np
import gymnasium

from airlift.envs.airport import NOAIRPORT_ID

SHAPING_CHOICES = ("none", "cargo-progress")
TEACHERS = ("deadline_aware",)


# ---------------------------------------------------------------------------------------------- wrappers

class SeededResets(gymnasium.Wrapper):
    """Reset episode ``i`` (counting from 0) with seed ``base + i``; an explicit ``reset(seed=...)`` wins."""

    def __init__(self, env, base):
        super().__init__(env)
        self.base = int(base)
        self.episodes = 0

    def reset(self, *, seed=None, options=None):
        if seed is None:
            seed = self.base + self.episodes
        self.episodes += 1
        self.last_seed = seed
        return self.env.reset(seed=seed, options=options)


class CargoProgressPotential:
    """``Phi(s) = -weight * sum over the episode's cargo of the estimated steps until it is delivered``.

    Computed from the simulator state (as rewards are), with nominal route times: a flight costs its route time
    plus one take-off step, and every stop costs the airport's processing time plus two steps. Per item:

    * delivered: 0; missed: ``max_cycles`` (fixed, so missing an item is never rewarded by the potential);
    * on a plane: the plane's remaining flight (if flying) plus the shortest time from where it is or lands to
      the destination, plus one stop to unload;
    * waiting at an airport: the shortest time for any plane to reach it (not before its pickup time), one stop
      to load, the shortest time to the destination and one stop to unload.

    Unreachable legs count ``max_cycles``. Items that have not been generated yet do not count, so a new dynamic
    item lowers ``Phi``; this is still a function of the state and keeps the shaping potential-based.
    """

    def __init__(self, airlift_env, weight=1.0):
        self.env = airlift_env
        self.weight = float(weight)
        self._dist = None

    def reset(self):
        import networkx as nx
        state = self.env.state()
        self.horizon = float(self.env.world_generator.max_cycles)
        self._dist = {}
        for type_id, graph in state["route_map"].items():
            weighted = nx.DiGraph()
            weighted.add_nodes_from(graph.nodes)
            for u, v, d in graph.edges(data=True):
                weighted.add_edge(u, v, w=d["time"] + 1 + self._stop(graph, v))
            self._dist[type_id] = dict(nx.all_pairs_dijkstra_path_length(weighted, weight="w"))

    @staticmethod
    def _stop(graph, airport):
        return graph.nodes[airport]["processing_time"] + 2

    def _d(self, type_id, a, b):
        if a == b:
            return 0.0
        return float(self._dist[type_id].get(a, {}).get(b, self.horizon))

    def __call__(self):
        env = self.env
        state = env.state()
        hidden = env.transition_state()
        t = state["time_step"]
        any_graph = next(iter(state["route_map"].values()))
        planes = []
        holder = {}
        for agent, a_obs in state["agents"].items():
            a_hidden = hidden["agents"][agent]
            remaining = a_hidden["flight_steps_remaining"]
            if remaining is not None and a_obs["destination"] != NOAIRPORT_ID:
                at, lead = a_obs["destination"], remaining + self._stop(any_graph, a_obs["destination"])
            else:
                at, lead = a_obs["current_airport"], 0.0
            planes.append((a_obs["plane_type"], at, lead, a_obs["max_weight"]))
            for c in list(a_obs["cargo_onboard"]) + list(a_hidden["cargo_being_loaded"]) + \
                    list(a_hidden["cargo_being_unloaded"]):
                holder[c] = len(planes) - 1
        # Missed items count max_cycles each; delivered items count 0; active items (released or not) below.
        total = self.horizon * sum(1 for cargo in env.cargo if env.cargo_missed(cargo))
        for cargo in state["active_cargo"]:
            unload = self._stop(any_graph, cargo.destination)
            if cargo.id in holder:
                type_id, at, lead, _ = planes[holder[cargo.id]]
                rem = lead + self._d(type_id, at, cargo.destination) + unload
            elif cargo.location != NOAIRPORT_ID:
                rem = self.horizon
                for type_id, at, lead, max_weight in planes:
                    if cargo.weight > max_weight:
                        continue
                    reach = max(lead + self._d(type_id, at, cargo.location), cargo.earliest_pickup_time - t)
                    rem = min(rem, reach + self._stop(any_graph, cargo.location)
                              + self._d(type_id, cargo.location, cargo.destination) + unload)
            else:  # neither at an airport nor held by a plane (not expected)
                rem = self.horizon
            total += min(rem, self.horizon)
        return -self.weight * total


class PotentialShaping(gymnasium.Wrapper):
    """Adds ``gamma * Phi(s') - Phi(s)`` to the reward, with ``Phi = 0`` after the last step of an episode.

    ``info`` gets ``raw_reward`` and ``shaping_reward`` every step, and ``episode_raw_return`` and
    ``episode_shaped_return`` (undiscounted sums) at the end of an episode. ``gamma`` must be the learner's
    discount factor, otherwise the shaping is not potential-based for the objective being optimised.
    """

    def __init__(self, env, potential_factory, gamma):
        super().__init__(env)
        if not 0.0 < gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        self.gamma = float(gamma)
        self.potential = potential_factory(env.unwrapped.airlift_env)
        self._phi = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.potential.reset()
        self._phi = self.potential()
        self._raw = 0.0
        self._shaped = 0.0
        self.initial_potential = self._phi
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        phi_next = 0.0 if (terminated or truncated) else self.potential()
        shaping = self.gamma * phi_next - self._phi
        self._phi = phi_next
        shaped = float(reward) + shaping
        self._raw += float(reward)
        self._shaped += shaped
        info = dict(info, raw_reward=float(reward), shaping_reward=float(shaping))
        if terminated or truncated:
            info.update(episode_raw_return=self._raw, episode_shaped_return=self._shaped)
        return obs, shaped, terminated, truncated, info


class TimeLimitAsTerminal(gymnasium.Wrapper):
    """Report ``truncated`` as ``terminated`` to the learner (and ``info["time_limit_reached"] = True``)."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if truncated:
            info = dict(info, time_limit_reached=True)
            terminated, truncated = True, False
        return obs, reward, terminated, truncated, info


class EpisodeOutcome(gymnasium.Wrapper):
    """At the end of an episode add the native outcome to ``info`` (for ``Monitor(info_keywords=...)``)."""

    KEYS = ("episode_raw_return", "delivered", "delivered_on_time", "missed", "pending", "score")

    def reset(self, **kwargs):
        self._raw = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._raw += float(info.get("raw_reward", reward))
        if terminated or truncated:
            import rl_example
            outcome = rl_example.episode_outcome(self.env.unwrapped.airlift_env)
            info = dict(info, **{k: outcome[k] for k in self.KEYS[1:]})
            info.setdefault("episode_raw_return", self._raw)
        return obs, reward, terminated, truncated, info


def make_potential_factory(shaping, weight):
    if shaping == "none":
        return None
    if shaping == "cargo-progress":
        return lambda airlift_env: CargoProgressPotential(airlift_env, weight=weight)
    raise ValueError("Unknown shaping {!r}; choose from {}".format(shaping, ", ".join(SHAPING_CHOICES)))


def wrap_for_learning(gym_env, *, gamma, shaping="none", shaping_weight=1.0, time_limit_as_terminal=False,
                      reset_seed_base=None):
    """The wrappers between the adapter and the learner, innermost first."""
    env = gym_env
    if reset_seed_base is not None:
        env = SeededResets(env, reset_seed_base)
    factory = make_potential_factory(shaping, shaping_weight)
    if factory is not None:
        env = PotentialShaping(env, factory, gamma)
    if time_limit_as_terminal:
        env = TimeLimitAsTerminal(env)
    return EpisodeOutcome(env)


# ---------------------------------------------------------------------------------------------- demonstrations

def effective_action(action, mask, nvec, plane_width):
    """The action the adapter would carry out: masked values become 0, and so does every component of a
    plane whose ``issue`` is 0 (or not allowed). Joint limits (``capacity``, ``claimed``) are not applied."""
    action = np.asarray(action, dtype=np.int64).copy()
    offsets = np.concatenate([[0], np.cumsum(nvec)[:-1]])
    for i, value in enumerate(action):
        if not mask[offsets[i] + value]:
            action[i] = 0
    for start in range(0, len(action), plane_width):
        if action[start] == 0:
            action[start:start + plane_width] = 0
    return action


def make_teacher(name):
    if name == "deadline_aware":
        from airlift.solutions.deadline_aware import DeadlineAware
        return DeadlineAware()
    raise ValueError("Unknown teacher {!r}; choose from {}".format(name, ", ".join(TEACHERS)))


def teacher_action(teacher, adapter, infos=None):
    """Ask the teacher for orders from the native observations and encode them for the adapter."""
    env = adapter.airlift_env
    orders = teacher.policies(env.observe(), env.dones, infos=infos)
    encoded = {}
    for agent, order in orders.items():
        if order is None:
            continue
        encoded[agent] = {"destination": order["destination"], "load": list(order["cargo_to_load"]),
                          "unload": list(order["cargo_to_unload"])}
    return adapter.encode_action(encoded)


def collect_demonstrations(make_env, teacher_name, episodes, gamma, teacher_seed=0):
    """Run the teacher for ``episodes`` episodes of ``make_env()`` (a learner-wrapped adapter, reset with its own
    seeds) and return arrays: observations (dict), effective actions, masks, learner rewards, return-to-go
    (discounted with ``gamma``, no bootstrap after the end), a decision flag and per-episode outcomes."""
    env = make_env()
    adapter = env.unwrapped
    plane_width = 2 + 2 * adapter.n_cargo
    nvec = adapter.action_space.nvec
    issue_offsets = _issue_offsets(nvec, plane_width)
    obs_lists = {k: [] for k in adapter.observation_space.spaces}
    actions, masks, rewards, decision, episode_index, outcomes = [], [], [], [], [], []
    for e in range(episodes):
        obs, info = env.reset()
        teacher = make_teacher(teacher_name)
        native = adapter.airlift_env
        teacher.reset(native.observe(), native.observation_spaces, native.action_spaces, teacher_seed)
        native_infos = None
        while True:
            mask = adapter.action_masks()
            label = effective_action(teacher_action(teacher, adapter, native_infos), mask, nvec, plane_width)
            for k in obs_lists:
                obs_lists[k].append(obs[k])
            actions.append(label)
            masks.append(mask)
            decision.append(any(mask[o + 1] for o in issue_offsets))
            episode_index.append(e)
            obs, reward, terminated, truncated, info = env.step(label)
            native_infos = native.info
            rewards.append(float(reward))
            if terminated or truncated:
                outcomes.append(dict({k: info.get(k) for k in EpisodeOutcome.KEYS}, seed=_last_seed(env)))
                break
    rewards = np.asarray(rewards, dtype=np.float64)
    episode_index = np.asarray(episode_index)
    returns = np.zeros_like(rewards)
    running = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        if i == len(rewards) - 1 or episode_index[i + 1] != episode_index[i]:
            running = 0.0
        running = rewards[i] + gamma * running
        returns[i] = running
    env.close()
    return {"observations": {k: np.asarray(v, dtype=np.float32) for k, v in obs_lists.items()},
            "actions": np.asarray(actions, dtype=np.int64), "masks": np.asarray(masks, dtype=bool),
            "rewards": rewards, "returns": returns, "decision": np.asarray(decision, dtype=bool),
            "episode_index": episode_index, "outcomes": outcomes}


def _issue_offsets(nvec, plane_width):
    offsets = np.concatenate([[0], np.cumsum(nvec)[:-1]])
    return [int(offsets[n * plane_width]) for n in range(len(nvec) // plane_width)]


def _last_seed(env):
    while env is not None:
        if isinstance(env, SeededResets):
            return env.last_seed
        env = getattr(env, "env", None)
    return None


def save_demonstrations(path, demos):
    arrays = {"obs__" + k: v for k, v in demos["observations"].items()}
    arrays.update({k: demos[k] for k in ("actions", "masks", "rewards", "returns", "decision", "episode_index")})
    with open(path, "xb") as f:
        np.savez_compressed(f, **arrays)


def load_demonstrations(path):
    with np.load(path) as data:
        demos = {"observations": {k[5:]: data[k] for k in data.files if k.startswith("obs__")}}
        demos.update({k: data[k] for k in ("actions", "masks", "rewards", "returns", "decision", "episode_index")})
    return demos


# ---------------------------------------------------------------------------------------------- behaviour cloning

def _batch(policy, demos, idx):
    import torch as th
    obs = {k: th.as_tensor(v[idx], device=policy.device) for k, v in demos["observations"].items()}
    actions = th.as_tensor(demos["actions"][idx], device=policy.device)
    return obs, actions, demos["masks"][idx]


def demonstration_log_likelihood(policy, demos, idx=None):
    """Mean masked log-likelihood of the demonstrated actions at decision steps (no gradient)."""
    import torch as th
    idx = np.flatnonzero(demos["decision"]) if idx is None else idx
    with th.no_grad():
        obs, actions, masks = _batch(policy, demos, idx)
        _, log_prob, _ = policy.evaluate_actions(obs, actions, action_masks=masks)
    return float(log_prob.mean())


def behaviour_clone(model, demos, epochs, batch_size=256, learning_rate=1e-3, value_coef=0.5, seed=0):
    """Pre-train ``model.policy`` (a MaskablePPO policy) on demonstrations: masked cross-entropy of the actions at
    decision steps plus ``value_coef`` times the squared error of the critic against the return-to-go at every
    step. Returns per-epoch statistics."""
    import torch as th
    policy = model.policy
    optimizer = th.optim.Adam(policy.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    n = len(demos["actions"])
    returns = th.as_tensor(demos["returns"], dtype=th.float32, device=policy.device)
    decision = th.as_tensor(demos["decision"], device=policy.device)
    history = []
    policy.set_training_mode(True)
    for epoch in range(epochs):
        order = rng.permutation(n)
        totals = {"policy_loss": 0.0, "value_loss": 0.0, "batches": 0}
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            obs, actions, masks = _batch(policy, demos, idx)
            values, log_prob, _ = policy.evaluate_actions(obs, actions, action_masks=masks)
            d = decision[idx]
            policy_loss = -(log_prob * d).sum() / d.sum().clamp(min=1)
            value_loss = th.nn.functional.mse_loss(values.flatten(), returns[idx])
            loss = policy_loss + value_coef * value_loss
            optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            totals["policy_loss"] += policy_loss.item()
            totals["value_loss"] += value_loss.item()
            totals["batches"] += 1
        history.append({"epoch": epoch, "policy_loss": totals["policy_loss"] / totals["batches"],
                        "value_loss": totals["value_loss"] / totals["batches"]})
    policy.set_training_mode(False)
    return history


def make_demonstration_callback(demos, weight, decay, steps_per_update=4, batch_size=256, learning_rate=3e-4,
                                seed=0):
    """A Stable-Baselines3 callback that, before every rollout after the first, takes ``steps_per_update``
    behaviour-cloning gradient steps on the policy with loss ``weight * decay**k * (-log-likelihood)`` (``k`` =
    number of PPO updates so far). A separate optimiser is used so PPO's optimiser state is untouched."""
    import torch as th
    from stable_baselines3.common.callbacks import BaseCallback

    class DemonstrationLossCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.updates = 0
            self.history = []
            self._rng = np.random.default_rng(seed)
            self._decisions = np.flatnonzero(demos["decision"])

        def _on_training_start(self):
            self._optimizer = th.optim.Adam(self.model.policy.parameters(), lr=learning_rate)

        def _on_rollout_start(self):
            if self.model._n_updates == 0:
                return
            k = self.updates
            self.updates += 1
            w = weight * decay ** k
            if w < 1e-4 or len(self._decisions) == 0:
                return
            policy = self.model.policy
            policy.set_training_mode(True)
            losses = []
            for _ in range(steps_per_update):
                idx = self._rng.choice(self._decisions, size=min(batch_size, len(self._decisions)), replace=False)
                obs, actions, masks = _batch(policy, demos, idx)
                _, log_prob, _ = policy.evaluate_actions(obs, actions, action_masks=masks)
                loss = -w * log_prob.mean()
                self._optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                self._optimizer.step()
                losses.append(loss.item())
            policy.set_training_mode(False)
            self.history.append({"update": k, "weight": w, "loss": float(np.mean(losses))})

        def _on_step(self):
            return True

    return DemonstrationLossCallback()


def discounted_return(rewards, gamma):
    total = 0.0
    for r in reversed(list(rewards)):
        total = r + gamma * total
    return total

