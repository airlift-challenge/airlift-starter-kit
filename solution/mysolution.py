"""Your Airlift solution. Edit this file.

``MySolution`` starts as the simulator's ``DeadlineAware`` reference policy, so it
already delivers cargo, and gives you one place to change its decisions:
:meth:`MySolution.adjust_actions`. You can also replace :meth:`MySolution.policies`
entirely; the only contract is the one below.

The contract (what the runner and the evaluators expect)
--------------------------------------------------------
* ``reset(obs, observation_spaces=None, action_spaces=None, seed=None)`` is called
  once at the start of every episode. The evaluators pass ``None`` for both spaces;
  ``airlift.runner.run_episode`` passes the real ones. Re-create all per-episode
  state here and seed every random generator from ``seed`` (``self._np_random``
  is seeded for you by ``Solution.reset``).
* ``policies(obs, dones, infos=None)`` is called exactly once per environment step
  and returns ``{agent_id: action_or_None}``. ``infos`` is ``None`` on the first
  step; afterwards it maps each agent to a dict whose ``"warnings"`` list explains
  any part of the current orders the environment could not carry out (the
  evaluators also add ``"timeout"``). Treat it as optional. Because orders persist
  (see below), a warning can concern an order sent earlier: for example a stored
  take-off whose route has since been disrupted.
* Use only what the observations contain. Do not reach into the environment object.

``None`` versus a no-op versus persistent orders
------------------------------------------------
Orders persist: an action is stored as the plane's ``next_action`` and carried out
over the following steps (load/unload while processing, then take off).

* ``None`` (or leaving the agent out of the dict) means *keep the current orders*.
  Use it for planes that are flying, processing, or already have the orders you want.
* ``ActionHelper.noop_action()`` *replaces* the orders with "stay here, load nothing,
  unload nothing". Sending it to a plane that is waiting to take off cancels that
  take-off.
* A ``priority`` of ``None`` keeps the plane's current queue priority.

Global observations and the live route graphs
---------------------------------------------
``obs[agent]["globalstate"]`` is the same dictionary for every agent: all active
cargo (``active_cargo``), new cargo this step (``event_new_cargo``), every agent's
state (``agents``), scenario constants (``scenario_info``) and the current step
(``time_step``). Each step builds new dictionaries and lists, except
``globalstate["route_map"]``: those NetworkX graphs (one per plane type, with
per-route ``cost``, ``time``, ``route_available`` and malfunction countdown ``mal``)
are updated *in place*. Treat them as read-only, and use ``graph.copy()`` if you
want to keep a snapshot from an earlier step.
"""
from airlift.solutions.deadline_aware import DeadlineAware


class MySolution(DeadlineAware):
    """The starter solution: ``DeadlineAware`` plus a customisation hook.

    ``DeadlineAware`` (in ``airlift/solutions/deadline_aware.py`` of the simulator)
    assigns each idle plane the most urgent cargo it can still deliver before the
    hard deadline, using a travel-time model that waits out route disruptions. Its
    module docstring lists its rules and limitations; reading it is the quickest way
    to see where a better policy could gain.

    Keep the class name: the evaluation scripts import ``solution.mysolution.MySolution``.
    """

    def __init__(self):
        super().__init__()
        self.warnings_seen = 0

    def reset(self, obs, observation_spaces=None, action_spaces=None, seed=None):
        super().reset(obs, observation_spaces, action_spaces, seed)
        self.warnings_seen = 0

    def policies(self, obs, dones, infos=None):
        if infos:
            # Count rejected actions; useful while debugging adjust_actions().
            self.warnings_seen += sum(len(info.get("warnings", ())) for info in infos.values())
        actions = super().policies(obs, dones, infos)
        return self.adjust_actions(obs, dones, actions)

    def adjust_actions(self, obs, dones, actions):
        """Customisation hook: change the reference policy's actions here.

        :parameter obs: this step's observations, ``{agent_id: observation}``.
        :parameter dones: ``{agent_id: bool}``.
        :parameter actions: the actions ``DeadlineAware`` chose. ``None`` for a plane
            means "keep the current orders" (it is flying, processing, or already has
            orders).
        :return: the actions to send to the environment.

        The default returns ``actions`` unchanged. Note that ``DeadlineAware`` keeps
        its own record of which plane is assigned which cargo (``self.claims``); if you
        send a plane somewhere else, that cargo stays assigned to it until the claim
        is released (delivered, missed, or no longer reachable in time).
        """
        return actions
