"""Game logic behind ui.py (no window code here, so it can be unit tested).

A GameSession is one wildfire game: the fire follows the TRUE environment, the agent plans
with the BELIEVED one (they differ when you pick a wrong believed wind or spread). It uses the
same seed protocol as wildfire.simulate.run_episode, so a game with seed s reproduces exactly
the episode that run_episode(env, agent, s) plays.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .agents import GreedyAgent, NearestFrontAgent, NoOpAgent, RandomAgent
from .config import B, U, X, make_config
from .env import WildfireEnv
from .exact_solver import ExactAgent, ExactSolver
from .mcts import MCTSAgent
from .robustness import paired_delta, run_mismatch_scenario

AGENT_NAMES = ["NoOp", "B0 Random", "B1 Nearest", "B2 Greedy", "MCTS", "Exact", "You"]
WIND_CHOICES = ["none", "N", "E", "S", "W"]
WIND_ARROWS = {"none": "no wind", "N": "N \u2191", "E": "E \u2192", "S": "S \u2193", "W": "W \u2190"}
EXACT_MAX_CELLS = 12                       # the exact solver is only practical on 3x3 and 3x4
BASE_P = (0.6, 0.45, 0.3)                  # grass, shrub, forest


def wind_value(w):
    return None if w in (None, "none") else w


def build_env(rows, cols, vegetation, veg_seed, wind, p_scale=1.0, k=1, lam=0.2) -> WildfireEnv:
    """An environment; p_scale multiplies every spread probability (capped at 0.95)."""
    p = tuple(min(0.95, v * p_scale) for v in BASE_P)
    return WildfireEnv(make_config(rows, cols, vegetation, veg_seed=veg_seed, wind=wind_value(wind),
                                   p_veg=p, k=k, lam=lam))


def make_agent(name: str, rollouts: int, env: WildfireEnv):
    """Build the agent called `name` for the environment it will plan with (None = human)."""
    if name == "NoOp":
        return NoOpAgent()
    if name == "B0 Random":
        return RandomAgent()
    if name == "B1 Nearest":
        return NearestFrontAgent()
    if name == "B2 Greedy":
        return GreedyAgent()
    if name == "MCTS":
        return MCTSAgent(n_rollouts=int(rollouts), rollout_policy="nearest")
    if name == "Exact":
        if env.n > EXACT_MAX_CELLS:
            raise ValueError(f"The exact solver needs at most {EXACT_MAX_CELLS} cells (3x3 or 3x4).")
        return ExactAgent(ExactSolver(env))
    if name == "You":
        return None
    raise ValueError(f"Unknown agent: {name}")


class GameSession:
    def __init__(self, rows=5, cols=5, vegetation="mixed", veg_seed=0, true_wind="E",
                 believed_wind="same", believed_scale=1.0, lam=0.2, k=1,
                 agent="B2 Greedy", rollouts=100, seed=0):
        if not (2 <= rows <= 8 and 2 <= cols <= 8):
            raise ValueError("Grid size must be between 2 and 8.")
        self.rows, self.cols, self.agent_name, self.k = rows, cols, agent, k
        self.true_wind = true_wind
        self.believed_wind = true_wind if believed_wind == "same" else believed_wind
        self.believed_scale = believed_scale
        self.true_env = build_env(rows, cols, vegetation, veg_seed, true_wind, 1.0, k, lam)
        self.believed_env = build_env(rows, cols, vegetation, veg_seed, self.believed_wind,
                                      believed_scale, k, lam)
        self.agent = make_agent(agent, rollouts, self.believed_env)
        self.seed = int(seed)
        self.reset()

    # ------------------------------------------------------------------ state
    @property
    def n(self) -> int:
        return self.true_env.n

    @property
    def cell_veg(self):
        """Vegetation of every cell (0 grass, 1 shrub, 2 forest), in flat cell order."""
        return self.true_env.veg

    @property
    def mismatch(self) -> bool:
        return (wind_value(self.believed_wind) != wind_value(self.true_wind)
                or abs(self.believed_scale - 1.0) > 1e-9)

    @property
    def done(self) -> bool:
        return self.true_env.is_terminal(self.state)

    @property
    def burnt(self) -> int:
        """Cells that are burning or burnt."""
        return sum(1 for v in self.state if v in (B, X))

    @property
    def saved(self) -> int:
        return self.n - self.burnt

    @property
    def needed(self) -> int:
        """Firebreaks a human must place this turn."""
        return min(self.k, self.state.count(U))

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        env_seq, agent_seq = np.random.SeedSequence(self.seed).spawn(2)
        self.env_rng = np.random.default_rng(env_seq)
        self.agent_rng = np.random.default_rng(agent_seq)
        self.state = self.true_env.reset(seed=self.seed)
        self.turn, self.total, self.firebreaks = 0, 0.0, 0
        self.last_action = ()

    # ------------------------------------------------------------------ play
    def step(self, action: Optional[Sequence[int]] = None) -> dict:
        """Play one turn. The agent chooses unless `action` is given (the human player)."""
        if self.done:
            raise RuntimeError("The fire is already out.")
        if action is None:
            if self.agent is None:
                raise ValueError("You are the fire chief: give an action.")
            action = self.agent.select_action(self.state, self.believed_env, self.agent_rng)
        action = tuple(sorted(int(c) for c in action))
        self.state, reward, _ = self.true_env.step(self.state, action, self.env_rng)
        self.turn += 1
        self.total += reward
        self.firebreaks += len(action)
        self.last_action = action
        return {"action": action, "reward": reward}

    # ------------------------------------------------------------------ batch
    def compare(self, n_episodes: int, agent_names: Sequence[str], rollouts: int = 100) -> List[dict]:
        """Run the agents on seeds 0..n-1 with the current belief and with the correct belief."""
        seeds = list(range(n_episodes))
        facs = {a: (lambda e, a=a: make_agent(a, rollouts, e)) for a in agent_names}
        t_ok, s_ok = run_mismatch_scenario("ui__correct", self.true_env, self.true_env, facs, seeds)
        if self.mismatch:
            t_bad, s_bad = run_mismatch_scenario("ui__belief", self.true_env, self.believed_env, facs, seeds)
            deltas = {d["agent"]: d for d in paired_delta(t_ok + t_bad, "ui__belief", "ui__correct")}
        else:
            s_bad, deltas = s_ok, {}
        rows = []
        for ok, bad in zip(s_ok, s_bad):
            d = deltas.get(ok.agent)
            rows.append(dict(agent=ok.agent, correct=ok.return_mean, correct_ci=ok.return_ci,
                             belief=bad.return_mean, belief_ci=bad.return_ci,
                             delta=d["delta_mean"] if d else 0.0, delta_ci=d["delta_ci"] if d else 0.0,
                             saved=bad.saved_mean, firebreaks=bad.firebreaks_mean,
                             ms=bad.time_per_decision_ms_mean))
        return rows
