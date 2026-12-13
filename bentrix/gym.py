"""**The Gym**: a Gymnasium environment over a Bentrix workbench.

**The environment is Bentrix's, in Rust** (``env_make``, ``env_reset``, ``env_step`` …), so every language reaches the same one, and ``TradingEnv``
here is its client: through your own process's engine (``bentrix.local``) or through a running
Bentrix (``bentrix.live.Remote``), whichever ``local`` is. What it computes is the Rust module's
(``crates/bentrix-shell/src/agenttools/env.rs``); its doc is the reference, in brief:

- **Contract** — Gymnasium's: ``reset(seed, options) -> (obs, info)``; ``step(a) -> (obs, reward,
  terminated, truncated, info)``. ``terminated`` only for ruin (equity at or below ``ruin`` of the
  opening equity); ``truncated`` for the end of the episode or of the tape.
- **Observation** — a ``Dict``: ``market`` (the last ``window`` closed candles' open, high, low and
  close as log ratios to the last close) and ``account`` (the position's side, the equity's log ratio
  to the episode's start, the open profit over the opening equity). ``gymnasium.wrappers.
  FlattenObservation`` makes it a vector for SB3 or CleanRL. **Leakage is impossible by the cursor**:
  only candles closed at or before it are read.
- **Actions** — ``discrete`` (0 flat, 1 long, 2 short), ``continuous`` (a target in [-1, 1]: its sign
  the side, its size the share of ``lots``; under ``deadband`` flat) or ``order`` (a ``Dict`` of
  ``side``, ``size``, and ``stop`` and ``target`` in points from the entry quote, 0 for none). An
  order the venue refuses is **refused with its reason in ``info["refused"]``, never clipped into
  another**.
- **Participation** (optional, and a model) — ``participation`` caps an order's units at that share of
  the last closed candle's volume column (a tick count where a recording has no traded units, which
  makes the cap arithmetic, not a market fact); ``impact`` charges the reward, never the ledger.
- **Rewards** — named, versioned plugins (``REWARDS``): ``pnl@1``, ``log_return@1``, ``dsr@1``,
  ``dsr_dd_penalty@1`` (the default), ``cvar_lagrangian@1``, ``cost_aware_vol_scaled@1``, and two
  **product hypotheses**, ``rule_adherence@1`` and ``risk_budget@1``. Never on a human surface.
- **Episodes** — ``tape``, ``window`` (``episode_bars`` candles from a start the seed draws, a pure
  function of ``(seed, episode index)``) and ``session`` (one day); ``growing(first, last, over)`` a
  curriculum of lengthening window episodes. A ``sampler`` of your own (a callable of the episode
  index, a ``Draw`` and the environment, answering a start and a length) is run here and its choice
  handed over.
- **Determinism** — equal seeds and actions give an equal ``info["ledger_hash"]``; a reset undoes the
  previous episode's deals.
- **Evaluation** — ``evaluate`` runs a policy over ten seeds by default and reports the interquartile
  mean with a bootstrap interval (``iqm``). It runs your policy, so it lives with you.
- **The generator's truth** (a scenario market of a laboratory's replay) — ``observe_truth`` names what of it the
  observation holds, as a ``truth`` vector read strictly before each close: ``regime``, ``noise_volatility``,
  ``acting``, ``events``.
- **A curriculum** — ``CurriculumEnv`` plays one episode of generated markets per ``reset``, served by a curriculum
  session's policy and scored by your ``score``; ``worker_seed`` and ``CurriculumMaker`` give each worker of a
  ``bentrix.pool.pool`` a session of its own.
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from bentrix.local import Local

try:  # Gymnasium is optional: without it the class keeps the same contract.
    import gymnasium as _gym
    from gymnasium import spaces as _spaces

    _Base = _gym.Env
except ImportError:  # pragma: no cover - exercised where Gymnasium is absent
    _gym = None
    _spaces = None
    _Base = object

from bentrix.rewards import PRODUCT_HYPOTHESES, REWARDS  # noqa: E402  (one list, the rewards module's)
EPISODES = ("tape", "window", "session")
ACTIONS = ("discrete", "continuous", "order")
DAY_MS = 86_400_000
_MASK = (1 << 64) - 1


def _mix(z: int) -> int:
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
    return z ^ (z >> 31)


class Draw:
    """**An episode's draws, a pure function of ``(seed, episode index)``** — SplitMix64, the Rust
    environment's own (``env.rs``'s ``Draw``), for a sampler of your own. ``randrange(n)`` as
    ``random.Random``'s."""

    def __init__(self, seed: int, index: int):
        self.state = _mix((seed & _MASK) ^ ((index * 0x9E3779B97F4A7C15) & _MASK))

    def randrange(self, n: int) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & _MASK
        return _mix(self.state) % n


_UNIT_MS = {"S": 1_000, "M": 60_000, "H": 3_600_000, "D": DAY_MS, "W": 7 * DAY_MS}


def interval_ms(label: str) -> int:
    """An interval's length in ms (``M1``, ``H4``, ``D1``, ``W1``, a seconds interval ``S30``) — the
    engine's own reading where the extension module is present, the same table without it; ``0`` for
    one with no fixed length (``MN1``)."""
    try:
        from bentrix import _native

        return int(_native.interval_ms(label) or 0)
    except ImportError:
        unit, n = label[:1], label[1:]
        return _UNIT_MS[unit] * int(n) if unit in _UNIT_MS and n.isdigit() and not label.startswith("MN") else 0


def growing(first: int, last: int, over: int) -> Dict[str, Dict[str, int]]:
    """**A curriculum of lengthening episodes**: the ``i``-th window episode lasts ``first`` candles
    growing evenly to ``last`` over ``over`` episodes, from a start the seed draws — computed by the
    environment (``env_make``'s ``growing``)."""
    return {"growing": {"first": int(first), "last": int(last), "over": int(over)}}


def _plain(a: Any) -> Any:
    """An action as JSON: a NumPy value or array as numbers, a ``Dict`` action field by field."""
    if isinstance(a, dict):
        return {k: _plain(v) for k, v in a.items()}
    return np.asarray(a).tolist()


def _obs(o: Dict[str, Any]) -> Dict[str, np.ndarray]:
    out = {"market": np.asarray(o["market"], dtype=np.float32), "account": np.asarray(o["account"], dtype=np.float32)}
    if "truth" in o:
        out["truth"] = np.asarray(o["truth"], dtype=np.float32)
    return out


class TradingEnv(_Base):
    """A workbench as a Gymnasium environment (module doc) — a client of Bentrix's own."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        bench: Any,
        symbol: Optional[str] = None,
        interval: str = "H1",
        window: int = 32,
        action: str = "discrete",
        reward: str = "dsr_dd_penalty@1",
        lots: float = 0.01,
        episode: str = "window",
        episode_bars: int = 200,
        deadband: float = 0.1,
        ruin: float = 0.5,
        local: Any = None,
        sampler: Union[None, Dict[str, Any], Callable[[int, Draw, "TradingEnv"], Tuple[int, int]]] = None,
        participation: Optional[float] = None,
        impact: float = 0.0,
        max_points: float = 10_000.0,
        follow: bool = False,
        max_steps: Optional[int] = None,
        observe_truth: Optional[Sequence[str]] = None,
    ):
        if action not in ACTIONS:
            raise ValueError(f"{action} is not an action kind; one of {', '.join(ACTIONS)}")
        if episode not in EPISODES:
            raise ValueError(f"{episode} is not an episode kind; one of {', '.join(EPISODES)}")
        if reward not in REWARDS:
            raise ValueError(f"{reward} is not a reward plugin; one of {', '.join(REWARDS)}")
        if participation is not None and not 0.0 < participation <= 1.0:
            raise ValueError(f"participation {participation} is not a share in (0, 1]")
        # A ``bentrix.Bench`` brings its own door: the engine in this process (its ``Local``), or the running
        # application (its connection answers ``call`` as ``Local`` does, and arms its own workbenches).
        from .core import Bench as _Bench

        if isinstance(bench, _Bench):
            door = bench.bx._door
            local, bench = getattr(door, "local", door), bench.uri
        self.local = local if local is not None else Local()
        if hasattr(self.local, "arm") and not follow:
            try:
                self.local.arm(bench)
            except RuntimeError:
                pass  # a live workbench has no replay to arm; the environment says what it is
        self.sampler = sampler if callable(sampler) else None
        curriculum = sampler.get("growing") if isinstance(sampler, dict) else None
        made = self.local.call(
            "env_make",
            bench=bench,
            symbol=symbol,
            interval=interval,
            window=window,
            action=action,
            reward=reward,
            lots=lots,
            episode=episode,
            episode_bars=episode_bars,
            growing=curriculum,
            deadband=deadband,
            ruin=ruin,
            participation=participation,
            impact=impact if participation is not None else None,
            max_points=max_points,
            follow=follow or None,
            max_steps=max_steps,
            observe_truth=list(observe_truth) if observe_truth else None,
        )
        self.env_id = made["env"]
        #: The truth's meaning, one name a place of its vector (``env_make``'s), where ``observe_truth`` was asked.
        self.truth_meaning: List[str] = list(made.get("observation_space", {}).get("truth", {}).get("meaning", []))
        self.bench, self.symbol, self.interval, self.window = bench, made["symbol"], interval, window
        self.action_kind, self.reward_name, self.episode, self.episode_bars = action, reward, episode, episode_bars
        self.live = bool(made.get("live"))
        self.first, self.last, self.length = made.get("first_ms"), made.get("last_ms"), made["length_ms"]
        self.episode_index = 0
        self.cursor = self.end = None
        self.opening = 1.0
        if _spaces is not None:
            parts = {
                "market": _spaces.Box(-np.inf, np.inf, shape=(window, 4), dtype=np.float32),
                "account": _spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
            }
            if self.truth_meaning:
                parts["truth"] = _spaces.Box(-np.inf, np.inf, shape=(len(self.truth_meaning),), dtype=np.float32)
            self.observation_space = _spaces.Dict(parts)
            if action == "discrete":
                self.action_space = _spaces.Discrete(3)
            elif action == "continuous":
                self.action_space = _spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
            else:
                points = _spaces.Box(0.0, max_points, shape=(1,), dtype=np.float32)
                self.action_space = _spaces.Dict({"side": _spaces.Discrete(3), "size": _spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32), "stop": points, "target": points})

    def close(self) -> None:
        try:
            self.local.call("env_close", env=self.env_id)
        except Exception:
            pass

    def _started(self, got: Dict[str, Any]):
        info = got["info"]
        self.cursor = info.get("start_ms")
        self.end = info.get("end_ms")
        self.opening = info.get("opening", 1.0)
        return _obs(got["obs"]), info

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if _gym is not None:
            super().reset(seed=seed)
        if seed is not None:
            self.seed_given, self.episode_index = seed, 0
        start_ms = bars = None
        if self.sampler is not None and self.episode == "window":
            rng = Draw(getattr(self, "seed_given", None) or 0, self.episode_index)
            start_ms, bars = self.sampler(self.episode_index, rng, self)
        self.episode_index += 1
        return self._started(self.local.call("env_reset", env=self.env_id, seed=seed, start_ms=start_ms, bars=bars))

    def step(self, action):
        got = self.local.call("env_step", env=self.env_id, action=_plain(action))
        self.cursor = got["info"].get("cursor_ms", self.cursor)
        return _obs(got["obs"]), float(got["reward"]), bool(got["terminated"]), bool(got["truncated"]), got["info"]

    def observe_at(self, at_ms: int) -> Dict[str, np.ndarray]:
        """**The observation a step would answer at the close ``at_ms``** — the workbench standing
        there (``env_observe``); what ``bentrix.live.parity`` sets beside a live decision."""
        self.cursor = at_ms
        return _obs(self.local.call("env_observe", env=self.env_id, at_ms=at_ms)["obs"])


#: The policies that learn from a score: a ``CurriculumEnv`` of one of them needs ``score``.
LEARNING = ("ladder", "replay", "targeted", "search")


def worker_seed(seed: int, index: int) -> int:
    """**A pool worker's session seed**: the first eight bytes, big-endian, of ``sha256("bentrix-worker|<seed>|<index>")``
    - every worker its own curriculum session, the same on every computer."""
    digest = hashlib.sha256(f"bentrix-worker|{int(seed)}|{int(index)}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


class CurriculumEnv(_Base):
    """**Episodes of generated markets served by a curriculum** — a Gymnasium environment whose every ``reset`` is a
    new scenario: the session's policy chooses it (``curriculum_open``'s), Bentrix keeps its markets and makes a
    workbench for them alike ``like`` (``scenario_episode``), and a ``TradingEnv`` plays it.

    ``reset`` first scores the episode that ended, where ``score`` is given: ``score(summary)`` - ``summary`` is
    ``{"rewards", "steps", "equity": the last equity over the opening, "info": the last step's}`` - a number from 0 to 1,
    higher where the agent did better, fed back with the serve's number and its workbench. ``score`` is required for
    the policies that learn (``ladder``, ``replay``, ``targeted``, ``search``). ``reset(options={"request": {...}})``
    asks this one serve for a level, a weakness, a band or a cell. ``info["curriculum"]`` is the serve: its
    ``session``, ``n``, ``level``, ``how`` and ``identity``.

    **The spaces are fixed**: with ``observe_truth``, the ``truth`` vector is padded with zeros to ``truth_width``, and
    a scenario needing more is refused at ``reset`` with its width; everything else is the same shape every episode.
    ``env`` is ``TradingEnv``'s own arguments (``interval``, ``window``, ``action``, ``reward``, ``observe_truth`` …).

    ``close`` keeps the session's whole log at ``curriculum_log`` - written as ``<name>.session`` into ``log_to`` where
    a folder is given, how a pool's logs outlive its workers - closes the session and the environment, and forgets
    every episode of this workspace (``generated_forget``)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        local: Any,
        laboratory: str,
        like: str,
        *,
        seed: int,
        policy: Union[str, Dict[str, Any]],
        name: str,
        curriculum: Optional[str] = None,
        probe: int = 5,
        score: Optional[Callable[[Dict[str, Any]], float]] = None,
        days: int = 20,
        truth_width: int = 64,
        log_to: Optional[str] = None,
        **env: Any,
    ):
        policy = {"name": policy} if isinstance(policy, str) else dict(policy)
        kind = str(policy.get("name", "")).split("@")[0]
        if score is None and kind in LEARNING:
            raise ValueError(f"the {kind} policy learns from scores: give score, a function of an episode's summary answering 0 to 1")
        self.local, self.laboratory, self.like, self.name = local, laboratory, like, name
        self.score, self.days, self.truth_width, self.log_to, self.env = score, days, truth_width, log_to, env
        self.seed_given = int(seed)
        opened = local.call("curriculum_open", curriculum=curriculum, seed=int(seed), policy=policy, name=name, probe=probe)
        self.session: str = opened["session"]
        self.curriculum_log: Optional[str] = None
        self.inner: Optional[TradingEnv] = None
        self.episode: Optional[Dict[str, Any]] = None
        self._summary: Optional[Dict[str, Any]] = None
        if _spaces is not None:
            window = int(env.get("window", 32))
            parts = {
                "market": _spaces.Box(-np.inf, np.inf, shape=(window, 4), dtype=np.float32),
                "account": _spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
            }
            if env.get("observe_truth"):
                parts["truth"] = _spaces.Box(-np.inf, np.inf, shape=(truth_width,), dtype=np.float32)
            self.observation_space = _spaces.Dict(parts)
            action, max_points = env.get("action", "discrete"), float(env.get("max_points", 10_000.0))
            if action == "discrete":
                self.action_space = _spaces.Discrete(3)
            elif action == "continuous":
                self.action_space = _spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
            else:
                points = _spaces.Box(0.0, max_points, shape=(1,), dtype=np.float32)
                self.action_space = _spaces.Dict({"side": _spaces.Discrete(3), "size": _spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32), "stop": points, "target": points})

    def _padded(self, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if "truth" in obs:
            t = obs["truth"]
            obs["truth"] = np.concatenate([t, np.zeros(self.truth_width - len(t), dtype=np.float32)])
        return obs

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if _gym is not None:
            super().reset(seed=seed)
        options = options or {}
        feedback = None
        if self.episode is not None and self._summary is not None and self.score is not None:
            feedback = [{"n": self.episode["n"], "score": float(self.score(self._summary)), "workbench": self.episode["bench"]}]
        made = self.local.call("scenario_episode", laboratory=self.laboratory, like=self.like, session=self.session, feedback=feedback, request=options.get("request"), days=self.days)
        if "refused" in made:
            # The serve was made and its episode was not: asked again by its number, never served a second time.
            made = self.local.call("scenario_episode", laboratory=self.laboratory, like=self.like, session=self.session, serve=made["n"], days=self.days)
            if "refused" in made:
                raise RuntimeError(made["refused"])
        if self.inner is not None:
            self.inner.close()
        self.inner = None
        self.episode, self._summary = made, None
        inner = TradingEnv(made["bench"], symbol=made["markets"][0], local=self.local, **self.env)
        if len(inner.truth_meaning) > self.truth_width:
            inner.close()
            raise ValueError(f"this scenario's truth is {len(inner.truth_meaning)} wide and truth_width is {self.truth_width}")
        self.inner = inner
        obs, info = inner.reset(seed=seed)
        self._summary = {"rewards": [], "steps": 0, "equity": 1.0, "info": info}
        info["curriculum"] = {"session": self.session, "n": made.get("n"), "level": made.get("level"), "how": made.get("how"), "identity": made.get("identity")}
        return self._padded(obs), info

    def step(self, action):
        if self.inner is None:
            raise RuntimeError("reset first: no episode is under way")
        obs, reward, terminated, truncated, info = self.inner.step(action)
        sm = self._summary
        sm["rewards"].append(reward)
        sm["steps"] += 1
        sm["info"] = info
        if "equity" in info and self.inner.opening:
            sm["equity"] = info["equity"] / self.inner.opening
        return self._padded(obs), reward, terminated, truncated, info

    def close(self) -> None:
        try:
            if self.inner is not None:
                self.inner.close()
                self.inner = None
            self.curriculum_log = self.local.call("curriculum_report", session=self.session, log=True)["log"]
            if self.log_to:
                os.makedirs(self.log_to, exist_ok=True)
                with open(os.path.join(self.log_to, f"{self.name}.session"), "w", encoding="utf-8", newline="") as fh:
                    fh.write(self.curriculum_log)
            self.local.call("curriculum_close", session=self.session)
        finally:
            self.local.call("generated_forget", laboratory=self.laboratory, episodes="all")


class CurriculumMaker:
    """**A pool's factory of ``CurriculumEnv``** (``bentrix.pool.pool(CurriculumMaker(...), workers, ...)``): worker
    ``index`` gets a session of its own - seeded ``worker_seed(seed, index)`` and named ``<name>w<index>`` - over its
    own workspace and the one store. A class, so it crosses into a worker's process by name."""

    def __init__(self, laboratory: str, like: str, *, seed: int, policy: Union[str, Dict[str, Any]], name: str, **kwargs: Any):
        self.laboratory, self.like, self.seed, self.policy, self.name, self.kwargs = laboratory, like, int(seed), policy, name, kwargs

    def __call__(self, local: Any, index: int) -> CurriculumEnv:
        return CurriculumEnv(local, self.laboratory, self.like, seed=worker_seed(self.seed, index), policy=self.policy, name=f"{self.name}w{index}", **self.kwargs)


def register() -> None:
    """Register ``bentrix/TradingEnv-v0`` with Gymnasium (``gymnasium.make("bentrix/TradingEnv-v0",
    bench=...)``)."""
    if _gym is None:
        raise RuntimeError("Gymnasium is not installed: pip install gymnasium")
    if "bentrix/TradingEnv-v0" not in _gym.registry:
        _gym.register(id="bentrix/TradingEnv-v0", entry_point="bentrix.gym:TradingEnv")


def make_vec(benches: list, local: Optional[Local] = None, **kwargs):
    """**One environment per workbench, stepped together** — a ``SyncVectorEnv`` over one embedded
    Bentrix, each environment on its own workbench (benches made alike are the same conditions): a list of
    ``bentrix.Bench``, or of addresses with their ``local``."""
    if _gym is None:
        raise RuntimeError("Gymnasium is not installed: pip install gymnasium")
    from .core import Bench as _Bench

    # A list of ``bentrix.Bench`` brings its own door; addresses need one, ``local`` or the person's own workspace.
    if local is None and not all(isinstance(b, _Bench) for b in benches):
        local = Local()
    return _gym.vector.SyncVectorEnv([(lambda b=b: TradingEnv(b, local=local, **kwargs)) for b in benches])


def iqm(scores: Sequence[float]) -> float:
    """**The interquartile mean**: the mean of the middle half, a quarter cut from each end (Agarwal et
    al., 2021) — robust to one lucky or unlucky seed where the mean is not, and less wasteful than the
    median. Fewer than four scores have no quarter to cut: their mean."""
    x = np.sort(np.asarray(scores, dtype=np.float64))
    k = len(x) // 4
    return float(x[k : len(x) - k].mean()) if len(x) else float("nan")


def evaluate(policy: Callable[[Any], Any], env: TradingEnv, seeds: Sequence[int] = range(10), confidence: float = 0.95, resamples: int = 2000) -> Dict[str, Any]:
    """**A policy over seeds, reported by IQM** (module doc): one episode per seed, its score the log
    return of the equity and its reward's sum beside it; the IQM of the scores with a percentile
    bootstrap interval (``resamples`` draws, its own generator seeded 0, so a report is reproducible).
    Fewer than ten seeds is reported and said: its interval is wide."""
    scores: List[float] = []
    rewards: List[float] = []
    hashes: List[str] = []
    for seed in seeds:
        obs, info = env.reset(seed=int(seed))
        total, done = 0.0, False
        while not done:
            obs, r, terminated, truncated, info = env.step(policy(obs))
            total += r
            done = terminated or truncated
        scores.append(math.log(info["equity"] / env.opening) if info["equity"] > 0 and env.opening > 0 else float("-inf"))
        rewards.append(total)
        hashes.append(info["ledger_hash"])
    x = np.asarray(scores, dtype=np.float64)
    draw = np.random.default_rng(0)
    boot = [iqm(x[draw.integers(0, len(x), len(x))]) for _ in range(resamples)] if len(x) else []
    lo, hi = np.quantile(boot, [(1 - confidence) / 2, (1 + confidence) / 2]).tolist() if boot else (float("nan"), float("nan"))
    return {
        "seeds": [int(s) for s in seeds],
        "scores": scores,
        "rewards": rewards,
        "ledger_hashes": hashes,
        "iqm": iqm(x),
        "interval": [lo, hi],
        "confidence": confidence,
        "mean": float(x.mean()) if len(x) else float("nan"),
        "median": float(np.median(x)) if len(x) else float("nan"),
        "too_few_seeds": len(x) < 10,
    }
