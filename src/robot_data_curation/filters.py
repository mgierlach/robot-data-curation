"""Episode-level data-quality scores. Higher score = more suspicious.

Implements the two filters described in Lute's blog post "From the noise to the useful signal"
(action discontinuity, per-joint variability) plus extensions: a high-frequency (jitter) variant of
variability, stream freshness, silent-stall detection and a grasp-completeness check.

soft-yubi specifics handled here:
* action[t] == state[t+1]; the last action frame repeats by design.
* the hand doing the task varies per episode; an unused gripper reports a constant sentinel (~1.0).
"""
from __future__ import annotations

import numpy as np

from .io import GRIP, POS, ROT, Subset

SCORE_NAMES = ["discontinuity", "variability", "jitter", "stale_flags", "frozen", "incomplete", "duplicate", "tracking_jump_m"]


def hand_dims(hand: int) -> dict[str, list[int]]:
    return {"pos": POS[3 * hand: 3 * hand + 3], "rot": ROT[6 * hand: 6 * hand + 6], "grip": [GRIP[hand]]}


def active_hand(a_raw: np.ndarray) -> int:
    """0 = left, 1 = right: the hand whose gripper moves most (sentinel/absent grippers are constant)."""
    return int(np.argmax(np.ptp(a_raw[:, GRIP], axis=0)))


def robust_scale(x: np.ndarray, lo: float = 0.01, hi: float = 0.99) -> tuple[np.ndarray, np.ndarray]:
    q_lo, q_hi = np.quantile(x, [lo, hi], axis=0)
    return q_lo, np.maximum(q_hi - q_lo, 1e-6)


def max_run(mask: np.ndarray) -> int:
    """Length of the longest run of True values."""
    if not mask.any():
        return 0
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max())


# ----------------------------------------------------------------------------- individual scores
def discontinuity_score(a_norm: np.ndarray) -> float:
    """Max per-frame jump (L-inf over dims) of the normalised action sequence."""
    return float(np.abs(np.diff(a_norm, axis=0)).max()) if len(a_norm) > 1 else 0.0


def variance_vector(a_norm: np.ndarray, order: int) -> np.ndarray:
    """Per-dim variance of the action (order 0, Lute-style) or of its 2nd difference (order 2 = jitter)."""
    x = np.diff(a_norm, n=order, axis=0) if order else a_norm
    return x.var(axis=0) if len(x) > 1 else np.zeros(a_norm.shape[1])


def zigzag(x: np.ndarray, delta: float) -> list[int]:
    """Significant direction changes of a 1-D signal: +1 rise (opening), -1 fall (closing)."""
    moves: list[int] = []
    ext, direction = x[0], 0
    for v in x[1:]:
        if direction != 1 and v - ext >= delta:
            moves.append(1); direction = 1; ext = v
        elif direction != -1 and ext - v >= delta:
            moves.append(-1); direction = -1; ext = v
        elif (direction == 1 and v > ext) or (direction == -1 and v < ext):
            ext = v
    return moves


def grasp_completeness_score(a_raw: np.ndarray, open_frac: float = 0.5, rest_tol: float = 0.25) -> float:
    """0 if the active gripper opens and then returns to its resting (closed-empty) value by the end
    of the episode, else 1. In soft-yubi the jaw rests near-closed, opens, closes on the object
    (thick objects block it at an intermediate value), releases, and goes back to rest; an episode
    cut before the release ends at the hold value instead. Thresholds are relative to the episode's
    own jaw range, so thin and thick objects are both handled."""
    g = a_raw[:-1, GRIP[active_hand(a_raw)]]
    if len(g) < 5:
        return 1.0
    rest = float(g[: max(3, len(g) // 5)].min())  # jaw rests near-closed before the first opening
    rng = float(g.max() - rest)
    if rng < 0.03:  # never opened: no grasp at all
        return 1.0
    opened = (g > rest + open_frac * rng).any()
    back_to_rest = abs(float(np.median(g[-3:])) - rest) < rest_tol * rng
    return 0.0 if (opened and back_to_rest) else 1.0


def duplicate_flags(raws: list[np.ndarray], decimals: int = 5) -> np.ndarray:
    """1 for every episode whose action sequence exactly repeats an earlier episode in the subset
    (the first copy is kept as 0). Duplicates silently up-weight some demonstrations."""
    import hashlib
    seen: set[str] = set()
    out = np.zeros(len(raws))
    for i, a in enumerate(raws):
        h = hashlib.sha1(np.round(a, decimals).tobytes()).hexdigest()
        if h in seen:
            out[i] = 1.0
        seen.add(h)
    return out


# ----------------------------------------------------------------------------- subset scoring
def score_subset(s: Subset, ref: dict | None = None) -> tuple[dict[str, np.ndarray], dict]:
    """All scores for every episode. Variability/jitter use the active hand's wrist rotation + gripper
    dims and are normalised by a reference median (fit on this subset unless `ref` is given), so
    corrupted copies can be scored against the same clean reference."""
    ref = dict(ref or {})
    if "norm" not in ref:
        ref["norm"] = robust_scale(s.action)
    off, scale = ref["norm"]
    raws = [s.action[s.episode(i)] for i in range(s.n_episodes)]
    hands = [active_hand(a) for a in raws]
    norms = [(a - off) / scale for a in raws]
    # map the active hand's [rot(6) + grip(1)] to a hand-agnostic 7-D slot
    sel = [hand_dims(h)["rot"] + hand_dims(h)["grip"] for h in hands]
    v0 = np.stack([variance_vector(a, 0)[d] for a, d in zip(norms, sel)])
    v2 = np.stack([variance_vector(a, 2)[d] for a, d in zip(norms, sel)])
    if "var_base" not in ref:
        ref["var_base"], ref["jit_base"] = np.median(v0, axis=0), np.median(v2, axis=0)
    scores = {
        "discontinuity": np.array([discontinuity_score(a) for a in norms]),
        "variability": (v0 / np.maximum(ref["var_base"], 1e-12)).max(axis=1),
        "jitter": (v2 / np.maximum(ref["jit_base"], 1e-12)).max(axis=1),
        "stale_flags": np.array([float(max(max_run(~f[s.episode(i)]) for f in s.fresh.values()))
                                 for i in range(s.n_episodes)]),
        # longest exactly-frozen run (excluding the by-design repeated last frame)
        "frozen": np.array([float(max_run(np.all(np.diff(a[:-1], axis=0) == 0, axis=1))) if len(a) > 2 else 0.0
                            for a in raws]),
        "incomplete": np.array([grasp_completeness_score(a) for a in raws]),
        "duplicate": duplicate_flags(raws),
        # physically implausible hand displacement within one frame (m); >0.10 m @30 fps = >3 m/s
        "tracking_jump_m": np.array([max(float(np.linalg.norm(np.diff(a[:-1, sl], axis=0), axis=1).max(initial=0))
                                         for sl in (slice(0, 3), slice(10, 13))) for a in raws]),
    }
    return scores, ref
