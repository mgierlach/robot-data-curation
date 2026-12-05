"""Synthetic corruptions that mimic real failure modes of teleoperated / UMI-style robot data.

Since action[t] == state[t+1] in soft-yubi, corruptions are applied to the action sequence and the
state sequence is regenerated from it, keeping the two consistent.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .io import GRIP, POS, ROT

KINDS = ["spike", "jitter", "freeze", "truncate", "drift"]


@dataclass
class Corruption:
    kind: str
    severity: float  # 0..1


def _typical_step(a: np.ndarray) -> np.ndarray:
    d = np.abs(np.diff(a, axis=0))
    return np.maximum(np.quantile(d, 0.9, axis=0), 1e-5)


def corrupt_episode(a: np.ndarray, fresh: dict[str, np.ndarray], c: Corruption,
                    rng: np.random.Generator, active_hand: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return a corrupted copy of an action sequence (T, D) and freshness flags.

    active_hand: 0 = left, 1 = right (dims of the hand that does the task)."""
    a = a.copy()
    fresh = {k: v.copy() for k, v in fresh.items()}
    T = len(a)
    hand_pos = POS[3 * active_hand: 3 * active_hand + 3]
    hand_rot = ROT[6 * active_hand: 6 * active_hand + 6]
    hand_grip = [GRIP[active_hand]]
    step = _typical_step(a)
    sev = c.severity

    if c.kind == "spike":  # tracking glitch / teleop jump: a few frames displaced, then back
        t0 = rng.integers(1, max(2, T - 4))
        n = rng.integers(1, 4)
        dims = hand_pos + hand_rot
        mag = (2 + 18 * sev) * step[dims] * rng.choice([-1, 1], size=len(dims))
        a[t0:t0 + n, dims] += mag
    elif c.kind == "jitter":  # erratic fine manipulation: noise on wrist rotation + gripper
        L = int(T * (0.2 + 0.3 * rng.random()))
        t0 = rng.integers(0, max(1, T - L))
        dims = hand_rot + hand_grip
        a[t0:t0 + L, dims] += rng.normal(0, (0.5 + 2.5 * sev), size=(L, len(dims))) * step[dims]
    elif c.kind == "freeze":  # silent stalled stream: values hold, flags still say "fresh"
        L = round((0.2 + 0.8 * sev) * 30)
        t0 = rng.integers(1, max(2, T - L))
        a[t0:t0 + L] = a[t0 - 1]
    elif c.kind == "truncate":  # unfinished episode (e.g. recording stopped before release)
        keep = int(T * (0.7 - 0.4 * sev))
        a = a[:max(keep, 5)]
        fresh = {k: v[:len(a)] for k, v in fresh.items()}
    elif c.kind == "drift":  # slow tracking drift of the active hand position
        ramp = np.linspace(0, 1, T)[:, None]
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        a[:, hand_pos] += ramp * direction * (0.01 + 0.04 * sev)  # 1–5 cm by the end
    else:
        raise ValueError(c.kind)
    return a, fresh
