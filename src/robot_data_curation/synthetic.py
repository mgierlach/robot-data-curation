"""Build a Subset from a list of episodes (used for corrupted copies)."""
from __future__ import annotations

import numpy as np

from .io import Subset


def subset_from_episodes(name: str, fps: int, actions: list[np.ndarray],
                         freshes: list[dict[str, np.ndarray]]) -> Subset:
    lens = np.array([len(a) for a in actions])
    ends = np.cumsum(lens)
    starts = ends - lens
    action = np.concatenate(actions).astype(np.float32)
    # state[t+1] == action[t]; state[0] = action[0] (first-frame approximation)
    state = np.concatenate([np.vstack([a[:1], a[:-1]]) for a in actions]).astype(np.float32)
    keys = freshes[0].keys()
    fresh = {k: np.concatenate([f[k] for f in freshes]) for k in keys}
    ep = np.repeat(np.arange(len(actions)), lens)
    return Subset(name, fps, state, action, ep, fresh, starts, ends)
