"""Fast loading of LeRobot v3.0 datasets (state/action/freshness only, no video)."""
from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

STATE_NAMES = [
    *(f"left_{n}" for n in ["x", "y", "z", "r1", "r2", "r3", "r4", "r5", "r6", "gripper"]),
    *(f"right_{n}" for n in ["x", "y", "z", "r1", "r2", "r3", "r4", "r5", "r6", "gripper"]),
]
# Index groups in the 20-D soft-yubi state/action vector.
POS = [0, 1, 2, 10, 11, 12]
ROT = [3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18]
GRIP = [9, 19]


@dataclass
class Subset:
    name: str  # e.g. "mid-train/almonds"
    fps: int
    state: np.ndarray  # (N, D) float32
    action: np.ndarray  # (N, D) float32
    episode_index: np.ndarray  # (N,) int64
    fresh: dict[str, np.ndarray]  # name -> (N,) bool
    ep_starts: np.ndarray  # (E,) start row of each episode
    ep_ends: np.ndarray  # (E,) end row (exclusive)

    @property
    def n_episodes(self) -> int:
        return len(self.ep_starts)

    def episode(self, i: int) -> slice:
        return slice(int(self.ep_starts[i]), int(self.ep_ends[i]))

    def lengths(self) -> np.ndarray:
        return self.ep_ends - self.ep_starts


def _fixed_list_to_numpy(col) -> np.ndarray:
    col = col.combine_chunks()
    flat = col.flatten().to_numpy(zero_copy_only=False)
    return flat.reshape(len(col), -1).astype(np.float32, copy=False)


def list_subsets(root: str | Path) -> list[str]:
    root = Path(root)
    return sorted(str(p.parent.parent.relative_to(root)) for p in root.glob("*/*/meta/info.json"))


def load_subset(root: str | Path, name: str) -> Subset:
    base = Path(root) / name
    info = json.loads((base / "meta" / "info.json").read_text())
    files = sorted(glob.glob(str(base / "data" / "**" / "*.parquet"), recursive=True))
    tables = [pq.read_table(f) for f in files]
    import pyarrow as pa

    t = pa.concat_tables(tables)
    t = t.sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
    ep = t.column("episode_index").to_numpy()
    fresh = {
        c.removeprefix("is_fresh."): t.column(c).to_numpy(zero_copy_only=False)
        for c in t.column_names
        if c.startswith("is_fresh.")
    }
    change = np.flatnonzero(np.diff(ep)) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(ep)]])
    return Subset(
        name=name,
        fps=int(info["fps"]),
        state=_fixed_list_to_numpy(t.column("observation.state")),
        action=_fixed_list_to_numpy(t.column("action")),
        episode_index=ep,
        fresh=fresh,
        ep_starts=starts,
        ep_ends=ends,
    )
