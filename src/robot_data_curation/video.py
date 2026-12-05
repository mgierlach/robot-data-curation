"""Frame extraction from LeRobot v3 per-file videos (AV1 via PyAV/dav1d)."""
from __future__ import annotations

import glob
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
import pandas as pd
from PIL import Image


@lru_cache(maxsize=64)
def episodes_meta(root: str, subset: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(Path(root) / subset / "meta" / "episodes" / "**" / "*.parquet"), recursive=True))
    return pd.concat([pd.read_parquet(f) for f in files]).set_index("episode_index").sort_index()


def video_location(root: str, subset: str, episode: int, cam: str = "top") -> tuple[Path, float, float]:
    m = episodes_meta(root, subset).loc[episode]
    k = f"videos/observation.images.{cam}/"
    p = (Path(root) / subset / "videos" / f"observation.images.{cam}" /
         f"chunk-{int(m[k + 'chunk_index']):03d}" / f"file-{int(m[k + 'file_index']):03d}.mp4")
    return p, float(m[k + "from_timestamp"]), float(m[k + "to_timestamp"])


def available_episodes(root: str, subset: str, cam: str = "top") -> list[int]:
    ep = episodes_meta(root, subset)
    return [int(i) for i in ep.index if video_location(root, subset, int(i), cam)[0].exists()]


def read_frames(root: str, subset: str, episode: int, frame_indices: list[int], fps: int = 30,
                cam: str = "top", size: int | None = 244) -> list[Image.Image]:
    """Decode the requested episode-relative frame indices (ascending decode, any input order)."""
    path, t0, _ = video_location(root, subset, episode, cam)
    want = sorted(set(frame_indices))
    got: dict[int, Image.Image] = {}
    with av.open(str(path)) as f:
        st = f.streams.video[0]
        st.thread_type = "AUTO"
        f.seek(int(t0 / st.time_base), stream=st, backward=True)
        targets = iter(want)
        cur = next(targets)
        for fr in f.decode(st):
            rel = round((float(fr.time) - t0) * fps)
            while cur is not None and rel >= cur:
                img = fr.to_image()
                got[cur] = img.resize((size, size)) if size else img
                cur = next(targets, None)
            if cur is None:
                break
    return [got[i] for i in frame_indices]


def frame_mean(img: Image.Image) -> float:
    return float(np.asarray(img).mean())
