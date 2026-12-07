"""Embodiment-agnostic quality checks for any LeRobot v3.0 dataset (state/action/freshness, optional video files).

The soft-yubi filters in `filters.py` know that dataset's 20-D layout (two hands, xyz + rotation + jaw). These checks
assume nothing about the layout, so they run on a new robot's data before anyone has studied it:

    nonfinite      NaN/inf anywhere in state or action                          -> drop
    duplicate      action sequence exactly repeats an earlier episode           -> drop (keep the first copy)
    too_short      shorter than 1/4 of the median episode, or < 1 s              -> review
    idle           total action motion < 5% of the median episode (nothing done) -> review
    discontinuity  largest single-frame action jump, robust outlier (MAD rule)  -> review
    jitter         p95 |2nd difference| of the action, robust outlier            -> review
    frozen         action exactly frozen for > 1 s (stall, or idle lead-in)       -> review
    stale          an `is_fresh.*` stream false for > 3 frames in a row          -> review

"Robust outlier" = above median + 6 MAD of the dataset's own distribution (per score), so a clean dataset gets few or
no flags instead of a fixed top-2% quota. Actions are quantile-normalised per dimension first, so joints in radians,
grippers in [0, 1] and positions in metres are comparable.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .filters import max_run
from .io import Subset

DROP = ["nonfinite", "duplicate"]
REVIEW = ["too_short", "idle", "discontinuity", "jitter", "frozen", "stale"]
EXPLAIN = {
    "nonfinite": "NaN or inf in state or action",
    "duplicate": "action sequence is an exact copy of an earlier episode (first copy kept)",
    "too_short": "shorter than a quarter of the median episode, or under one second",
    "idle": "almost no action motion (under 5% of the median episode)",
    "discontinuity": "a single-frame action jump far outside this dataset's normal range",
    "jitter": "high-frequency action noise far outside this dataset's normal range",
    "frozen": "action values exactly frozen for more than one second (stalled stream, or idle time at the start)",
    "stale": "a stream reported not-fresh for more than 3 frames in a row",
}
K_MAD = 6.0


def robust_outlier(x: np.ndarray, k: float = K_MAD) -> tuple[np.ndarray, float]:
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med))) * 1.4826
    thr = med + k * max(mad, 1e-9)
    return x > thr, thr


def episode_scores(s: Subset) -> pd.DataFrame:
    a_all = s.action
    finite = np.isfinite(a_all).all(axis=1)
    lo, hi = np.quantile(a_all[finite], [0.01, 0.99], axis=0)
    scale = np.maximum(hi - lo, 1e-6)
    rows, seen = [], set()
    for i in range(s.n_episodes):
        sl = s.episode(i)
        a, st = s.action[sl], s.state[sl]
        n = len(a)
        an = (np.nan_to_num(a) - lo) / scale
        body = an[:-1] if n > 2 else an                     # the last frame often repeats by design
        d1 = np.abs(np.diff(body, axis=0)) if len(body) > 1 else np.zeros((1, a.shape[1]))
        d2 = np.abs(np.diff(body, n=2, axis=0)) if len(body) > 2 else np.zeros((1, a.shape[1]))
        h = hashlib.sha1(np.round(a, 5).tobytes()).hexdigest()
        rows.append(dict(
            frames=n,
            nonfinite=float(not (np.isfinite(a).all() and np.isfinite(st).all())),
            duplicate=float(h in seen),
            discontinuity=float(d1.max()),
            jitter=float(np.quantile(d2, 0.95, axis=0).max()),
            motion=float(d1.sum()),
            frozen=float(max_run(np.all(np.diff(a[:-1], axis=0) == 0, axis=1))) if n > 2 else 0.0,
            stale=float(max((max_run(~f[sl]) for f in s.fresh.values()), default=0)),
        ))
        seen.add(h)
    return pd.DataFrame(rows)


def flag(df: pd.DataFrame, fps: int) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    thr = {}
    med_len, med_motion = float(df.frames.median()), float(df.motion.median())
    thr["too_short"] = max(med_len / 4, fps)
    df["flag_too_short"] = df.frames < thr["too_short"]
    thr["idle"] = 0.05 * med_motion
    df["flag_idle"] = df.motion < thr["idle"]
    for c in ("discontinuity", "jitter"):
        df[f"flag_{c}"], thr[c] = robust_outlier(df[c].to_numpy())
    thr["frozen"] = fps
    df["flag_frozen"] = df.frozen > fps
    thr["stale"] = 3
    df["flag_stale"] = df.stale > 3
    df["flag_nonfinite"] = df.nonfinite > 0
    df["flag_duplicate"] = df.duplicate > 0
    fl = [f"flag_{c}" for c in DROP + REVIEW]
    df["n_flags"] = df[fl].sum(axis=1)
    df["reasons"] = df[fl].apply(lambda r: ", ".join(c[5:] for c in fl if r[c]), axis=1)
    df["action"] = np.where(df[[f"flag_{c}" for c in DROP]].any(axis=1), "drop",
                            np.where(df.n_flags > 0, "review", "keep"))
    return df, thr


def video_check(root: Path, info: dict) -> pd.DataFrame:
    """Bytes per frame of every local video file. Blank/black streams compress to almost nothing (< 1 kB/frame),
    so this finds dead cameras without decoding a single frame."""
    eps = sorted((root / "meta" / "episodes").glob("**/*.parquet"))
    if not eps:
        return pd.DataFrame()
    m = pd.concat([pd.read_parquet(p) for p in eps])
    out = []
    for key, feat in info["features"].items():
        if feat.get("dtype") != "video" or f"videos/{key}/file_index" not in m:
            continue
        g = m.groupby([f"videos/{key}/chunk_index", f"videos/{key}/file_index"])
        for (c, f), e in g:
            p = root / info["video_path"].format(video_key=key, chunk_index=int(c), file_index=int(f))
            if p.exists():
                frames = int(e.length.sum())
                kb = p.stat().st_size / 1024 / max(frames, 1)
                out.append(dict(camera=key, file=str(p.relative_to(root)), episodes=len(e), frames=frames,
                                kb_per_frame=round(kb, 3), blank=kb < 1.0))
    return pd.DataFrame(out)


def run(root: str | Path, out: str | Path, name: str | None = None) -> dict:
    from .io import load_subset
    root, out = Path(root), Path(out)
    info = json.loads((root / "meta" / "info.json").read_text())
    s = load_subset(root, ".")
    df, thr = flag(episode_scores(s), s.fps)
    df.index.name = "episode"
    vid = video_check(root, info)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "episodes.csv")
    df[df.action == "drop"][["reasons"]].to_csv(out / "drop_episodes.csv")
    df[df.action == "review"][["reasons"]].to_csv(out / "review_episodes.csv")
    if len(vid):
        vid.to_csv(out / "videos.csv", index=False)
    summ = dict(dataset=name or root.name, robot_type=info.get("robot_type"), fps=s.fps, episodes=len(df),
                frames=int(df.frames.sum()), hours=round(float(df.frames.sum()) / s.fps / 3600, 2),
                action_dim=int(s.action.shape[1]), state_dim=int(s.state.shape[1]),
                cameras=[k for k, v in info["features"].items() if v.get("dtype") == "video"],
                drop=int((df.action == "drop").sum()), review=int((df.action == "review").sum()),
                flags={c: int(df[f"flag_{c}"].sum()) for c in DROP + REVIEW}, thresholds=thr,
                blank_video_files=int(vid.blank.sum()) if len(vid) else None)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    (out / "report.html").write_text(render(summ, df, vid))
    return summ


def render(summ: dict, df: pd.DataFrame, vid: pd.DataFrame) -> str:
    import html as H
    e = H.escape
    checks = "".join(
        f"<tr><td>{c}</td><td>{'drop' if c in DROP else 'review'}</td><td>{summ['flags'][c]}</td>"
        f"<td>{summ['flags'][c] / summ['episodes'] * 100:.1f}%</td><td>{e(EXPLAIN[c])}</td></tr>" for c in DROP + REVIEW)
    top = df[df.n_flags > 0].sort_values(["n_flags", "discontinuity"], ascending=False).head(50)
    rows = "".join(f"<tr><td>{i}</td><td>{r.action}</td><td>{e(r.reasons)}</td><td>{r.frames}</td>"
                   f"<td>{r.discontinuity:.2f}</td><td>{r.jitter:.3f}</td></tr>" for i, r in top.iterrows())
    vids = ""
    if len(vid):
        v = vid.groupby("camera").agg(files=("file", "size"), blank=("blank", "sum"),
                                      kb_per_frame=("kb_per_frame", "median")).reset_index()
        vids = ("<h2>Cameras</h2><p>Median compressed size per frame; under 1 kB/frame means a blank stream.</p>"
                "<table><tr><th>camera</th><th>files checked</th><th>blank files</th><th>median kB/frame</th></tr>" +
                "".join(f"<tr><td>{e(r.camera)}</td><td>{r.files}</td><td>{r.blank}</td><td>{r.kb_per_frame:.2f}</td></tr>"
                        for r in v.itertuples()) + "</table>")
    q = df[["frames", "discontinuity", "jitter", "motion", "frozen"]].quantile([0.05, 0.5, 0.95, 1.0]).T
    dist = ("<h2>Score distributions</h2><p>Outlier rules only catch the unusual few. A problem that affects a large "
            "share of the data (e.g. noisy teleoperation in a third of the episodes) shows up here as a wide p50-p95 "
            "spread or a second mode, not as flags.</p><table><tr><th>score</th><th>p5</th><th>median</th><th>p95</th>"
            "<th>max</th><th>flag above</th></tr>" +
            "".join(f"<tr><td>{k}</td>" + "".join(f"<td>{v:.3g}</td>" for v in r) +
                    f"<td>{summ['thresholds'].get(k, float('nan')):.3g}</td></tr>" for k, r in q.iterrows()) + "</table>")
    cams = ", ".join(summ["cameras"]) or "none"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Data-quality report: {e(summ['dataset'])}</title>
<style>body{{font:14px/1.45 system-ui,sans-serif;max-width:980px;margin:32px auto;color:#191919}}
table{{border-collapse:collapse;width:100%;margin:12px 0 28px}}td,th{{border-bottom:1px solid #e5e5e5;padding:6px 8px;text-align:left}}
th{{color:#666;font-weight:600}}.k{{font-size:28px;font-weight:600;margin-right:24px}}</style></head><body>
<h1>Data-quality report: {e(summ['dataset'])}</h1>
<p>{summ['episodes']} episodes, {summ['hours']} h at {summ['fps']} fps; robot type {e(str(summ['robot_type']))};
action {summ['action_dim']}-D, state {summ['state_dim']}-D; cameras: {e(cams)}.</p>
<p><span class="k">{summ['drop']} drop</span><span class="k">{summ['review']} review</span>
<span class="k">{summ['episodes'] - summ['drop'] - summ['review']} keep</span></p>
<p>Drop = certain defects (broken values, exact duplicates). Review = statistical outliers of this dataset's own
distribution; look at the video before removing them. Lists: <code>drop_episodes.csv</code>,
<code>review_episodes.csv</code>; every score: <code>episodes.csv</code>.</p>
<h2>Checks</h2><table><tr><th>check</th><th>action</th><th>episodes</th><th>share</th><th>meaning</th></tr>{checks}</table>
{vids}
{dist}
<h2>Flagged episodes (top 50)</h2><table><tr><th>episode</th><th>action</th><th>reasons</th><th>frames</th>
<th>max jump</th><th>jitter</th></tr>{rows}</table></body></html>"""
