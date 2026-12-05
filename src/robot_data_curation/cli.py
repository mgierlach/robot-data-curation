"""curate: flag suspicious episodes in a LeRobot v3 dataset subset and write a CSV + HTML report.

    uv run curate --root data/soft-yubi-100h --subset mid-train/almonds --out results/reports
"""
from __future__ import annotations

import argparse
import html
from pathlib import Path

import numpy as np
import pandas as pd

from .filters import score_subset
from .io import list_subsets, load_subset

# Rule per score: ("quantile", q) = flag above the subset's own q-quantile; ("abs", t) = flag above t.
RULES = {
    "discontinuity": ("quantile", 0.98),
    "jitter": ("quantile", 0.98),
    "frozen": ("abs", 2),            # frames of exactly frozen action
    "stale_flags": ("abs", 3),       # frames of non-fresh stream in a row
    "incomplete": ("abs", 0.5),
    "duplicate": ("abs", 0.5),
    "tracking_jump_m": ("abs", 0.10),
}
EXPLAIN = {
    "discontinuity": "largest single-frame action jump in the top 2% of this subset",
    "jitter": "high-frequency wrist/gripper energy in the top 2% of this subset",
    "frozen": "action values exactly frozen for >2 frames (silent stall)",
    "stale_flags": "a stream reported not-fresh for >3 consecutive frames",
    "incomplete": "gripper never returns to rest after grasping (no release)",
    "duplicate": "action sequence is an exact copy of an earlier episode",
    "tracking_jump_m": "a hand moves >10 cm within one frame (>3 m/s): tracking glitch",
}


def flag(scores: dict[str, np.ndarray]) -> pd.DataFrame:
    df = pd.DataFrame(scores)
    for name, (kind, v) in RULES.items():
        thr = float(np.quantile(df[name], v)) if kind == "quantile" else v
        df[f"flag_{name}"] = df[name] > thr
    fl = [c for c in df if c.startswith("flag_")]
    df["n_flags"] = df[fl].sum(axis=1)
    df["reasons"] = df[fl].apply(lambda r: ", ".join(c[5:] for c in fl if r[c]), axis=1)
    return df


def write_report(name: str, df: pd.DataFrame, out: Path) -> Path:
    fl = [c for c in df if c.startswith("flag_")]
    summary = "".join(f"<tr><td>{c[5:]}</td><td>{int(df[c].sum())}</td><td>{df[c].mean()*100:.1f}%</td>"
                      f"<td>{html.escape(EXPLAIN[c[5:]])}</td></tr>" for c in fl)
    top = df[df.n_flags > 0].sort_values(["n_flags", "discontinuity"], ascending=False).head(50)
    rows = "".join(f"<tr><td>{i}</td><td>{r.n_flags}</td><td>{html.escape(r.reasons)}</td>"
                   f"<td>{r.discontinuity:.2f}</td><td>{r.jitter:.1f}</td><td>{r.tracking_jump_m:.3f}</td></tr>"
                   for i, r in top.iterrows())
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>curate: {html.escape(name)}</title>
<style>body{{font:14px/1.45 system-ui,sans-serif;max-width:980px;margin:32px auto;color:#191919}}
table{{border-collapse:collapse;width:100%;margin:12px 0 28px}}td,th{{border-bottom:1px solid #e5e5e5;padding:6px 8px;text-align:left}}
th{{color:#666;font-weight:600}}.k{{font-size:28px;font-weight:600}}</style></head><body>
<h1>Data-quality report: {html.escape(name)}</h1>
<p><span class="k">{int((df.n_flags>0).sum())}</span> of {len(df)} episodes flagged
({(df.n_flags>0).mean()*100:.1f}%). Scores are computed from state/action/freshness only (no video).</p>
<h2>Flags</h2><table><tr><th>filter</th><th>episodes</th><th>share</th><th>meaning</th></tr>{summary}</table>
<h2>Most-flagged episodes (top 50)</h2><table><tr><th>episode</th><th>#flags</th><th>reasons</th>
<th>discontinuity</th><th>jitter</th><th>max jump (m)</th></tr>{rows}</table></body></html>"""
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name.replace('/', '__')}.html"
    p.write_text(page)
    return p


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="curate", description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, help="dataset root containing <split>/<task>/meta/info.json")
    ap.add_argument("--subset", action="append", help="e.g. mid-train/almonds (repeatable; default: all)")
    ap.add_argument("--out", default="results/reports")
    a = ap.parse_args(argv)
    out = Path(a.out)
    names = a.subset or list_subsets(a.root)
    totals = []
    for name in names:
        s = load_subset(a.root, name)
        df = flag(score_subset(s)[0])
        df.index.name = "episode"
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / f"{name.replace('/', '__')}.csv")
        p = write_report(name, df, out)
        totals.append(dict(subset=name, episodes=len(df), flagged=int((df.n_flags > 0).sum()),
                           **{c[5:]: int(df[c].sum()) for c in df if c.startswith("flag_")}))
        print(f"{name:40s} flagged {totals[-1]['flagged']:5d}/{len(df):5d}  -> {p}")
    if len(totals) > 1:
        t = pd.DataFrame(totals); t.to_csv(out / "_summary.csv", index=False)
        print("\nTOTAL flagged", t.flagged.sum(), "of", t.episodes.sum()); print(t.drop(columns="subset").sum().to_string())


if __name__ == "__main__":
    main()
