"""Experiment: natural flag rates on all of soft-yubi-100h + synthetic-corruption selectivity benchmark."""
import time

import numpy as np
import pandas as pd

from robot_data_curation.corrupt import KINDS, Corruption, corrupt_episode
from robot_data_curation.filters import SCORE_NAMES, active_hand, score_subset
from robot_data_curation.io import list_subsets, load_subset
from robot_data_curation.synthetic import subset_from_episodes

ROOT, OUT = "data/soft-yubi-100h", "results/selectivity"
rng = np.random.default_rng(0)
import os; os.makedirs(OUT, exist_ok=True)

natural, bench = [], []
t0 = time.time()
for name in list_subsets(ROOT):
    s = load_subset(ROOT, name)
    if s.n_episodes < 100:
        continue
    scores, ref = score_subset(s)
    df = pd.DataFrame(scores); df["subset"] = name; df["episode"] = np.arange(s.n_episodes)
    df["active_hand"] = ["LR"[active_hand(s.action[s.episode(i)])] for i in range(s.n_episodes)]
    natural.append(df)

    # clean pool: episodes inside conservative natural bounds on every score
    ok = ((df.discontinuity < df.discontinuity.quantile(0.95)) & (df.variability < df.variability.quantile(0.95)) &
          (df.jitter < df.jitter.quantile(0.95)) & (df.stale_flags <= 2) & (df.frozen <= 2) & (df.incomplete == 0) & (df.duplicate == 0))
    pool = rng.permutation(np.flatnonzero(ok.values))[:240]
    good_idx, bad_idx = pool[:120], pool[120:]
    # score clean held-out episodes against the full-subset reference
    good_s = subset_from_episodes(name, s.fps, [s.action[s.episode(i)] for i in good_idx],
                                  [{k: v[s.episode(i)] for k, v in s.fresh.items()} for i in good_idx])
    gsc, _ = score_subset(good_s, ref)
    for kind in KINDS:
        acts, frs, sevs = [], [], []
        for j, i in enumerate(bad_idx):
            sev = [0.25, 0.5, 1.0][j % 3]
            a, f = corrupt_episode(s.action[s.episode(i)], {k: v[s.episode(i)] for k, v in s.fresh.items()},
                                   Corruption(kind, sev), rng, active_hand(s.action[s.episode(i)]))
            acts.append(a); frs.append(f); sevs.append(sev)
        bad_s = subset_from_episodes(name, s.fps, acts, frs)
        bsc, _ = score_subset(bad_s, ref)
        for f in SCORE_NAMES:
            bench.append(dict(subset=name, kind=kind, filter=f, good=gsc[f].tolist(), bad=bsc[f].tolist(), sev=sevs))
    print(f"{name:40s} eps={s.n_episodes:5d} clean_pool={ok.sum():5d} t={time.time()-t0:.0f}s", flush=True)

nat = pd.concat(natural); nat.to_parquet(f"{OUT}/natural_scores.parquet")
pd.DataFrame(bench).to_pickle(f"{OUT}/bench.pkl")
print("saved")
