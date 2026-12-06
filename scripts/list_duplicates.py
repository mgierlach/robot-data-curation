"""List exact-duplicate episodes per subset as derived metadata (episode indices and counts only, no raw data).

Writes results/duplicate_pairs.csv (subset, episode, copy_of, frames) and results/duplicate_summary.csv
(per affected subset: episodes, duplicates, share of episodes and frames that are extra copies).
usage: python scripts/list_duplicates.py
"""
import hashlib

import numpy as np
import pandas as pd

from robot_data_curation.io import list_subsets, load_subset

R = "data/soft-yubi-100h"
pairs, summ = [], []
for name in list_subsets(R):
    s = load_subset(R, name)
    first: dict[str, int] = {}
    n_frames, dup_frames, n_dup = 0, 0, 0
    for i in range(s.n_episodes):
        a = s.action[s.episode(i)]
        n_frames += len(a)
        h = hashlib.sha1(np.round(a, 5).tobytes()).hexdigest()     # same rule as filters.duplicate_flags
        if h in first:
            pairs.append(dict(subset=name, episode=i, copy_of=first[h], frames=len(a)))
            dup_frames += len(a); n_dup += 1
        else:
            first[h] = i
    if n_dup:
        summ.append(dict(subset=name, episodes=s.n_episodes, duplicates=n_dup,
                         dup_episode_share=round(n_dup / s.n_episodes, 4), dup_frame_share=round(dup_frames / n_frames, 4)))
P, S = pd.DataFrame(pairs), pd.DataFrame(summ)
P.to_csv("results/duplicate_pairs.csv", index=False)
S.to_csv("results/duplicate_summary.csv", index=False)
print(S.to_string(index=False)); print("total duplicates:", len(P))
