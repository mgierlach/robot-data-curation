import time

import numpy as np
import pandas as pd

from robot_data_curation.io import list_subsets, load_subset

root = "data/soft-yubi-100h"
rows = []
t0 = time.time()
for name in list_subsets(root):
    s = load_subset(root, name)
    L = s.lengths()
    fr = {k: v.mean() for k, v in s.fresh.items()}
    rows.append(dict(subset=name, episodes=s.n_episodes, frames=len(s.state), hours=len(s.state) / s.fps / 3600,
                     len_med_s=np.median(L) / s.fps, len_p95_s=np.percentile(L, 95) / s.fps,
                     fresh_min=min(fr.values()), fresh_worst=min(fr, key=fr.get)))
df = pd.DataFrame(rows)
df.to_csv("results/profile_subsets.csv", index=False)
pd.set_option("display.width", 200)
print(df.sort_values("episodes", ascending=False).to_string(index=False, float_format="%.3f"))
print("TOTAL episodes", df.episodes.sum(), "hours", round(df.hours.sum(), 1), "load time s", round(time.time() - t0, 1))
