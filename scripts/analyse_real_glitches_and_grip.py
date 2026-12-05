"""(1) Physically implausible tracking jumps in real data; (2) per-item jaw ('grip') profile."""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg"); import matplotlib.pyplot as plt
from robot_data_curation.io import list_subsets, load_subset, GRIP
from robot_data_curation.filters import active_hand, grasp_completeness_score, duplicate_flags

R = "data/soft-yubi-100h"; OUT = "results"
glitch, grip = [], []
for name in list_subsets(R):
    s = load_subset(R, name)
    raws = [s.action[s.episode(i)] for i in range(s.n_episodes)]
    dup = duplicate_flags(raws)
    for i, a in enumerate(raws):
        if dup[i]: continue
        # (1) max per-frame hand displacement (m) for each hand; >0.10 m in 1/30 s = >3 m/s
        for h, sl in ((0, slice(0, 3)), (1, slice(10, 13))):
            step = np.linalg.norm(np.diff(a[:-1, sl], axis=0), axis=1)
            if len(step): glitch.append(dict(subset=name, episode=i, hand="LR"[h], max_step_m=float(step.max()),
                                              n_big=int((step > 0.10).sum())))
        # (2) jaw profile of the active hand on complete episodes
        if grasp_completeness_score(a): continue
        h = active_hand(a); g = a[:-1, GRIP[h]]
        rest = g[: max(3, len(g) // 5)].min(); peak = g.max(); ipk = int(g.argmax())
        # hold = the most common jaw value after the first peak while the jaw is quasi-static
        # window: first full opening .. last moment the jaw is clearly open (the release), so the
        # closed-empty plateau after release is excluded
        last_open = int(np.flatnonzero(g > rest + 0.3 * (peak - rest)).max())
        win = g[ipk: last_open + 1]; dg = np.abs(np.diff(win))
        still = win[1:][dg < 0.002]
        if len(still) < 10: continue
        hold = float(np.median(still))
        grip.append(dict(item=name.split("/")[1], split=name.split("/")[0], rest=rest, peak_open=peak, hold=hold,
                         squeeze=float(peak - hold), hold_rel=float((hold - rest) / max(peak - rest, 1e-3))))
G = pd.DataFrame(glitch); G.to_csv(f"{OUT}/real_tracking_jumps.csv", index=False)
print("episodes x hands:", len(G), " with any >10 cm/frame jump:", (G.n_big > 0).sum(),
      f"({(G.n_big > 0).mean()*100:.2f}%)"); print("worst:"); print(G.sort_values("max_step_m", ascending=False).head(8).to_string(index=False))
P = pd.DataFrame(grip); P.to_csv(f"{OUT}/jaw_profile_episodes.csv", index=False)
S = P.groupby("item").agg(n=("hold", "size"), hold_med=("hold", "median"), hold_q25=("hold", lambda x: x.quantile(.25)),
                          hold_q75=("hold", lambda x: x.quantile(.75)), hold_rel=("hold_rel", "median"),
                          squeeze=("squeeze", "median")).sort_values("hold_med")
S.to_csv(f"{OUT}/jaw_profile_items.csv"); print(S.round(3).to_string())

fig, ax = plt.subplots(figsize=(7.5, 10), dpi=150)
y = np.arange(len(S))
ax.hlines(y, S.hold_q25, S.hold_q75, color="#84b9f3", lw=4, zorder=1)
ax.scatter(S.hold_med, y, s=26, color="#257de0", zorder=2, edgecolor="#ffffff", linewidth=1)
ax.set_yticks(y, [i.replace("_", " ") for i in S.index], fontsize=8, color="#191919")
ax.set_xlabel("Jaw opening while holding the item (gripper value; median, IQR bar)", fontsize=9, color="#666666")
ax.set_title("How wide the gripper stays while holding each item\nsoft-yubi-100h, complete episodes only, active hand", loc="left", fontsize=10, color="#191919")
rest_med = float(P.rest.median())
ax.axvline(rest_med, color="#9c9c9c", lw=1, ls=(0, (3, 3)), zorder=0)
ax.text(rest_med + 0.005, len(S) - 0.2, f"jaw at rest ({rest_med:.2f}); left of it = pinched flat", fontsize=7.5, color="#666666", va="bottom")
ax.grid(axis="x", color="#efefef"); ax.set_axisbelow(True)
for s_ in ["top", "right", "left"]: ax.spines[s_].set_visible(False)
ax.spines["bottom"].set_color("#9c9c9c"); ax.tick_params(length=0, labelsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/jaw_hold_by_item.png")
