"""Selectivity at fixed natural-rejection budgets. 'Good rejected' = share of ALL real episodes of the
subset over the threshold (natural distribution), 'bad caught' = share of corrupted episodes over it."""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "results/selectivity"
nat = pd.read_parquet(f"{OUT}/natural_scores.parquet"); bench = pd.read_pickle(f"{OUT}/bench.pkl")
FILTERS = ["discontinuity", "variability", "jitter", "frozen", "incomplete"]
KINDS = ["spike", "jitter", "freeze", "truncate", "drift"]
rows = []
for budget in [0.01, 0.02, 0.05, 0.10]:
    for (sub, kind, f), g in bench.groupby(["subset", "kind", "filter"]):
        if f not in FILTERS: continue
        x = nat.loc[nat.subset == sub, f].values
        bad = np.array(g.bad.iloc[0])
        if f == "incomplete":       # binary flag: its rejection rate is fixed by the data, not the budget
            thr, good_rej = 0.5, (x > 0.5).mean()
        elif f == "frozen":         # integer run length; threshold = smallest run with natural rate <= budget
            thr = next(t for t in range(200) if (x > t).mean() <= budget); good_rej = (x > thr).mean()
        else:
            thr = np.quantile(x, 1 - budget); good_rej = (x > thr).mean()
        caught = (bad > thr).mean()
        rows.append(dict(budget=budget, subset=sub, kind=kind, filter=f, good_rej=good_rej, caught=caught,
                         ratio=caught / max(good_rej, 1e-3)))
r = pd.DataFrame(rows); r.to_csv(f"{OUT}/selectivity_by_subset.csv", index=False)
agg = r.groupby(["budget", "filter", "kind"]).agg(caught=("caught", "mean"), good_rej=("good_rej", "mean")).reset_index()
agg["selectivity"] = agg.caught / agg.good_rej.clip(lower=1e-3)
agg.to_csv(f"{OUT}/selectivity_summary.csv", index=False)
b2 = agg[agg.budget == 0.02]
tab = b2.pivot(index="filter", columns="kind", values="caught").loc[FILTERS, KINDS]
gr = b2.groupby("filter").good_rej.mean().loc[FILTERS]
print("Mean share of corrupted episodes caught at a 2% natural-rejection budget (54 subsets):")
print((tab * 100).round(1).assign(good_rejected_pct=(gr * 100).round(2)).to_string())
# union of all filters at 2% each
print("\nBy severity, discontinuity filter, spike, 2% budget:")
sev_rows = []
for (sub, kind, f), g in bench.groupby(["subset", "kind", "filter"]):
    if f != "discontinuity" or kind != "spike": continue
    thr = np.quantile(nat.loc[nat.subset == sub, f].values, 0.98)
    for sv, b in zip(g.sev.iloc[0], g.bad.iloc[0]): sev_rows.append(dict(sev=sv, caught=b > thr))
print(pd.DataFrame(sev_rows).groupby("sev").caught.mean().round(3).to_string())

# ---- figure: heatmap of catch rate at 2% budget
fig, ax = plt.subplots(figsize=(8.2, 3.8), dpi=150)
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#2370cd", "#0e3d7e"])
im = ax.imshow(tab.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
for i in range(tab.shape[0]):
    for j in range(tab.shape[1]):
        v = tab.values[i, j]; ax.text(j, i, f"{v*100:.0f}%", ha="center", va="center", fontsize=9,
                                      color="#ffffff" if v > 0.55 else "#191919")
ax.set_xticks(range(len(KINDS)), [k.replace("_", " ") for k in KINDS], fontsize=9, color="#191919")
ax.set_yticks(range(len(FILTERS)), [f"{f}  ({gr[f]*100:.1f}% real rejected)" for f in FILTERS], fontsize=9, color="#191919")
ax.set_xlabel("Injected corruption", fontsize=9, color="#666666")
ax.set_title("Corrupted episodes caught at ~2% real-episode rejection\nsoft-yubi-100h · 54 subsets · 120 corrupted episodes per subset × corruption",
             fontsize=10, color="#191919", loc="left")
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.03); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=8, length=0)
fig.tight_layout(); fig.savefig(f"{OUT}/catch_rate_heatmap.png"); print("saved fig")
