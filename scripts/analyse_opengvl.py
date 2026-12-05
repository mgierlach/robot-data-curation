"""Summarise OpenGVL VOC runs: SO-101 fixed-camera sanity check vs soft-yubi head vs wrist camera."""
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

def load(f): return pd.DataFrame([json.loads(l) for l in open(f)])
Q = "Qwen3-VL-30B-A3B-Instruct-4bit"
s = load(f"results/opengvl/{Q}_svla.jsonl"); s["setting"] = "SO-101 fixed cam (" + s.cam + ")"
y = load(f"results/opengvl/{Q}_softyubi.jsonl"); y["setting"] = y.cam.map({"top": "soft-yubi head cam", "wrist_active": "soft-yubi wrist cam (active hand)"})
q7 = load("results/opengvl/Qwen2.5-VL-7B-Instruct-4bit_svla.jsonl"); q7["setting"] = "SO-101 fixed cam (" + q7.cam + "), Qwen2.5-VL-7B"
d = pd.concat([s, y, q7]); d["kind0"] = d.kind.str.split(":").str[0]
rows = []
for (st, sh), g in d.groupby(["setting", "shots"]):
    n = g[g.kind0 == "normal"].voc.dropna(); r = g[g.kind0 == "reversed"].voc.dropna(); f = g[g.kind0 == "flagged"].voc.dropna()
    rows.append(dict(setting=st, shots=sh, voc_normal=n.mean(), sem_normal=n.sem(), voc_reversed=r.mean(), n_normal=len(n), n_reversed=len(r),
                     auc_reversal=mannwhitneyu(n, r).statistic / (len(n) * len(r)) if len(r) else np.nan,
                     voc_flagged=f.mean() if len(f) else np.nan,
                     auc_flagged=mannwhitneyu(n, f).statistic / (len(n) * len(f)) if len(f) else np.nan))
T = pd.DataFrame(rows); T.to_csv("results/opengvl/summary.csv", index=False)
print(T.round(2).to_string(index=False))

order = ["SO-101 fixed cam (up)", "soft-yubi head cam", "soft-yubi wrist cam (active hand)"]
P = T[(T.setting.isin(order)) & (T.shots == 2)].set_index("setting").loc[order]
fig, ax = plt.subplots(figsize=(7.4, 3.6), dpi=150)
x = np.arange(len(order)); w = 0.36
b1 = ax.bar(x - w / 2 - 0.01, P.voc_normal, w, color="#257de0", label="normal episodes", yerr=P.sem_normal, error_kw=dict(ecolor="#666666", lw=1))
b2 = ax.bar(x + w / 2 + 0.01, P.voc_reversed, w, color="#f47230", label="same episodes played backwards")
for bars, errs in ((b1, P.sem_normal.values), (b2, np.zeros(len(P)))):
    for b, e in zip(bars, errs):
        v = b.get_height(); off = (e if np.isfinite(e) else 0) + 0.04
        ax.text(b.get_x() + b.get_width() / 2, v + (off if v >= 0 else -0.04), f"{v:+.2f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=8, color="#191919")
ax.axhline(0, color="#9c9c9c", lw=1)
ax.set_xticks(x, ["SO-101 arm\nfixed overhead camera", "soft-yubi\nhead-mounted camera", "soft-yubi\nwrist camera (active hand)"], fontsize=8.5, color="#191919")
ax.set_ylabel("Value-Order Correlation (VOC)", fontsize=9, color="#666666"); ax.set_ylim(-1.05, 1.05)
ax.set_title("Zero-training progress estimation (OpenGVL protocol, 2-shot)\nQwen3-VL-30B-A3B 4-bit, local on a laptop", loc="left", fontsize=10, color="#191919")
ax.legend(frameon=False, fontsize=8, loc="upper right")
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
ax.spines["left"].set_color("#9c9c9c"); ax.spines["bottom"].set_color("#9c9c9c"); ax.tick_params(length=0, labelsize=8)
fig.tight_layout(); fig.savefig("results/opengvl/voc_by_camera.png")
