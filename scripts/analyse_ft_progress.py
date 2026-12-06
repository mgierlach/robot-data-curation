"""Base vs LoRA-fine-tuned 3B VLM vs the 30B zero-training baseline on soft-yubi's head camera (OpenGVL protocol).

Reads results/opengvl/*_softyubi*.jsonl; writes results/opengvl/ft_summary.csv and ft_voc.png.
If the held-out-task run exists (_ft3b_top_hold2), its rows are split into tasks seen vs never seen in training.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results/opengvl")
HOLDOUT = ["sft/wire", "mid-train/glue"]


def load(f):
    d = pd.DataFrame([json.loads(line) for line in open(R / f)])
    d["k"] = d.kind.str.split(":").str[0]
    return d


def auc(a, b):
    return mannwhitneyu(a, b).statistic / (len(a) * len(b)) if len(a) and len(b) else np.nan


y = load("Qwen3-VL-30B-A3B-Instruct-4bit_softyubi.jsonl")
y = y[y.cam == "top"]
arms = [("Qwen3-VL-30B, 0-shot", y[y.shots == 0]), ("Qwen3-VL-30B, 2-shot", y[y.shots == 2]),
        ("Qwen2.5-VL-3B base, 0-shot", load("Qwen2.5-VL-3B-Instruct-4bit_softyubi_base3b.jsonl")),
        ("Qwen2.5-VL-3B LoRA, all tasks trained", load("Qwen2.5-VL-3B-Instruct-4bit_softyubi_ft3b.jsonl"))]
if (R / "Qwen2.5-VL-3B-Instruct-4bit_softyubi_ft3b_top_hold2.jsonl").exists():
    h = load("Qwen2.5-VL-3B-Instruct-4bit_softyubi_ft3b_top_hold2.jsonl")
    arms += [("Qwen2.5-VL-3B LoRA, held-out run: trained tasks", h[~h.task.isin(HOLDOUT)]),
             ("Qwen2.5-VL-3B LoRA, held-out run: unseen tasks", h[h.task.isin(HOLDOUT)])]
    b = arms[2][1]
    arms.insert(3, ("Qwen2.5-VL-3B base, 0-shot (unseen tasks only)", b[b.task.isin(HOLDOUT)]))

rows = []
for name, d in arms:
    n, r, f = (d[d.k == k].voc.dropna() for k in ("normal", "reversed", "flagged"))
    rows.append(dict(arm=name, voc_normal=n.mean(), sem_normal=n.sem(), n_normal=len(n), frac_positive=(n > 0).mean(),
                     voc_reversed=r.mean(), n_reversed=len(r), auc_reversal=auc(n, r),
                     voc_flagged=f.mean() if len(f) else np.nan, auc_flagged=auc(n, f)))
T = pd.DataFrame(rows)
T.to_csv(R / "ft_summary.csv", index=False)
print(T.round(2).to_string(index=False))

P = T[~T.arm.str.contains("only")]
fig, ax = plt.subplots(figsize=(7.4, 0.55 * len(P) + 1.2), dpi=150)
yy = np.arange(len(P))[::-1]
ax.barh(yy, P.voc_normal, 0.6, color="#257de0", xerr=P.sem_normal, error_kw=dict(ecolor="#666666", lw=1))
for yi, v, e in zip(yy, P.voc_normal, P.sem_normal):
    ax.text(max(v, 0) + e + 0.02, yi, f"{v:+.2f}", va="center", fontsize=8, color="#191919")
ax.axvline(0, color="#9c9c9c", lw=1)
ax.set_yticks(yy, P.arm, fontsize=8.5, color="#191919")
ax.set_xlim(-0.2, 1.0)
ax.set_xlabel("Value-Order Correlation on held-out episodes (mean ± s.e.)", fontsize=9, color="#666666")
fig.suptitle("Head-camera progress estimation: a locally fine-tuned 3B model", x=0.01, ha="left", fontsize=10,
             color="#191919")
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
ax.spines["left"].set_color("#9c9c9c"); ax.spines["bottom"].set_color("#9c9c9c"); ax.tick_params(length=0, labelsize=8)
fig.tight_layout(); fig.savefig(R / "ft_voc.png")
