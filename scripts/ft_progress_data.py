"""Build a LoRA fine-tuning set for OpenGVL-style progress estimation (local MLX VLM).

Each row is the zero-shot OpenGVL query (0% anchor frame + 15 shuffled frames) with the linear-completion answer in
the exact format the prompt asks for. Several random shuffles per episode.
Episodes used for evaluation in exp_opengvl.py (clean[2:2+n_eval] per task), and flagged episodes, are never used.
Optionally hold out whole tasks (--holdout) to test transfer to unseen tasks.

Frames come from soft-yubi (PolyForm Noncommercial): they are written under data/ (gitignored) and never leave the
machine; the adapters trained on them stay local too.

usage: python scripts/ft_progress_data.py --out data/ft_progress/top_all --cam top
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from robot_data_curation.filters import active_hand
from robot_data_curation.io import load_subset
from robot_data_curation.progress import build_messages, make_sample, sample_indices
from robot_data_curation.video import available_episodes, read_frames

TASKS = ["sft/box", "sft/wire", "sft/zupa", "mid-train/candy_mamba", "mid-train/cereal_chocapic", "mid-train/glue"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/soft-yubi-100h")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cam", default="top", help="camera key, or 'wrist_active'")
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--holdout", nargs="*", default=[], help="tasks excluded from training entirely")
    ap.add_argument("--n_eval", type=int, default=8)
    ap.add_argument("--shuffles", type=int, default=4)
    ap.add_argument("--valid_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); (out / "img").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows, used = [], []
    for task in a.tasks:
        if task in a.holdout:
            continue
        sub = load_subset(a.root, task); item = task.split("/")[-1].replace("_", " ")
        instr = f"pick and place the {item}"
        fcsv = Path(f"results/reports/{task.replace('/', '__')}.csv")
        flags = pd.read_csv(fcsv, index_col="episode") if fcsv.exists() else \
            pd.DataFrame({"n_flags": 0}, index=range(sub.n_episodes))

        def cam_for(ep, sub=sub):
            if a.cam != "wrist_active":
                return a.cam
            return ["wrist_left", "wrist_right"][active_hand(sub.action[sub.episode(ep)])]
        avail = {c: set(available_episodes(a.root, task, c)) for c in {cam_for(e) for e in range(sub.n_episodes)}}
        eps = [e for e in range(sub.n_episodes) if e in avail[cam_for(e)]]
        clean = [e for e in eps if flags.loc[e, "n_flags"] == 0]
        eval_eps = set(clean[2:2 + a.n_eval])             # same rule as exp_opengvl.py: never train on these
        train_eps = [e for e in clean if e not in eval_eps]
        for ep in train_eps:
            T = int(sub.lengths()[ep]); idx = sample_indices(T)
            fr = read_frames(a.root, task, ep, [0] + idx, cam=cam_for(ep))
            frames = dict(zip(idx, fr[1:]))
            stem = f"{task.replace('/', '__')}_{ep}"
            fr[0].save(out / "img" / f"{stem}_first.jpg", quality=90)
            for i, im in frames.items():
                im.save(out / "img" / f"{stem}_{i}.jpg", quality=90)
            for k in range(a.shuffles):
                s = make_sample(frames, idx, T, instr, rng, fr[0])
                msgs, _, first_eval = build_messages(s, [])
                assert first_eval == 1
                imgs = [f"img/{stem}_first.jpg"] + [f"img/{stem}_{i}.jpg" for i in s.order]
                ans = "\n".join(f"Frame {j + 1}: Task Completion Percentages:{{{p}}}%" for j, p in enumerate(s.completion))
                rows.append(dict(task=task, episode=ep, images=imgs,
                                 messages=msgs + [{"role": "assistant", "content": ans}]))
            used.append(dict(task=task, episode=ep))
        print(f"{task}: {len(train_eps)} train episodes (eval held out: {sorted(eval_eps)})", flush=True)
    # validation split by episode, not by row
    keys = sorted({(r["task"], r["episode"]) for r in rows})
    rng.shuffle(keys)
    val = set(map(tuple, keys[: max(1, int(len(keys) * a.valid_frac))]))
    for name, sel in (("train", lambda r: (r["task"], r["episode"]) not in val),
                      ("valid", lambda r: (r["task"], r["episode"]) in val)):
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                if sel(r):
                    f.write(json.dumps({"images": r["images"], "messages": r["messages"]}) + "\n")
    meta = dict(cam=a.cam, tasks=a.tasks, holdout=a.holdout, shuffles=a.shuffles, n_rows=len(rows),
                n_episodes=len(keys), n_valid_episodes=len(val))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
