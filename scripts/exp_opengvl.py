"""OpenGVL VOC on soft-yubi top-camera video with a local MLX VLM. Resumable (JSONL)."""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
from robot_data_curation.io import load_subset
from robot_data_curation.filters import active_hand
from robot_data_curation.video import available_episodes, read_frames
from robot_data_curation.progress import MLXVLM, build_messages, make_sample, parse, sample_indices, voc

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--shots", type=int, nargs="+", default=[0, 2])
ap.add_argument("--tasks", nargs="+", default=["sft/box", "sft/wire", "sft/zupa", "mid-train/candy_mamba",
                                                "mid-train/cereal_chocapic", "mid-train/glue"])
ap.add_argument("--root", default="data/soft-yubi-100h"); ap.add_argument("--cam", default="top", help="camera key, or 'wrist_active'")
ap.add_argument("--instruction", default=None); ap.add_argument("--tag", default="")
ap.add_argument("--adapter", default=None, help="LoRA adapter folder (scripts/ft_progress_data.py + mlx_vlm.train)")
ap.add_argument("--n_eval", type=int, default=8); ap.add_argument("--n_reversed", type=int, default=3)
a = ap.parse_args()
R = a.root; out = Path(f"results/opengvl/{a.model.split('/')[-1]}{a.tag}.jsonl"); out.parent.mkdir(parents=True, exist_ok=True)
done = {json.loads(l)["key"] for l in out.open()} if out.exists() else set()
m = MLXVLM(a.model, adapter_path=a.adapter)
for task in a.tasks:
    sub = load_subset(R, task); item = task.split("/")[-1].replace("_", " ")
    instr = a.instruction or f"pick and place the {item}"
    fcsv = Path(f"results/reports/{task.replace('/', '__')}.csv")
    flags = pd.read_csv(fcsv, index_col="episode") if fcsv.exists() else pd.DataFrame({"n_flags": 0, "reasons": ""}, index=range(sub.n_episodes))
    def cam_for(ep):
        if a.cam != "wrist_active": return a.cam
        return ["wrist_left", "wrist_right"][active_hand(sub.action[sub.episode(ep)])]
    avail = {c: set(available_episodes(R, task, c)) for c in {cam_for(e) for e in range(sub.n_episodes)}}
    eps = [e for e in range(sub.n_episodes) if e in avail[cam_for(e)]]
    clean = [e for e in eps if flags.loc[e, "n_flags"] == 0]
    flagged = [e for e in eps if flags.loc[e, "n_flags"] > 0]
    ctx_eps, eval_eps = clean[:2], clean[2:2 + a.n_eval]
    rng = np.random.default_rng(0)
    def sample(ep, reverse=False):
        T = int(sub.lengths()[ep]); idx = sample_indices(T)
        fr = read_frames(R, task, ep, [0] + idx, cam=cam_for(ep))
        frames = dict(zip(idx, fr[1:])); first = fr[0]
        if reverse:   # play the video backwards: frame at idx[k] shows content of idx[-1-k]; first = last frame
            frames = {i: frames[j] for i, j in zip(idx, idx[::-1])}; first = read_frames(R, task, ep, [T - 1], cam=cam_for(ep))[0]
        return make_sample(frames, idx, T, instr, rng, first)
    ctx_all = [sample(e) for e in ctx_eps]
    jobs = [(e, "normal") for e in eval_eps] + [(e, "reversed") for e in eval_eps[:a.n_reversed]] + \
           [(e, "flagged:" + flags.loc[e, "reasons"]) for e in flagged]
    for shots in a.shots:
        for ep, kind in jobs:
            key = f"{task}|{a.cam}|{ep}|{kind}|{shots}"
            if key in done: continue
            ev = sample(ep, reverse=(kind == "reversed"))
            msgs, imgs, fe = build_messages(ev, ctx_all[:shots])
            t = time.time(); txt = m(msgs, imgs); dt = time.time() - t
            pred = parse(txt, fe, len(ev.order))
            rec = dict(key=key, model=a.model, adapter=a.adapter, task=task, cam=a.cam, episode=ep, kind=kind, shots=shots, voc=voc(pred, ev.order),
                       parsed=sum(p is not None for p in pred), pred=pred, order=ev.order, seconds=round(dt, 1), raw=txt[:3000])
            with out.open("a") as f: f.write(json.dumps(rec) + "\n")
            print(f"{key:55s} VOC={rec['voc']:+.2f} parsed={rec['parsed']}/15 {dt:.0f}s", flush=True)
