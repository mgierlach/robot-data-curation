# robot-data-curation

> **In plain words.** Robots learn from recorded demonstrations, and a few broken recordings (sensor glitches, shaky hands, accidental copies) quietly teach them bad habits. This repo finds those recordings automatically, measures how well each check really works, and gives a one-command quality report for any robot dataset, so data gets cleaned before GPU time is spent training on it.

Data-quality filters for robot demonstration datasets, a synthetic-corruption benchmark to measure them, an
analysis of **Lute's public `soft-yubi-100h` dataset** (51,118 bimanual episodes, 99.2 h, 54 tasks, LeRobot v3.0),
and a one-command quality report for any LeRobot dataset.

Short version for reviewers: [ONE_PAGER.md](ONE_PAGER.md).

It reproduces and extends the two filters from Lute's post *"From the noise to the useful signal"*
(action discontinuity and per-joint variability, scored by **selectivity ratio**), and adds checks for
the failure modes I actually found in the data.

> Data: [LuteCorp/soft-yubi-100h](https://huggingface.co/datasets/LuteCorp/soft-yubi-100h),
> PolyForm Noncommercial 1.0.0. Used here for non-commercial research. **No raw data is redistributed**:
> this repo contains code and derived statistics only.

**At a glance**
| | |
|---|---|
| Duplicates | 215 undocumented exact-copy episodes; 22.9% of one task's frames are second copies |
| Filters | the whole-episode variance filter catches ~0% of injected spikes and jitter at a 2% budget; a second-difference variant catches 90–95% |
| Progress from video | a 30B VLM can't read progress from the head camera (VOC 0.10); a LoRA-tuned 3B model trained in ~1 h on a laptop reaches **0.57**, and **0.49** on tasks it never saw |
| New data | `uv run curate-dataset <path or hub id>`: drop/review lists and an HTML report for any LeRobot v3 dataset in seconds |

![fine-tuned voc](results/opengvl/ft_voc.png)

## Key findings (state/action/freshness data only, 2 GB; no video needed)

1. **215 exact duplicate episodes, undocumented.** In `mid-train/mirror_clean_spray`, episodes
   206–411 are byte-identical copies of episodes 0–205 in both state and action: 16.5% of that task's
   episodes. The wrist-camera video files show the same pattern. Five video files per wrist camera have
   identical SHA-256 hashes (`wrist_left`: 24 files, 19 unique; `wrist_right`: 21 files, 16 unique).
   This looks like one recording block ingested twice. Smaller cases: `pads` (6), `power_tool_battery`
   (2), `baby_wipes` (1). Duplicates silently up-weight some demonstrations during training: in
   `mirror_clean_spray`, 22.9% of frames are second copies, so 206 demonstrations get double weight.
   Dataset-wide it is small (215 of 51,118 episodes, 0.42%), so it is easy to fix (see
   [Duplicates: list and fix](#duplicates-list-and-fix)).
2. **Tracking glitches are rare but real.** 0.59% of episode-hands contain a jump of more than 10 cm
   within one frame (more than 3 m/s, impossible for a human hand). The worst cases jump 2–3.5 m in one
   frame (`baby_wipes` #48, `tea_green` #102–105, `pads` #3/#11/#31).
3. **Lute's whole-episode variance filter misses the corruptions it targets in this benchmark.** At a 2%
   real-episode rejection budget it catches about 0% of injected spikes and jitter, because
   task motion dominates episode variance. **A second-difference ("jitter") variant catches 90% of
   spikes and 95% of jitter** at the same budget.
4. **No action-only filter catches slow tracking drift** (0% at a 2% budget). That needs a check of
   vision against state, which is the next step (OpenGVL-style VLM scoring).
5. **Grip.** The jaw value during a hold separates items into "pinched flat" (cereal bags, almonds, tile
   spacers, fruit purée: the jaw closes *past* its relaxed rest value) and "held open" (bottles,
   kitchen roll). The jaw value mixes object width with how hard it is squeezed, so position alone cannot
   tell a thin rigid item from a squashed soft one. That is the gap fingertip touch closes.
6. **Validation of a cheap check:** the dataset card documents blacked-out top cameras. A detector that
   reads only video bitrate (0.05 kB/frame vs 11–59 kB/frame) recovers exactly the 19 tasks the card
   marks as fully blacked.

7. **Progress estimation with a local VLM works on a fixed robot camera, but not on soft-yubi's head
   camera.** I reimplemented the OpenGVL protocol and ran it with Qwen3-VL-30B-A3B (4-bit, local). The
   protocol: 15 shuffled frames, a 0% anchor frame, 2 in-context episodes, and Value-Order Correlation (VOC).
   - Sanity check on a public SO-101 dataset with a fixed overhead camera: **VOC 0.65**, and **−0.84** when
     the same video plays backwards. The method works when progress is visible.
   - soft-yubi head-mounted camera: VOC 0.10. The operator looks around, and the final scene often looks like
     the first.
   - soft-yubi wrist camera of the active hand: VOC 0.25. It separates forward from reversed episodes with
     AUC 0.86.
   - The VLM's progress scores do **not** distinguish the episodes my action filters flagged (AUC ≈ 0.4–0.5).
     So at this model size, VLM progress is a weak check on the action flags, not a replacement for them.
   - Qwen2.5-VL-7B gives near-constant answers (VOC ≈ 0) on every camera.

8. **A small fine-tuned model reads progress where the 30B model could not.** A LoRA adapter on Qwen2.5-VL-3B
   (4-bit, rank 16, 2 epochs, ~55 min and 9 GB peak on a laptop GPU, `scripts/run_ft_progress.sh`). It is
   trained on the zero-shot OpenGVL query, built from clean episodes that are not in the evaluation set. The
   evaluation uses the same 48 episodes and protocol as finding 7, 0-shot.
   - Head camera VOC goes from **−0.01** (untuned) to **+0.57 ± 0.05**, against +0.10 for the 30B 2-shot
     model. The fine-tuned 3B beats it on the paired episodes (Wilcoxon p ≈ 3×10⁻⁹) and is positive on 47/48.
   - **Unseen tasks:** with `sft/wire` and `mid-train/glue` left out of training entirely, it still reaches
     **+0.49 ± 0.06** on them (+0.57 on the trained tasks). Most of the gain transfers across tasks of the same
     embodiment.
   - Forward vs reversed AUC is 0.91, but reversed episodes score about 0 rather than strongly negative. The
     model partly learned "spread the frames out" rather than reading time backwards.
   - It still does not separate the episodes the action filters flagged (AUC 0.43 with all tasks trained). On
     these tasks VLM progress complements the action filters; it doesn't replace them.
   - The training frames and the adapter stay local (soft-yubi is noncommercial). Only the predictions
     (`results/opengvl/*_softyubi_{base3b,ft3b*}.jsonl`) and `ft_summary.csv` are in the repo.

![catch rate](results/selectivity/catch_rate_heatmap.png)
![jaw hold](results/jaw_hold_by_item.png)
![voc](results/opengvl/voc_by_camera.png)

## Quality report for any LeRobot dataset (`curate-dataset`)
The soft-yubi filters above know that dataset's layout. `curate-dataset` assumes nothing about the robot, so it is
the first thing to run on a new dataset:
```bash
uv run curate-dataset lerobot/svla_so101_pickplace        # Hub repo id: downloads meta + parquet only (~0.5 MB here)
uv run curate-dataset path/to/local/dataset --out results/onboarding
```
Output per dataset: `report.html`, `drop_episodes.csv` (certain defects: NaN/inf, exact duplicates),
`review_episodes.csv` (outliers of the dataset's own distribution: one-frame jumps, jitter, truncation, idle or
frozen action, stale streams), `episodes.csv` with every score, and a dead-camera check from video bitrate when
videos are local. Rules are in `src/robot_data_curation/generic.py`.

| dataset | episodes | drop | review | what it found |
|---|---|---|---|---|
| `lerobot/svla_so101_pickplace` (public) | 50 | 0 | 3 | 3 episodes where the commanded arm sits still for 1.1–2.5 s before it starts moving (harmless, but dead time in training); both cameras fine |
| synthetic tacsim, 3 teleop-noise levels | 450 | 0 | 7 | the 6 truncated ones are all crushes, the frozen one never grasped; the jitter score ranks noisy vs clean episodes perfectly (AUC 1.0) but flags none, since noise affects 2/3 of the data: the report's distribution table is where that shows |
| soft-yubi `mirror_clean_spray` | 1,248 | 206 | 7 | all 206 duplicates, without knowing the dataset's layout |

Runs in well under a second per thousand episodes. Example reports: `results/onboarding/*/report.html`.

## Duplicates: list and fix
`scripts/list_duplicates.py` writes the affected episodes as derived metadata (indices only, no data):
`results/duplicate_pairs.csv` (`subset, episode, copy_of, frames`) and `results/duplicate_summary.csv`.

| subset | episodes | extra copies | share of episodes | share of frames |
|---|---|---|---|---|
| mid-train/mirror_clean_spray | 1248 | 206 | 16.5% | 22.9% |
| mid-train/pads | 684 | 6 | 0.9% | 1.2% |
| mid-train/power_tool_battery | 473 | 2 | 0.4% | 0.4% |
| mid-train/baby_wipes | 789 | 1 | 0.1% | 0.2% |

Fix at load time: drop the listed episodes (the first copy is kept), or run the same check on new data:
```python
import pandas as pd
drop = pd.read_csv("results/duplicate_pairs.csv").groupby("subset").episode.apply(set)
keep = [i for i in range(n_episodes) if i not in drop.get(subset, set())]
# for new data: robot_data_curation.filters.duplicate_flags(list_of_action_arrays) -> 1.0 marks a repeat
```
Exact-match hashing of the rounded action sequence is deliberately strict: it finds re-ingested
recordings, not similar demonstrations.

## Filters (`src/robot_data_curation/filters.py`)

| score | catches | how |
|---|---|---|
| `discontinuity` | teleop/tracking jumps | max per-frame L∞ jump of quantile-normalised action |
| `variability` | erratic demos (Lute-style) | per-dim episode variance ÷ subset median, active hand's wrist + jaw |
| `jitter` | high-frequency noise | the same on the 2nd difference of the action |
| `stale_flags` | dropped stream data | longest run of `is_fresh == False` |
| `frozen` | silent stalls | longest run of exactly frozen action (last frame excluded: it repeats by design) |
| `incomplete` | truncated / unreleased grasps | jaw opens, then must return to rest by the end |
| `duplicate` | double ingestion | hash of the rounded action sequence |
| `tracking_jump_m` | impossible motion | max hand displacement per frame in metres |

soft-yubi specifics, learned from the data: `action[t] == state[t+1]`; the hand doing the task varies
per episode (the idle gripper reports a constant); the jaw rests slightly open (~0.06).

## Benchmark method

For each subset (≥100 episodes), 240 clean episodes are drawn. 120 stay clean, and 120 get one of five
corruptions (spike, jitter, freeze, truncate, drift) at three severities. Thresholds are set on the
**natural distribution of all real episodes** of that subset (e.g. the 98th percentile = 2% budget).
"Caught" is the share of corrupted episodes above the threshold. Corruptions are my own design, sized
relative to each episode's typical per-frame step (`corrupt.py`). Treat absolute catch rates as
benchmark-specific; the ranking between filters is the robust part.

## Usage

```bash
uv sync
uv run python scripts/download_softyubi.py      # non-video files only, ~2 GB
uv run curate --root data/soft-yubi-100h --out results/reports   # CSV + HTML per task
uv run python scripts/exp_selectivity.py && uv run python scripts/analyse_selectivity.py
uv run python scripts/analyse_real_glitches_and_grip.py
uv run pytest
```

Current flag totals across all 54 tasks: 4,337 of 51,118 episodes (8.5%). The `incomplete` rule
drives most of them (2,115) and still needs a spot-check against video.

## OpenGVL reproduction notes (`progress.py`, `scripts/exp_opengvl.py`)
- Follows upstream defaults: the `default` prompt and prompt phrases, frames from `linspace(1, T-1, 15)`,
  244 px images, the first frame as the 0% anchor, and context episodes labelled with linear completion.
- Parsing has to be lenient. Models renumber frames (continuing after the context frames) and copy the
  template's braces (`{40}%`). So I parse in order of appearance, as upstream's regex mapper does, and
  accept braces.
- Sample: the first video file of 6 tasks with a working top camera (box, wire, zupa, candy_mamba,
  cereal_chocapic, glue). That is 8 normal, 3 reversed and every flagged episode per task, per camera and
  shot count: 312 queries, about 4.5 s each on an M5 Pro.
- Closed models (Gemini) are not run here (no API key).

## Next
- Spot-check `incomplete` and `tracking_jump_m` flags on video.
- Progress model: train with reversed episodes as negatives (reversed VOC is ≈ 0 today, not strongly negative), and
  on the wrist camera.
- Curation-impact experiment (train on all vs filtered data) in simulation, where ground truth exists.

## License
Code: MIT (see `LICENSE`). Derived statistics about soft-yubi-100h (episode indices, scores, model predictions) follow
the dataset's PolyForm Noncommercial 1.0.0 terms.
