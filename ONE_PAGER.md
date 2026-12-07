# robot-data-curation in one page

**Problem.** Teleoperated robot data is noisy: tracking glitches, jitter, truncated grasps, duplicated recordings.
Filters that remove bad demos are only useful if they catch the bad ones without throwing away good ones, and on a
new dataset nobody knows yet what "bad" looks like.

**What I did.**
- Loaded a 99-hour, 51k-episode public bimanual dataset (LeRobot v3) from its parquet files alone, in seconds per task.
- Reproduced two published filters and scored every filter by **selectivity**: corruptions caught per good episode
  rejected, on synthetically corrupted copies of real episodes (5 corruption types × 3 severities).
- Reimplemented the OpenGVL protocol to ask a vision-language model "how far along is this task?" from shuffled
  frames, then fine-tuned a 3B model locally for it.
- Packaged the layout-agnostic checks as `curate-dataset`: one command from any LeRobot dataset to drop/review lists.

**Results.**
| | |
|---|---|
| whole-episode variance filter at a 2% false-rejection budget | catches ~0% of spikes and jitter |
| its second-difference variant | catches 90% of spikes, 95% of jitter |
| undocumented duplicates | 215 episodes; 22.9% of one task's frames are second copies |
| progress from a head-mounted camera, 30B model zero-shot | value-order correlation 0.10 |
| same, 3B model after ~1 h of LoRA on a laptop | **0.57**; **0.49** on two tasks never seen in training |

![fine-tuned progress model](results/opengvl/ft_voc.png)

**What it means.** Whole-episode statistics are dominated by task motion, so glitches need frame-level scores. VLM
progress is learnable from a little in-domain data, but it doesn't see kinematic glitches, so it complements the
action filters rather than replacing them.

**Next.** Train the progress model with reversed episodes as negatives; check flagged episodes against video;
measure the effect of curation on a policy where ground truth exists (simulation).
