#!/bin/zsh
# Full soft-yubi sweep with Qwen3-VL-30B-A3B: head (top) camera vs active-hand wrist camera, 0/2 shots.
export PATH=$HOME/.local/bin:$PATH
M=mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit
while [ $(grep -c mp4 data_wrist.log) -lt 12 ]; do sleep 20; done
for C in top wrist_active; do
  uv run python scripts/exp_opengvl.py --model $M --cam $C --tag _softyubi --n_eval 8 --n_reversed 3
done
echo SWEEP_DONE
