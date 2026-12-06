#!/bin/zsh
# LoRA fine-tune of a local 3B VLM for OpenGVL progress estimation on soft-yubi's head (top) camera, then
# evaluate base vs fine-tuned with the same protocol as A1 (0-shot, held-out episodes, reversed and flagged checks).
# Every step is skipped if its output already exists, so the script can be re-run after a failure.
# usage: zsh scripts/run_ft_progress.sh [wait_file]   (optional: wait until wait_file contains a line "*_DONE")
set -e
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$PATH
MODEL=mlx-community/Qwen2.5-VL-3B-Instruct-4bit
# HOLDOUT="sft/wire mid-train/glue" NAME=top_hold2 zsh scripts/run_ft_progress.sh  -> tasks never seen in training
NAME=${NAME:-top_all}
DATA=data/ft_progress/$NAME
RUN=runs/ft_progress/${NAME}_r16
TAG=${NAME#top_all}; TAG=${TAG:+_$TAG}
HO=(); [[ -n "$HOLDOUT" ]] && HO=(--holdout ${=HOLDOUT})
mkdir -p $RUN logs

if [[ -n "$1" ]]; then
  echo "waiting for $1"; until grep -q "_DONE" "$1" 2>/dev/null; do sleep 60; done
fi

[[ -f $DATA/meta.json ]] || uv run --no-sync python scripts/ft_progress_data.py --out $DATA --cam top "${HO[@]}" > logs/ft_data$TAG.log 2>&1
echo "data: $(cat $DATA/meta.json | tr -d '\n ')"

TRAIN=(--model $MODEL --data $DATA --train-type lora --lora-rank 16 --lora-alpha 32 --learning-rate 1e-4
       --batch-size 1 --epochs 2 --max-seq-length 4096 --train-on-completions --grad-checkpoint --steps-per-save 100
       --max-minutes 150 --adapter-file $RUN/adapters.safetensors --progress-file $RUN/progress.jsonl --seed 0)
uv run --no-sync python -m mlx_vlm.train "${TRAIN[@]}" --dry-run > $RUN/dry_run.json 2>&1 || { echo "dry run failed"; tail -5 $RUN/dry_run.json; exit 1; }
[[ -f $RUN/adapters.safetensors && -f $RUN/DONE ]] || { uv run --no-sync python -m mlx_vlm.train "${TRAIN[@]}" > logs/ft_train$TAG.log 2>&1 && touch $RUN/DONE; }
echo "train: done ($(ls $RUN))"

# same tasks/episodes as A1; 0-shot only (the fine-tuned model was trained on the 0-shot format)
[[ -f results/opengvl/Qwen2.5-VL-3B-Instruct-4bit_softyubi_base3b.jsonl ]] || \
  uv run --no-sync python scripts/exp_opengvl.py --model $MODEL --shots 0 --tag _softyubi_base3b > logs/ft_eval_base.log 2>&1
echo "eval base: $(wc -l < results/opengvl/Qwen2.5-VL-3B-Instruct-4bit_softyubi_base3b.jsonl) queries"
uv run --no-sync python scripts/exp_opengvl.py --model $MODEL --adapter $RUN --shots 0 --tag _softyubi_ft3b$TAG > logs/ft_eval_ft$TAG.log 2>&1
echo "eval ft: $(wc -l < results/opengvl/Qwen2.5-VL-3B-Instruct-4bit_softyubi_ft3b$TAG.jsonl) queries"
echo FT_DONE
