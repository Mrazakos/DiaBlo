#!/usr/bin/env bash
# Block-pattern ablation pre-flight (issue #2), ~15 GPU-minutes. Run once before submitting the X* runs:
#   sbatch scripts/slurm/pattern_check.sbatch          (from the repo root)
# 1. unit tests (all patterns) and the tiny end-to-end test (train -> resume -> merge -> eval, wrong pattern rejected)
# 2. 20 optimizer steps on Llama3.2-3B with A64's batch layout for each pattern: s/step and peak memory, printed as
#    "PATTERNCHECK <pattern> ..." lines, to compare with A64's ~1.73 s/step and 9.88 GB on a 2080 Ti.
#
#SBATCH --job-name=pattern-check
#SBATCH --account=dl_2026_fall
#SBATCH --gres=gpu:rtx2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out

export MODEL=Llama3.2-3B
echo "Job ${SLURM_JOB_ID:-local} started on $(hostname) at $(date)"
source scripts/slurm/env.sh || exit 1
set -eo pipefail
export HF_HUB_OFFLINE=1
unset HF_TOKEN
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -m pytest -q tests
python tests/e2e_tiny.py --workdir "$WORK/e2e_patterns" --precision fp32

OUT="$WORK/pattern_check"
rm -rf "$OUT" && mkdir -p "$OUT"
for p in diagonal permuted random banded rows cols; do
    python train.py --model_name "$MODEL" --task commonsense_new --data_dir "$DATA" --output_dir "$OUT" \
        --run_name "$p" --method diablo --num_blocks 64 --pattern "$p" --lr 1e-4 --seed 42 \
        --per_device_batch_size 2 --gradient_accumulation_steps 8 --max_steps 20 --warmup_steps 5 \
        --dropout 0.05 --target_modules qkvud --precision fp16 --max_length 256 --save_steps 1000 \
        > "$OUT/$p.log" 2>&1 || { tail -40 "$OUT/$p.log"; exit 1; }
    python - "$OUT/$p" "$p" <<'EOF'
import json, sys
d, p = sys.argv[1], sys.argv[2]
s = json.load(open(f"{d}/train_stats.json"))
c = json.load(open(f"{d}/run_config.json"))
print(f"PATTERNCHECK {p} trainable={c['trainable_params']:,} coverage_in={c.get('pattern_coverage_in')} "
      f"coverage_out={c.get('pattern_coverage_out')} checksum={c.get('pattern_checksum')} "
      + " ".join(f"{k}={s[k]}" for k in s if any(x in k for x in ("step", "mem", "runtime", "loss"))))
EOF
done
echo "PATTERNCHECK done at $(date)"
