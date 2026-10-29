#!/usr/bin/env bash
# Fine-tune seeds 2-5 of both runs, one after another in this container. The runs alternate, so a
# matched pair finishes every two runs. Each run warm-starts from the checkpoint its seed-1
# fine-tune used (the same step-150000 weights, saved by two callbacks). A failed run is logged and
# the queue moves on.
#
#   cd /mnt/weatherloss/HyghWind
#   setsid nohup bash training/seed_queue.sh > /dev/null 2>&1 < /dev/null &
#
# Progress: training/seed_queue.log; each run's console output: training/seed_queue_<run>_s<seed>.out

cd "$(dirname "$0")/.." || exit 1

PRE=training/RegularWeather/pretrain/checkpoint/8af4dbca49b842cca0301351bf885d03
declare -A CKPT=(
    [RegularWeather]=$PRE/anemoi-by_epoch-epoch_011-step_150000.ckpt
    [Wx25CF300NoForcing]=$PRE/anemoi-by_time-epoch_011-step_150000.ckpt
)
LOG=training/seed_queue.log

for seed in 2 3 4 5; do
    for run in RegularWeather Wx25CF300NoForcing; do
        echo "$(date -Is) start $run seed $seed" >> "$LOG"
        python training/train.py "$run" finetune --warm-start "${CKPT[$run]}" --seed "$seed" \
            > "training/seed_queue_${run}_s${seed}.out" 2>&1
        rc=$?
        echo "$(date -Is) end   $run seed $seed exit $rc" >> "$LOG"
    done
done
echo "$(date -Is) queue done" >> "$LOG"
