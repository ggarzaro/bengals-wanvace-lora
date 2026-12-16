#!/usr/bin/env bash
# Evaluation pipeline. Resumable: re-running skips images that already exist.
#   bash run_eval.sh classifier   # train the breed classifier only (~15 min)
#   bash run_eval.sh tune         # improvement sweep on 8 trainval dogs (~1.5 h)
#   bash run_eval.sh main         # final numbers on 30 test dogs (~3.5 h)
#   bash run_eval.sh all          # all of the above (~5 h)
set -eo pipefail
cd "$(dirname "$0")"
source venv/bin/activate
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/models" DIFFSYNTH_DOWNLOAD_SOURCE=huggingface PYTORCH_ENABLE_MPS_FALLBACK=1
STAGE=${1:-all}
mkdir -p outputs/eval

if [ ! -f outputs/classifier/config.json ]; then
  echo "== Training the breed classifier"
  python train_classifier.py 2>&1 | tee outputs/eval/classifier_log.txt
fi
[ "$STAGE" = "classifier" ] && exit 0

for SET in tune main; do
  if [ "$STAGE" = "$SET" ] || [ "$STAGE" = "all" ]; then
    echo "== [$SET] generating ($(date))"
    python evaluate.py generate eval_$SET.json
    echo "== [$SET] scoring"
    python evaluate.py score eval_$SET.json
    python evaluate.py sheet eval_$SET.json --rows 8
    echo "== [$SET] done: outputs/eval/$SET/summary.md and sheet_s0.jpg ($(date))"
  fi
done
