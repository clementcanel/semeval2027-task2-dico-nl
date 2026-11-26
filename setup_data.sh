#!/usr/bin/env bash
set -euo pipefail
TASK_URL="https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI"
TASK_COMMIT="2c3e909bfa263a583976d30e2f3fcfc43fedff20"
DEST="$(dirname "$0")/external/SemEval-2027-Task-2-DiCo-NLI"
if [ ! -d "$DEST/.git" ]; then
  git clone --quiet "$TASK_URL" "$DEST"
fi
git -C "$DEST" fetch --quiet origin
git -C "$DEST" checkout --quiet "$TASK_COMMIT"
ls "$DEST/final_data/train/dico_nli_train_track1_participant_labeled.csv" \
   "$DEST/final_data/dev/dico_nli_dev_track1_reference.csv" >/dev/null
echo "task data ready at $DEST (commit $TASK_COMMIT)"
