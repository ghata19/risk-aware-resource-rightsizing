#!/bin/bash
# Runs the rest of the pipeline on the cluster: sample (s2) stage 2 + replay, then all three stages on the full data.
cd /root/phase2
S="spark-submit --driver-memory 6g --py-files common.py"
while pgrep -f 04_stage1_classifier.py > /dev/null; do sleep 10; done
gsutil -q cp *.py *.sh gs://bia678-alibaba-trace-2026/phase2/code/
set -e
$S 05_stage2_regression.py --sfx s2 --reg-rate 0.05 > 05_stage2_s2.log 2>&1
$S 06_replay.py --sfx s2 > 06_replay_s2.log 2>&1
echo SAMPLE_DONE $(date -u +%T)
$S 04_stage1_classifier.py --sfx full --neg-rate 0.005 > 04_stage1_full.log 2>&1
$S 05_stage2_regression.py --sfx full --reg-rate 0.005 > 05_stage2_full.log 2>&1
$S 06_replay.py --sfx full > 06_replay_full.log 2>&1
echo FULL_DONE $(date -u +%T)
