#!/bin/bash
# CPU right-sizing on average use: rebuild the full feature table with cpu_avg, re-run Stage 2 and the replay.
# Results go to out_full_cpuavg; the peak-based results in out_full are left untouched.
cd /root/phase2
set -e
B=gs://bia678-alibaba-trace-2026
bash 03_features.sh batch_instance full no > 03_features_full_v2.log 2>&1
bq extract --destination_format=PARQUET alibaba_trace.features_full "$B/phase2/features_full_v2/part-*.parquet" < /dev/null
gsutil -q -m cp -r $B/phase2/models_full/stage1_gbt $B/phase2/models_full_cpuavg/
export CPU_TARGET=cpu_avg CPU_LOG=1
S="spark-submit --driver-memory 6g --py-files common.py"
A="--sfx full_cpuavg --features $B/phase2/features_full_v2"
$S 05_stage2_regression.py $A --reg-rate 0.005 > 05_stage2_cpuavg.log 2>&1
$S 06_replay.py $A > 06_replay_cpuavg.log 2>&1
python3 make_notebooks.py
gsutil -q -m cp notebooks/*.ipynb $B/phase2/notebooks/
gsutil -q -m cp -r out_full_cpuavg $B/phase2/results/
gsutil -q cp *.py *.sh $B/phase2/code/
gsutil -q cp *.log $B/phase2/logs/
echo CPUAVG_DONE $(date -u +%T)
