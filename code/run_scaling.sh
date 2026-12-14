#!/bin/bash
# Scaling tests: data share 25-100% at 4 executors, then 1-3 executors at 25% of the data (4 comes from the first loop).
# Executors are 2 cores / 4 GB each on the 2-worker cluster, with dynamic allocation off so the count is fixed.
cd /root/phase2
S="spark-submit --driver-memory 4g --py-files common.py --conf spark.dynamicAllocation.enabled=false --executor-cores 2 --executor-memory 4g"
for f in 0.25 0.5 0.75 1.0; do $S --num-executors 4 08_scaling.py --sfx full --data-frac $f > 08_scaling_d$f.log 2>&1; done
for n in 1 2 3; do $S --num-executors $n 08_scaling.py --sfx full --data-frac 0.25 > 08_scaling_e$n.log 2>&1; done
gsutil -q cp out_full/scaling.jsonl gs://bia678-alibaba-trace-2026/phase2/results/out_full/
echo SCALING_DONE $(date -u +%T)
