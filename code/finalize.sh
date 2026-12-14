#!/bin/bash
# Waits for the scaling tests, rebuilds the notebooks with their results, and backs everything up to the bucket.
cd /root/phase2
B=gs://bia678-alibaba-trace-2026/phase2
while pgrep -f run_scaling.sh > /dev/null; do sleep 20; done
python3 make_notebooks.py
ls -la notebooks
gsutil -q -m cp notebooks/*.ipynb $B/notebooks/
gsutil -q -m cp -r out_s2 out_full $B/results/
gsutil -q cp *.py *.sh $B/code/
gsutil -q cp *.log $B/logs/
gsutil ls $B/notebooks/
echo FINALIZED $(date -u +%T)
