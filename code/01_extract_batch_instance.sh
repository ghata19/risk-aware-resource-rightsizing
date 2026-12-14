#!/bin/bash
# Stream batch_instance.tar.gz -> uncompressed CSV shards in GCS (no local disk), for a BigQuery load.
set -euo pipefail
B=gs://bia678-alibaba-trace-2026
DST=$B/staging/csv/batch_instance
echo "start $(date -u +%FT%TZ)"
gsutil cat $B/batch_instance.tar.gz | tar -xzOf - | split -C 2000m -d -a 4 --filter="gsutil -q cp - $DST/part_\$FILE.csv && echo done \$FILE \$(date -u +%T)" - p
echo "finished $(date -u +%FT%TZ)"
gsutil ls -l $DST/ | tail -3
