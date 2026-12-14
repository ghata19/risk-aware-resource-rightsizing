#!/bin/bash
# Full-data path: wait for the CSV shards, load all of batch_instance into BigQuery (loads are free),
# validate against the Phase 1 full-scan counts, build the full feature table, export it to Parquet.
set -euo pipefail
cd /root/phase2
B=gs://bia678-alibaba-trace-2026
DS=alibaba_trace
while pgrep -f 01_extract_batch_instance.sh > /dev/null; do sleep 30; done
grep -q '^finished' 01_extract.log || { echo "extraction did not finish cleanly"; exit 1; }
echo "load start $(date -u +%T)"
bq load --replace --source_format=CSV --clustering_fields=job_name $DS.batch_instance "$B/staging/csv/batch_instance/part_*.csv" \
  instance_name:STRING,task_name:STRING,job_name:STRING,task_type:STRING,status:STRING,start_time:INTEGER,end_time:INTEGER,machine_id:STRING,seq_no:INTEGER,total_seq_no:INTEGER,cpu_avg:FLOAT,cpu_max:FLOAT,mem_avg:FLOAT,mem_max:FLOAT < /dev/null
echo "load done $(date -u +%T)"
bq query --use_legacy_sql=false --format=csv --quiet "SELECT status, COUNT(*) n FROM $DS.batch_instance GROUP BY 1 ORDER BY n DESC" < /dev/null
N=$(bq query --use_legacy_sql=false --format=csv --quiet "SELECT COUNT(*) FROM $DS.batch_instance" < /dev/null | tail -1)
echo "rows loaded: $N (Phase 1 full scan: 1351255775)"
[ "$N" = "1351255775" ] || { echo "ROW COUNT MISMATCH - stopping"; exit 1; }
bash 03_features.sh batch_instance full no
bq extract --destination_format=PARQUET $DS.features_full "$B/phase2/features_full/part-*.parquet" < /dev/null
gsutil du -sh $B/phase2/features_full
echo "FULL_DATA_READY $(date -u +%T)"
