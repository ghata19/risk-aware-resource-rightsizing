#!/bin/bash
# Feature engineering in BigQuery. Usage: bash 03_features.sh <source_instance_table> <suffix> [dims yes|no]
# Pre-execution features only; cpu_max/mem_max/duration are kept as Stage-2 targets and replay inputs, never as classifier inputs.
set -euo pipefail
SRC=${1:-batch_instance_s2}; SFX=${2:-s2}; DIMS=${3:-yes}
DS=alibaba_trace
Q() { echo "== $1"; bq query --use_legacy_sql=false --format=csv --quiet "$2" < /dev/null; }

if [ "$DIMS" = yes ]; then
Q task_features "
CREATE OR REPLACE TABLE $DS.task_features AS
WITH t AS (
  SELECT job_name, task_name, SAFE_CAST(task_type AS INT64) AS task_type, plan_cpu, plan_mem, instance_num,
    REGEXP_CONTAINS(task_name, r'^[A-Za-z]+[0-9]+(_[0-9]+)*(_[A-Za-z][A-Za-z0-9]*)?$') AS is_dag_named,
    SAFE_CAST(REGEXP_EXTRACT(task_name, r'^[A-Za-z]+([0-9]+)') AS INT64) AS dag_id,
    REGEXP_EXTRACT_ALL(task_name, r'_([0-9]+)') AS parents
  FROM $DS.batch_task),
ch AS (
  SELECT job_name, SAFE_CAST(p AS INT64) AS pid, COUNT(*) AS fan_out
  FROM t, UNNEST(parents) p WHERE is_dag_named GROUP BY 1, 2),
j AS (
  SELECT job_name, COUNT(*) AS job_n_tasks, SUM(plan_cpu * instance_num) AS job_total_cpu
  FROM $DS.batch_task GROUP BY 1)
SELECT t.job_name, t.task_name, t.task_type, t.plan_cpu, t.plan_mem, t.instance_num,
  t.plan_cpu * t.instance_num AS task_cpu_total,
  t.plan_mem * t.instance_num AS task_mem_total,
  SAFE_DIVIDE(t.plan_mem, t.plan_cpu / 100) AS mem_to_cpu_ratio,
  j.job_n_tasks, j.job_total_cpu,
  CAST(t.is_dag_named AS INT64) AS is_dag_named,
  IF(t.is_dag_named, ARRAY_LENGTH(t.parents), NULL) AS dag_fan_in,
  IF(t.is_dag_named, IFNULL(ch.fan_out, 0), NULL) AS dag_fan_out
FROM t JOIN j USING (job_name)
LEFT JOIN ch ON t.is_dag_named AND ch.job_name = t.job_name AND ch.pid = t.dag_id"

Q machine_usage_60s "
CREATE OR REPLACE TABLE $DS.machine_usage_60s CLUSTER BY machine_id AS
SELECT machine_id, DIV(time_stamp, 60) AS b60,
  ARRAY_AGG(cpu_util_percent IGNORE NULLS ORDER BY time_stamp DESC LIMIT 1)[SAFE_OFFSET(0)] AS cpu_util,
  ARRAY_AGG(mem_util_percent IGNORE NULLS ORDER BY time_stamp DESC LIMIT 1)[SAFE_OFFSET(0)] AS mem_util
FROM $DS.machine_usage GROUP BY 1, 2"
fi

Q features_$SFX "
CREATE OR REPLACE TABLE $DS.features_$SFX
PARTITION BY RANGE_BUCKET(trace_day, GENERATE_ARRAY(0, 10, 1)) AS
WITH jf AS (
  SELECT job_name, MIN(end_time) AS first_fail_end
  FROM $DS.$SRC WHERE status IN ('Failed', 'Interrupted') AND end_time > 0 GROUP BY 1)
SELECT
  FARM_FINGERPRINT(i.job_name) AS job_id,
  IF(i.status = 'Terminated', 0, 1) AS label,
  CAST(DIV(i.start_time, 86400) AS INT64) AS trace_day,
  CAST(DIV(MOD(i.start_time, 86400), 3600) AS INT64) AS trace_hour,
  t.task_type, t.plan_cpu, t.plan_mem, t.instance_num, t.task_cpu_total, t.task_mem_total, t.mem_to_cpu_ratio,
  t.job_n_tasks, t.job_total_cpu, t.is_dag_named, t.dag_fan_in, t.dag_fan_out,
  COALESCE(u1.cpu_util, u2.cpu_util) AS host_cpu_util_at_start,
  COALESCE(u1.mem_util, u2.mem_util) AS host_mem_util_at_start,
  IF(jf.first_fail_end < i.start_time, 1, 0) AS prior_failure_in_job,
  i.seq_no, IF(i.seq_no > 1, 1, 0) AS is_retry,
  i.cpu_max, i.mem_max, i.cpu_avg, i.mem_avg,
  IF(i.end_time > i.start_time, i.end_time - i.start_time, NULL) AS duration_s
FROM $DS.$SRC i
LEFT JOIN $DS.task_features t ON t.job_name = i.job_name AND t.task_name = i.task_name
LEFT JOIN jf ON jf.job_name = i.job_name
LEFT JOIN $DS.machine_usage_60s u1 ON u1.machine_id = i.machine_id AND u1.b60 = DIV(i.start_time, 60) - 1
LEFT JOIN $DS.machine_usage_60s u2 ON u2.machine_id = i.machine_id AND u2.b60 = DIV(i.start_time, 60) - 2
WHERE i.status IN ('Terminated', 'Failed', 'Interrupted')"

Q checks "
SELECT COUNT(*) AS n_rows, SUM(label) AS pos, ROUND(100 * AVG(label), 4) AS pos_pct,
  COUNTIF(task_type IS NULL) AS no_task, COUNTIF(plan_cpu IS NULL) AS no_plan,
  ROUND(100 * COUNTIF(host_cpu_util_at_start IS NOT NULL) / COUNT(*), 2) AS host_cov_pct,
  ROUND(100 * AVG(IF(label = 1, prior_failure_in_job, NULL)), 2) AS prior_fail_pos_pct,
  ROUND(100 * AVG(IF(label = 0, prior_failure_in_job, NULL)), 2) AS prior_fail_neg_pct,
  ROUND(100 * AVG(IF(is_retry = 1, label, NULL)), 2) AS fail_pct_retry,
  ROUND(100 * AVG(IF(dag_fan_in = 0, label, NULL)), 3) AS fail_pct_root,
  ROUND(100 * AVG(IF(dag_fan_in = 1, label, NULL)), 3) AS fail_pct_1parent
FROM $DS.features_$SFX"
echo ALLDONE
