#!/bin/bash
Q() { bq query --use_legacy_sql=false --format=csv --max_rows=60 "$1" 2>&1 < /dev/null; echo ---; }
Q "SELECT MIN(time_stamp) mn, MAX(time_stamp) mx, COUNT(DISTINCT machine_id) m, COUNTIF(cpu_util_percent IS NULL) nc, COUNTIF(mem_util_percent IS NULL) nm FROM alibaba_trace.machine_usage"
Q "SELECT gap, COUNT(*) n FROM (SELECT time_stamp - LAG(time_stamp) OVER (PARTITION BY machine_id ORDER BY time_stamp) gap FROM alibaba_trace.machine_usage WHERE machine_id IN ('m_1','m_2','m_100','m_2000')) GROUP BY gap ORDER BY n DESC LIMIT 12"
Q "SELECT REGEXP_EXTRACT(task_name, r'^[A-Za-z]+') pfx, task_type, COUNT(*) n FROM alibaba_trace.batch_task GROUP BY 1,2 ORDER BY n DESC LIMIT 25"
Q "SELECT task_name, job_name, task_type, instance_num, plan_cpu, plan_mem, start_time, end_time, trace_day FROM alibaba_trace.batch_task WHERE task_type='1' LIMIT 8"
Q "SELECT * FROM alibaba_trace.batch_instance_s2 LIMIT 5"
Q "SELECT CAST(FLOOR(start_time/86400) AS INT64) d, COUNT(*) n, COUNTIF(status IN ('Failed','Interrupted')) f, COUNTIF(status='Terminated') ok FROM alibaba_trace.batch_instance_s2 GROUP BY 1 ORDER BY 1"
Q "SELECT column_name, data_type FROM alibaba_trace.INFORMATION_SCHEMA.COLUMNS WHERE table_name IN ('machine_usage','machine_meta')"
