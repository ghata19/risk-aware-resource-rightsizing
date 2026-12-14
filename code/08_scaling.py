"""Scaling test (Spark on YARN): the Stage 1 workload at a given share of the data and executor count.
Data share is taken by reading every k-th Parquet file, so less data really means less I/O.
Steps timed: (1) full scan + shuffle aggregate, (2) build the training sample, (3) fit a 10-tree GBT, (4) score the test days.
Also records shuffle bytes and peak executor memory from Spark's status API.
Run: spark-submit --num-executors 4 --executor-cores 2 08_scaling.py --sfx full --data-frac 0.5
"""
import json, urllib.request
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier
from common import *

a = get_args("scaling test")
spark = get_spark("scaling_%s" % a.data_frac)
sc = spark.sparkContext
sc.setLogLevel("WARN")
p = spark._jvm.org.apache.hadoop.fs.Path(a.features)
fs = p.getFileSystem(spark._jsc.hadoopConfiguration())
files = sorted(str(s.getPath()) for s in fs.listStatus(p) if str(s.getPath()).endswith(".parquet"))
k = max(1, round(len(files) * a.data_frac))
use = [files[int(i * len(files) / k)] for i in range(k)]
T = Timer()
df = load_features(spark, use)
agg = df.groupBy("trace_day", "task_type").agg(F.count("*").alias("n"), F.sum("label").alias("f")).collect()
rows = sum(r["n"] for r in agg); fails = sum(r["f"] for r in agg)
T.lap("scan_aggregate")
train = df.where(F.col("trace_day") <= a.train_max_day)
tr = train.where("label = 1").unionByName(train.where("label = 0").sample(False, a.neg_rate, seed=42)).repartition(16).cache()
n_tr = tr.count(); n_pos = tr.where("label = 1").count()
tr = tr.withColumn("w", F.when(F.col("label") == 1, (n_tr - n_pos) / n_pos).otherwise(1.0))
T.lap("build_training_sample")
model = Pipeline(stages=feature_stages(True) + [GBTClassifier(labelCol="label", weightCol="w", maxIter=10, maxDepth=5, maxBins=64, seed=42)]).fit(tr)
T.lap("fit_gbt_10_trees")
s = model.transform(df.where(F.col("trace_day") > a.train_max_day)).select("label", prob1().alias("score"))
r = s.agg(F.count("*").alias("n"), F.sum("label").alias("pos"), F.sum(((F.col("score") > 0.5) & (F.col("label") == 1)).cast("int")).alias("tp")).first()
T.lap("score_test_days")
out = {"data_frac": a.data_frac, "files": len(use), "rows": rows, "failures": fails, "train_rows": n_tr, "test_rows": r["n"],
       "executors": int(sc.getConf().get("spark.executor.instances", "0")), "executor_cores": int(sc.getConf().get("spark.executor.cores", "0")),
       "timings_s": T.t, "total_s": round(sum(T.t.values()), 1)}
try:
    ex = json.load(urllib.request.urlopen("%s/api/v1/applications/%s/allexecutors" % (sc.uiWebUrl, sc.applicationId), timeout=20))
    ex = [e for e in ex if e["id"] != "driver"]
    out["shuffle_read_gb"] = round(sum(e["totalShuffleRead"] for e in ex) / 2**30, 3)
    out["shuffle_write_gb"] = round(sum(e["totalShuffleWrite"] for e in ex) / 2**30, 3)
    out["input_gb"] = round(sum(e["totalInputBytes"] for e in ex) / 2**30, 3)
    pk = [e.get("peakMemoryMetrics", {}) for e in ex]
    out["peak_executor_heap_gb"] = round(max([m.get("JVMHeapMemory", 0) for m in pk] or [0]) / 2**30, 3)
    out["peak_executor_offheap_gb"] = round(max([m.get("JVMOffHeapMemory", 0) + m.get("OffHeapExecutionMemory", 0) for m in pk] or [0]) / 2**30, 3)
    out["executors_seen"] = len(ex)
except Exception as e:
    out["status_api_error"] = str(e)[:200]
with open("%s/scaling.jsonl" % a.out, "a") as f:
    f.write(json.dumps(out, default=float) + "\n")
print("SCALING", json.dumps(out, default=float), flush=True)
spark.stop()
