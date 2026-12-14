"""Shared helpers for BIA 678 Team E Phase 2 (Spark MLlib)."""
import argparse, json, os, time
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import VectorAssembler, OneHotEncoder
from pyspark.ml.functions import vector_to_array

BUCKET = "gs://bia678-alibaba-trace-2026"

# Pre-execution features only (Phase 1 report, section 9). cpu_max / mem_max / duration_s are never inputs.
NUMERIC = ["plan_cpu", "plan_mem", "log_instance_num", "log_task_cpu_total", "log_task_mem_total",
           "mem_to_cpu_ratio", "log_job_n_tasks", "log_job_total_cpu", "is_dag_named", "dag_fan_in",
           "dag_fan_out", "host_cpu_util_at_start", "host_mem_util_at_start", "host_missing",
           "prior_failure_in_job"]
RETRY = ["seq_no", "is_retry"]          # "retain with caution": known only when a retry is launched
CATEG = ["task_type", "trace_hour"]
KEEP = ["label", "trace_day", "cpu_max", "mem_max", "duration_s", "raw_plan_cpu", "raw_plan_mem", "cpu_avg"]


def get_args(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--sfx", default="s2", help="data suffix: s2 = 2%% job sample, full = all 1.35B instances")
    p.add_argument("--features", default=None, help="Parquet path of the feature table")
    p.add_argument("--out", default=None, help="local folder for metrics JSON/CSV")
    p.add_argument("--models", default=None, help="path for saved Spark models")
    p.add_argument("--train-max-day", type=int, default=5, help="train on trace_day <= this, test on later days")
    p.add_argument("--neg-rate", type=float, default=0.02, help="share of training negatives kept (stage 1)")
    p.add_argument("--reg-rate", type=float, default=0.02, help="share of training rows kept (stage 2)")
    p.add_argument("--data-frac", type=float, default=1.0, help="share of the data to use (scaling tests)")
    a = p.parse_args()
    a.features = a.features or f"{BUCKET}/phase2/features_{a.sfx}"
    a.out = a.out or f"/root/phase2/out_{a.sfx}"
    a.models = a.models or f"{BUCKET}/phase2/models_{a.sfx}"
    os.makedirs(a.out, exist_ok=True)
    return a


def get_spark(app):
    return (SparkSession.builder.appName(app)
            .config("spark.sql.shuffle.partitions", os.environ.get("SHUFFLE_PARTS", "16"))
            .config("spark.ui.showConsoleProgress", "false")
            # the cluster default is a BigLake Iceberg catalog the service account cannot read (403); use the session catalog
            .config("spark.sql.defaultCatalog", "spark_catalog")
            .config("spark.sql.execution.arrow.pyspark.enabled", "false")  # Arrow jar clash on this image
            .getOrCreate())


def load_features(spark, path, frac=1.0):
    df = spark.read.parquet(*path) if isinstance(path, (list, tuple)) else spark.read.parquet(path)
    if frac < 1.0:
        df = df.sample(False, frac, seed=7)
    df = df.where(F.col("plan_cpu").isNotNull() & F.col("plan_mem").isNotNull() & F.col("task_type").isNotNull())
    d = lambda c: F.col(c).cast("double")
    df = (df
          .withColumn("raw_plan_cpu", d("plan_cpu")).withColumn("raw_plan_mem", d("plan_mem"))
          .withColumn("instance_num", F.coalesce(d("instance_num"), F.lit(1.0)))
          .withColumn("log_instance_num", F.log1p(F.col("instance_num")))
          .withColumn("log_task_cpu_total", F.log1p(F.coalesce(d("task_cpu_total"), d("plan_cpu"))))
          .withColumn("log_task_mem_total", F.log1p(F.coalesce(d("task_mem_total"), d("plan_mem"))))
          .withColumn("log_job_n_tasks", F.log1p(F.coalesce(d("job_n_tasks"), F.lit(1.0))))
          .withColumn("log_job_total_cpu", F.log1p(F.coalesce(d("job_total_cpu"), d("plan_cpu"))))
          .withColumn("host_missing", F.col("host_cpu_util_at_start").isNull().cast("double")))
    if "cpu_avg" not in df.columns:   # older feature tables have no cpu_avg
        df = df.withColumn("cpu_avg", F.lit(None).cast("double"))
    for c in NUMERIC + RETRY + CATEG + ["cpu_max", "mem_max", "cpu_avg", "duration_s"]:
        df = df.withColumn(c, d(c))
    df = df.fillna(-1.0, subset=["host_cpu_util_at_start", "host_mem_util_at_start", "dag_fan_in", "dag_fan_out"])
    df = df.fillna(0.0, subset=["mem_to_cpu_ratio"])
    return df.select(*(NUMERIC + RETRY + CATEG + KEEP))


def feature_stages(use_retry=True):
    oh = [c + "_oh" for c in CATEG]
    return [OneHotEncoder(inputCols=CATEG, outputCols=oh, dropLast=False, handleInvalid="keep"),
            VectorAssembler(inputCols=NUMERIC + (RETRY if use_retry else []) + oh, outputCol="features")]


def feature_names(df):
    attrs = df.schema["features"].metadata["ml_attr"]["attrs"]
    flat = sorted([a for v in attrs.values() for a in v], key=lambda a: a["idx"])
    return [a["name"] for a in flat]


def group_of(name):
    for c in CATEG:
        if name.startswith(c + "_oh"):
            return c
    return name


def prob1(col="probability"):
    return vector_to_array(F.col(col))[1]


class Timer:
    def __init__(self): self.t = {}; self.t0 = time.time()
    def lap(self, name):
        self.t[name] = round(time.time() - self.t0, 1); self.t0 = time.time()
        print(f"[time] {name}: {self.t[name]}s", flush=True)


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
    print("wrote", path, flush=True)
