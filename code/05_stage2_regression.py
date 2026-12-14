"""Stage 2: peak CPU and memory regression on completed (Terminated) runs (Spark MLlib).
Targets cpu_max and mem_max are post-execution measurements used ONLY as targets.
Split: train on days < D, calibrate the safety margin on day D, test on days > D (D = --train-max-day).
Safety margin = a high quantile of (actual - predicted) on the calibration day.
Run: spark-submit 05_stage2_regression.py --sfx s2
"""
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.regression import LinearRegression, GBTRegressor
from common import *

a = get_args("stage 2 regression")
spark = get_spark("stage2_" + a.sfx)
spark.sparkContext.setLogLevel("WARN")
T = Timer()
ok = load_features(spark, a.features, a.data_frac).where("label = 0")
D = a.train_max_day
QS = [0.5, 0.9, 0.95, 0.99]
res = {"sfx": a.sfx, "calibration_day": D, "reg_rate": a.reg_rate, "data_frac": a.data_frac, "targets": {}}

# CPU_TARGET=cpu_avg sizes CPU on average use (CPU is compressible: a short burst is throttled, not killed).
# CPU_LOG=1 fits the CPU model on log1p(target) so a few extreme runs do not dominate the squared loss.
CPU_T = os.environ.get("CPU_TARGET", "cpu_max")
LOG_T = {CPU_T} if os.environ.get("CPU_LOG", "0") == "1" else set()
res["cpu_target"] = CPU_T; res["log_targets"] = sorted(LOG_T)
for target, plan in [(CPU_T, "raw_plan_cpu"), ("mem_max", "raw_plan_mem")]:
    d = ok.where(F.col(target).isNotNull()).withColumn("y_fit", F.log1p(F.col(target)) if target in LOG_T else F.col(target))
    pred = lambda mdl, dd: mdl.transform(dd).withColumn("prediction", F.expm1(F.col("prediction")) if target in LOG_T else F.col("prediction"))
    tr = d.where(F.col("trace_day") < D).sample(False, a.reg_rate, seed=42).repartition(8).cache()
    cal = d.where(F.col("trace_day") == D).sample(False, min(1.0, a.reg_rate * 5), seed=3).cache()
    te = d.where(F.col("trace_day") > D)
    out = {"train_rows": tr.count(), "calibration_rows": cal.count(), "models": {}}
    T.lap("load_" + target)
    regs = [("lin", LinearRegression(labelCol="y_fit", regParam=1e-3)),
            ("gbt", GBTRegressor(labelCol="y_fit", maxIter=40, maxDepth=6, stepSize=0.1,
                                 subsamplingRate=0.8, maxBins=64, seed=42))]
    for name, reg in regs:
        model = Pipeline(stages=feature_stages(True) + [reg]).fit(tr)
        T.lap(f"fit_{target}_{name}")
        e = F.col(target) - F.col("prediction")
        r = pred(model, te).agg(
            F.count("*").alias("n"), F.avg(F.abs(e)).alias("mae"), F.sqrt(F.avg(e * e)).alias("rmse"),
            F.avg(e).alias("bias"), F.var_pop(target).alias("var"), F.avg(target).alias("mean_actual"),
            F.avg(plan).alias("mean_request"), F.avg(F.abs(F.col(target) - F.col(plan))).alias("mae_request"),
            F.avg((F.col(target) > F.col(plan)).cast("double")).alias("share_actual_above_request")).first().asDict()
        r["r2"] = 1 - r["rmse"] ** 2 / r["var"]
        q = pred(model, cal).select(e.alias("r")).approxQuantile("r", QS, 0.001)
        r["margin_quantiles"] = {str(k): v for k, v in zip(QS, q)}
        out["models"][name] = r
        T.lap(f"eval_{target}_{name}")
        model.write().overwrite().save(f"{a.models}/stage2_{target}_{name}")
        print(target, name, {k: r[k] for k in ("n", "mae", "rmse", "r2", "mae_request")}, r["margin_quantiles"], flush=True)
        if name == "gbt":
            names = feature_names(model.transform(tr.limit(10)))
            imp = {}
            for nme, v in zip(names, model.stages[-1].featureImportances.toArray()):
                imp[group_of(nme)] = imp.get(group_of(nme), 0.0) + float(v)
            out["gbt_importance"] = dict(sorted(imp.items(), key=lambda kv: -kv[1]))
    tr.unpersist(); cal.unpersist()
    res["targets"][target] = out

res["timings_s"] = T.t
dump(res, f"{a.out}/stage2_metrics.json")
spark.stop()
