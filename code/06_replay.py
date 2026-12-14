"""Right-sizing replay on the held-out days (Spark).
Decision rule (project pipeline):
  LOW predicted failure risk  -> recommended request = min(original, predicted peak + safety margin)
  HIGH predicted failure risk -> keep the original request
The risk threshold is the --risk-q quantile of the classifier score on the calibration day (no test peeking).
Compared with: original requests, and fixed-percentage cuts applied to every run.
A replay is an estimate: a run given less might have behaved differently, so every saving is reported
next to its under-allocation rate (runs whose measured peak exceeds the new request).
Run: spark-submit 06_replay.py --sfx s2
"""
import json
from pyspark.sql import functions as F
from pyspark.ml import PipelineModel
from common import *

a = get_args("replay")
spark = get_spark("replay_" + a.sfx)
spark.sparkContext.setLogLevel("WARN")
T = Timer()
D = a.train_max_day
RISK_Q = float(os.environ.get("RISK_Q", "0.95"))
s2m = json.load(open(f"{a.out}/stage2_metrics.json"))
cpu_t = s2m.get("cpu_target", "cpu_max")            # which CPU measurement the request is sized on
cpu_log = cpu_t in s2m.get("log_targets", [])
margins = {t: s2m["targets"][t]["models"]["gbt"]["margin_quantiles"] for t in (cpu_t, "mem_max")}
clf = PipelineModel.load(f"{a.models}/stage1_gbt")
reg_cpu = PipelineModel.load(f"{a.models}/stage2_{cpu_t}_gbt")
reg_mem = PipelineModel.load(f"{a.models}/stage2_mem_max_gbt")
df = load_features(spark, a.features, a.data_frac)
base_cols = df.columns


def score(d):
    d = clf.transform(d).withColumn("risk", prob1()).select(*base_cols, "risk")
    d = reg_cpu.transform(d).withColumn("pred_cpu", F.expm1(F.col("prediction")) if cpu_log else F.col("prediction")).select(*base_cols, "risk", "pred_cpu")
    return reg_mem.transform(d).withColumnRenamed("prediction", "pred_mem").select(*base_cols, "risk", "pred_cpu", "pred_mem")


thr = score(df.where(F.col("trace_day") == D).sample(False, 0.2, seed=5)).approxQuantile("risk", [RISK_Q], 0.0005)[0]
T.lap("risk_threshold")
te = score(df.where(F.col("trace_day") > D))
low = F.col("risk") < thr
hrs = F.col("duration_s") / 3600.0

# candidate request columns: name -> (cpu expression, mem expression)
pol = {"original": (F.col("raw_plan_cpu"), F.col("raw_plan_mem"))}
for c in (10, 20, 30):
    pol[f"fixed_cut_{c}pct"] = (F.col("raw_plan_cpu") * (1 - c / 100), F.col("raw_plan_mem") * (1 - c / 100))
for q in ("0.9", "0.95", "0.99"):
    rc = F.least(F.col("raw_plan_cpu"), F.greatest(F.col("pred_cpu") + margins[cpu_t][q], F.lit(5.0)))
    rm = F.least(F.col("raw_plan_mem"), F.greatest(F.col("pred_mem") + margins["mem_max"][q], F.lit(0.01)))
    pol[f"model_q{q}_no_gate"] = (rc, rm)
    pol[f"model_q{q}_risk_gated"] = (F.when(low, rc).otherwise(F.col("raw_plan_cpu")),
                                     F.when(low, rm).otherwise(F.col("raw_plan_mem")))

done = (F.col("label") == 0) & F.col(cpu_t).isNotNull() & F.col("duration_s").isNotNull()
done_m = done & F.col("mem_max").isNotNull()
aggs = [F.count("*").alias("n_all"), F.sum("label").alias("n_failed"),
        F.sum(low.cast("int")).alias("n_low_risk"),
        F.sum((low & (F.col("label") == 1)).cast("int")).alias("failed_in_low_risk"),
        F.sum(done.cast("int")).alias("n_replay_cpu"), F.sum(done_m.cast("int")).alias("n_replay_mem"),
        F.sum(F.when(done, F.col(cpu_t) / 100 * hrs)).alias("peak_core_hours"),
        F.sum(F.when(done_m, F.col("mem_max") * hrs)).alias("peak_mem_unit_hours")]
for k, (c, m) in pol.items():
    aggs += [F.sum(F.when(done, c / 100 * hrs)).alias(k + "__core_hours"),
             F.sum(F.when(done_m, m * hrs)).alias(k + "__mem_unit_hours"),
             F.sum((done & (F.col(cpu_t) > c)).cast("int")).alias(k + "__cpu_short"),
             F.sum((done & (F.col(cpu_t) > c) & (F.col(cpu_t) <= F.col("raw_plan_cpu"))).cast("int")).alias(k + "__cpu_newly_short"),
             F.sum((done_m & (F.col("mem_max") > m)).cast("int")).alias(k + "__mem_short"),
             F.sum((done_m & (F.col("mem_max") > m) & (F.col("mem_max") <= F.col("raw_plan_mem"))).cast("int")).alias(k + "__mem_newly_short"),
             F.sum((done & (F.col("cpu_m" + "ax") > c)).cast("int")).alias(k + "__cpu_peak_above"),
             F.sum(((F.col("label") == 1) & (c < F.col("raw_plan_cpu"))).cast("int")).alias(k + "__failed_runs_shrunk")]
r = te.agg(*aggs).first().asDict()
T.lap("replay_aggregate")

res = {"sfx": a.sfx, "test_days": f"> {D}", "cpu_target": cpu_t, "risk_quantile": RISK_Q, "risk_threshold": thr, "margins": margins,
       "totals": {k: r[k] for k in r if "__" not in k}, "policies": {}}
o = r["original__core_hours"]; om = r["original__mem_unit_hours"]
for k in pol:
    g = lambda s: r[f"{k}__{s}"]
    res["policies"][k] = {
        "core_hours": g("core_hours"), "cpu_saving_pct": 100 * (1 - g("core_hours") / o),
        "core_hours_reclaimed": o - g("core_hours"),
        "cpu_short_pct": 100 * g("cpu_short") / r["n_replay_cpu"],
        "cpu_newly_short_pct": 100 * g("cpu_newly_short") / r["n_replay_cpu"],
        "mem_unit_hours": g("mem_unit_hours"), "mem_saving_pct": 100 * (1 - g("mem_unit_hours") / om),
        "mem_short_pct": 100 * g("mem_short") / r["n_replay_mem"],
        "mem_newly_short_pct": 100 * g("mem_newly_short") / r["n_replay_mem"],
        "cpu_peak_above_pct": 100 * g("cpu_peak_above") / r["n_replay_cpu"],
        "failed_runs_shrunk": g("failed_runs_shrunk")}
    print(k, {x: round(v, 3) for x, v in res["policies"][k].items()}, flush=True)
res["timings_s"] = T.t
dump(res, f"{a.out}/replay_metrics.json")

# small sample for the demo
cols = ["task_type", "raw_plan_cpu", "raw_plan_mem", "cpu_max", "cpu_avg", "mem_max", "duration_s", "label", "risk", "pred_cpu", "pred_mem"]
te.where(done_m).sample(False, min(1.0, 20000 / max(1, r["n_replay_mem"])), seed=9).select(*cols).toPandas().to_csv(f"{a.out}/replay_sample.csv", index=False)
te.where("label = 1").sample(False, min(1.0, 2000 / max(1, r["n_failed"])), seed=9).select(*cols).toPandas().to_csv(f"{a.out}/replay_sample_failed.csv", index=False)
spark.stop()
