"""Stage 1: failure-risk classifier (Spark MLlib).
Label: Failed or Interrupted = 1, Terminated = 0. Time split by trace day. Class-weighted logistic regression and GBT.
Training keeps every failure and a random share of successes (weights rebalance the classes);
evaluation is on the untouched later days. Metrics: PR-AUC and capture in the riskiest k%.
Run: spark-submit 04_stage1_classifier.py --sfx s2
"""
import numpy as np
from pyspark import StorageLevel
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from common import *

a = get_args("stage 1 classifier")
spark = get_spark("stage1_" + a.sfx)
spark.sparkContext.setLogLevel("WARN")
T = Timer()
df = load_features(spark, a.features, a.data_frac)
train_all = df.where(F.col("trace_day") <= a.train_max_day)
test = df.where(F.col("trace_day") > a.train_max_day)

cnt = {int(r["label"]): r["count"] for r in train_all.groupBy("label").count().collect()}
tr = train_all.where("label = 1").unionByName(train_all.where("label = 0").sample(False, a.neg_rate, seed=42))
tr = tr.repartition(int(os.environ.get("TRAIN_PARTS", "16"))).cache()
n_pos = tr.where("label = 1").count(); n_neg = tr.count() - n_pos
tr = tr.withColumn("w", F.when(F.col("label") == 1, n_neg / n_pos).otherwise(1.0))
T.lap("load_and_sample")
res = {"sfx": a.sfx, "train_max_day": a.train_max_day, "neg_rate": a.neg_rate, "data_frac": a.data_frac,
       "train_rows_all": cnt, "train_rows_used": {"pos": n_pos, "neg": n_neg}, "models": {}}
print(res, flush=True)


def evaluate(scored):
    n, npos = scored.agg(F.count("*"), F.sum("label")).first()
    ev = BinaryClassificationEvaluator(rawPredictionCol="score", labelCol="label")
    m = {"test_rows": n, "test_pos": int(npos), "base_rate": npos / n,
         "pr_auc": ev.evaluate(scored, {ev.metricName: "areaUnderPR"}),
         "roc_auc": ev.evaluate(scored, {ev.metricName: "areaUnderROC"}), "top": {}}
    qs = [0.999, 0.99, 0.95, 0.90, 0.80, 0.50]
    thr = scored.approxQuantile("score", qs, 0.0001)
    for q, t in zip(qs, thr):
        k, tp = scored.where(F.col("score") >= t).agg(F.count("*"), F.sum("label")).first()
        m["top"][f"{round((1 - q) * 100, 1)}%"] = {"threshold": t, "flagged_share": k / n,
                                                  "capture": (tp or 0) / npos, "precision": (tp or 0) / k}
    return m


def fit_eval(name, clf, use_retry):
    model = Pipeline(stages=feature_stages(use_retry) + [clf]).fit(tr)
    T.lap("fit_" + name)
    scored = (model.transform(test).select("label", prob1().alias("score"))
              .persist(StorageLevel.DISK_ONLY))
    res["models"][name] = evaluate(scored)
    scored.unpersist()
    T.lap("eval_" + name)
    model.write().overwrite().save(f"{a.models}/stage1_{name}")
    print(name, {k: v for k, v in res["models"][name].items() if k != "top"}, flush=True)
    return model


lr = lambda: LogisticRegression(labelCol="label", weightCol="w", maxIter=50, regParam=1e-4, elasticNetParam=0.0)
gbt = lambda: GBTClassifier(labelCol="label", weightCol="w", maxIter=40, maxDepth=5, stepSize=0.1,
                            subsamplingRate=0.8, maxBins=64, seed=42)
fit_eval("lr", lr(), True)
m_gbt = fit_eval("gbt", gbt(), True)
fit_eval("gbt_no_retry", gbt(), False)

# ---- feature ranking for the main GBT: split importance, permutation importance, mutual information
names = feature_names(m_gbt.transform(tr.limit(10)))
imp = {}
for nme, v in zip(names, m_gbt.stages[-1].featureImportances.toArray()):
    imp[group_of(nme)] = imp.get(group_of(nme), 0.0) + float(v)
res["gbt_importance"] = dict(sorted(imp.items(), key=lambda kv: -kv[1]))

tn = res["models"]["gbt"]["test_rows"] - res["models"]["gbt"]["test_pos"]
f = min(1.0, 150000 / tn)
cols = NUMERIC + RETRY + CATEG + ["label"]
fp = min(1.0, 50000 / res["models"]["gbt"]["test_pos"])   # cap positives too; weights restore the true class balance
pdf = test.where("label = 1").sample(False, fp, seed=1).select(*cols).unionByName(
    test.where("label = 0").sample(False, f, seed=1).select(*cols)).toPandas()
sw = np.where(pdf["label"] == 1, 1.0 / fp, 1.0 / f)
from sklearn.metrics import average_precision_score
from sklearn.feature_selection import mutual_info_classif


def ap(p):
    s = m_gbt.transform(spark.createDataFrame(p)).select(prob1().alias("s")).toPandas()["s"].values
    return average_precision_score(p["label"].values, s, sample_weight=sw)


base = ap(pdf); rng = np.random.default_rng(0); perm = {}
for c in NUMERIC + RETRY + CATEG:
    p2 = pdf.copy(); p2[c] = rng.permutation(p2[c].values); perm[c] = base - ap(p2)
res["permutation_importance"] = {"base_pr_auc_on_sample": base, "drop": dict(sorted(perm.items(), key=lambda kv: -kv[1]))}
X = pdf[NUMERIC + RETRY + CATEG]
mi = mutual_info_classif(X, pdf["label"], discrete_features=[c in CATEG + RETRY + ["is_dag_named", "prior_failure_in_job", "host_missing", "dag_fan_in", "dag_fan_out"] for c in X.columns], random_state=0)
res["mutual_information"] = dict(sorted(zip(X.columns, map(float, mi)), key=lambda kv: -kv[1]))
T.lap("feature_ranking")
res["timings_s"] = T.t
dump(res, f"{a.out}/stage1_metrics.json")
spark.stop()
