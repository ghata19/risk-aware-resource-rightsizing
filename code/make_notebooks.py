"""Builds and executes the Phase 2 notebooks from the saved results (no Spark needed).
Each notebook shows the stage's source code, the command that ran it, and the results it wrote.
Run: python3 make_notebooks.py   (from /root/phase2)
"""
import os
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

SETUP = '''import json, os
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Code, display
pd.options.display.float_format = "{:,.4f}".format
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # fixed categorical order, checked for colour-blind separation
plt.rcParams.update({"figure.figsize": (8, 4.2), "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#999999",
                     "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "font.size": 9})
def load(sfx, name):
    p = "out_%s/%s.json" % (sfx, name)
    return json.load(open(p)) if os.path.exists(p) else None
SETS = {"full_cpuavg": "Full trace, CPU sized on average use (cpu_avg)", "full": "Full trace, CPU sized on peak (cpu_max)", "s2": "2% job sample"}'''

NB = {}

NB["01_feature_engineering"] = [
("md", "# 1. Feature engineering at full scale (BigQuery)\nBIA 678 Team E. All 1.35 billion batch_instance rows are streamed from the tar archive into CSV shards, loaded into BigQuery, validated against the Phase 1 full scan, joined to tasks, jobs and host load, and exported to Parquet for Spark.\n\nOnly pre-execution information is used as a feature. cpu_max, mem_max and duration are kept as Stage 2 targets and replay inputs only."),
("code", SETUP),
("md", "## Validation against Phase 1\nValues read from the run logs (07_full_data.log and 03_features_s2.log)."),
("code", '''checks = pd.DataFrame({
 "Full trace": {"batch_instance rows loaded": 1351255775, "resolved runs in feature table": 1339814239, "failures (Failed + Interrupted)": 2253143,
                "failure rate %": 0.1682, "runs with a host-load reading %": 93.67, "failures after an earlier failure in the job %": 35.35,
                "successes after an earlier failure in the job %": 4.51, "failure rate of retries %": 52.72},
 "2% job sample": {"batch_instance rows loaded": 28344275, "resolved runs in feature table": 28109704, "failures (Failed + Interrupted)": 45103,
                "failure rate %": 0.1605, "runs with a host-load reading %": 93.25, "failures after an earlier failure in the job %": 18.97,
                "successes after an earlier failure in the job %": 5.83, "failure rate of retries %": 10.44}})
checks.style.format("{:,.2f}")'''),
("md", "The full-trace row count, status counts and failure count equal the Phase 1 full-scan figures exactly. The sample understates how strongly retries and earlier failures in a job predict failure."),
("md", "## Step 1: stream the archive into CSV shards"), ("code", 'print(open("01_extract_batch_instance.sh").read())'),
("md", "## Step 2: load, validate, build features, export"), ("code", 'print(open("07_full_data.sh").read())'),
("md", "## Feature SQL\nHost load uses the last reading from the one to two minutes before the run starts, so no future data is used. prior_failure_in_job counts only failures that ended before this run started."),
("code", 'print(open("03_features.sh").read())'),
]

NB["02_stage1_failure_classifier"] = [
("md", "# 2. Stage 1: failure-risk classifier (Spark MLlib)\nLabel: Failed or Interrupted = 1, Terminated = 0. Train on trace days 0-5, test on days 6-7. Class-weighted logistic regression and gradient-boosted trees. Training keeps every failure plus a random share of successes; evaluation is on every run of the test days.\n\nCommand: spark-submit --py-files common.py 04_stage1_classifier.py --sfx full --neg-rate 0.005"),
("code", SETUP),
("md", "## Results"),
("code", '''names = {"lr": "Logistic regression", "gbt": "Gradient-boosted trees", "gbt_no_retry": "GBT without retry features"}
for sfx, title in SETS.items():
    m = load(sfx, "stage1_metrics")
    if not m: continue
    g = m["models"]["gbt"]
    print("%s: %s test runs, %s failures (base rate %.4f%%); trained on %s failures + %s sampled successes" % (
        title, format(g["test_rows"], ","), format(g["test_pos"], ","), 100 * g["base_rate"],
        format(m["train_rows_used"]["pos"], ","), format(m["train_rows_used"]["neg"], ",")))
    t = pd.DataFrame({names[k]: {"PR-AUC": v["pr_auc"], "PR-AUC / base rate": v["pr_auc"] / v["base_rate"], "ROC-AUC": v["roc_auc"],
         "Failures caught, riskiest 1%": v["top"]["1.0%"]["capture"], "Failures caught, riskiest 5%": v["top"]["5.0%"]["capture"],
         "Precision, riskiest 1%": v["top"]["1.0%"]["precision"]} for k, v in m["models"].items()}).T
    display(t)'''),
("md", "Accuracy is not reported: always predicting success is about 99.8% accurate and useless."),
("code", '''m = load("full", "stage1_metrics") or load("s2", "stage1_metrics")
fig, ax = plt.subplots()
for i, (k, v) in enumerate(m["models"].items()):
    xs = sorted(float(t.rstrip("%")) for t in v["top"]); ys = [100 * v["top"]["%s%%" % x]["capture"] for x in xs]
    ax.plot(xs, ys, color=C[i], lw=2, marker="o", ms=5, label=names[k])
    ax.annotate(names[k], (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", color="#191919", fontsize=8)
ax.plot([0.1, 50], [0.1, 50], color="#999999", lw=1, ls="--", label="Random flagging")
ax.set_xscale("log"); ax.set_xticks([0.1, 1, 5, 10, 20, 50]); ax.set_xticklabels(["0.1%", "1%", "5%", "10%", "20%", "50%"])
ax.set_xlabel("Riskiest share of runs flagged"); ax.set_ylabel("% of failures caught"); ax.set_xlim(0.08, 260)
ax.set_title("Failures caught by flagging the riskiest runs (%s)" % SETS[m["sfx"]]); ax.legend(frameon=False, loc="upper left"); plt.show()'''),
("md", "## Feature ranking for the main GBT\nPermutation importance is the drop in PR-AUC when one feature is shuffled on a test sample."),
("code", '''rank = pd.DataFrame({"Permutation (PR-AUC drop)": m["permutation_importance"]["drop"], "Split importance": m["gbt_importance"],
                     "Mutual information": m["mutual_information"]}).sort_values("Permutation (PR-AUC drop)", ascending=False)
display(rank)
s = rank["Permutation (PR-AUC drop)"].head(12)[::-1]
fig, ax = plt.subplots(figsize=(8, 4.5)); ax.barh(s.index, s.values, color=C[0], height=0.6)
ax.set_xlabel("Drop in PR-AUC when the feature is shuffled"); ax.grid(axis="y", visible=False)
ax.set_title("Permutation importance, top 12 (%s)" % SETS[m["sfx"]]); plt.show()'''),
("md", "## Source"), ("code", 'print(open("common.py").read())'), ("code", 'print(open("04_stage1_classifier.py").read())'),
]

NB["03_stage2_peak_usage_regression"] = [
("md", "# 3. Stage 2: peak CPU and memory regression (Spark MLlib)\nTrained only on completed (Terminated) runs. Targets cpu_max (100 = one core) and mem_max (normalised) are post-execution measurements used only as targets. Train on days 0-4, calibrate the safety margin on day 5, test on days 6-7.\n\nCommand: spark-submit --py-files common.py 05_stage2_regression.py --sfx full --reg-rate 0.005"),
("code", SETUP),
("code", '''for sfx, title in SETS.items():
    m = load(sfx, "stage2_metrics")
    if not m: continue
    for target, label in [(m.get("cpu_target", "cpu_max"), "CPU"), ("mem_max", "Peak memory")]:
        t = m["targets"][target]
        print("%s | %s | %s test runs, %s training rows" % (title, label, format(t["models"]["gbt"]["n"], ","), format(t["train_rows"], ",")))
        d = pd.DataFrame({{"lin": "Linear regression", "gbt": "Gradient-boosted trees"}[k]: {"MAE": v["mae"], "RMSE": v["rmse"], "R2": v["r2"],
             "MAE if the request were the prediction": v["mae_request"], "Mean measured peak": v["mean_actual"], "Mean request": v["mean_request"],
             "Share of runs with peak above request": v["share_actual_above_request"]} for k, v in t["models"].items()}).T
        display(d)'''),
("md", "## Safety margins\nQuantiles of (measured peak - predicted peak) on the calibration day. The recommended request is the prediction plus one of these, never more than the original request."),
("code", '''m = load("full_cpuavg", "stage2_metrics") or load("full", "stage2_metrics") or load("s2", "stage2_metrics")
display(pd.DataFrame({lab: {"P%d" % round(float(q) * 100): v for q, v in m["targets"][t]["models"]["gbt"]["margin_quantiles"].items()}
                      for t, lab in [(m.get("cpu_target", "cpu_max"), "CPU margin"), ("mem_max", "Peak memory margin")]}).T)
display(pd.DataFrame({lab: m["targets"][t]["gbt_importance"] for t, lab in [(m.get("cpu_target", "cpu_max"), "CPU: split importance"), ("mem_max", "Peak memory: split importance")]}))'''),
("md", "Peak CPU is close to unpredictable from pre-run features, and the measured peak is above the request in about half of completed runs, so CPU has no headroom to cut on a peak basis. Peak memory is predicted much better than the request predicts it."),
("md", "## Source"), ("code", 'print(open("05_stage2_regression.py").read())'),
]

NB["04_rightsizing_replay"] = [
("md", "# 4. Right-sizing replay on the held-out days (Spark)\nDecision rule: low predicted failure risk -> request = min(original, predicted peak + safety margin); high risk -> keep the original request. The risk threshold is the 95th percentile of the classifier score on the calibration day.\n\nA replay is an estimate: a run given less might have behaved differently. Newly short = the measured peak fits the original request but not the new one.\n\nCommand: spark-submit --py-files common.py 06_replay.py --sfx full"),
("code", SETUP),
("code", '''def pname(k):
    fixed = {"original": "Original requests", "fixed_cut_10pct": "Fixed 10% cut", "fixed_cut_20pct": "Fixed 20% cut", "fixed_cut_30pct": "Fixed 30% cut"}
    if k in fixed: return fixed[k]
    return "Model + P%d margin, %s" % (round(float(k.split("_q")[1].split("_")[0]) * 100), "risk-gated" if k.endswith("risk_gated") else "no risk gate")
tabs = {}
for sfx, title in SETS.items():
    m = load(sfx, "replay_metrics")
    if not m: continue
    t = m["totals"]
    print("%s: %s runs replayed, %.1f%% rated low risk, %s requested core-hours, %s failed runs in the test days" % (
        title, format(t["n_replay_cpu"], ","), 100 * t["n_low_risk"] / t["n_all"], format(round(m["policies"]["original"]["core_hours"]), ","), format(t["n_failed"], ",")))
    d = pd.DataFrame(m["policies"]).T; d.index = [pname(k) for k in d.index]
    d = d[["cpu_saving_pct", "cpu_newly_short_pct", "core_hours_reclaimed", "mem_saving_pct", "mem_newly_short_pct", "failed_runs_shrunk"]]
    d.columns = ["CPU saved %", "CPU newly short %", "Core-hours reclaimed", "Memory saved %", "Memory newly short %", "Failed runs shrunk"]
    tabs[sfx] = d; display(d.style.format("{:,.2f}"))'''),
("code", '''sfx = "full" if "full" in tabs else "s2"; d = tabs[sfx]
grp = lambda i: 0 if "Fixed" in i else (1 if "no risk gate" in i else 2)
labs = ["Fixed cut for every run", "Model, no risk gate", "Model, risk-gated"]
fig, ax = plt.subplots(figsize=(8, 4.6))
for gi in range(3):
    s = d[[grp(i) == gi and "Original" not in i for i in d.index]]
    ax.scatter(s["Memory newly short %"], s["Memory saved %"], s=70, color=C[gi], edgecolor="white", linewidth=2, label=labs[gi], zorder=3)
    for i, r in s.iterrows():
        short = i.replace("Fixed ", "").replace(" cut", "").replace("Model + ", "").split(" margin")[0]
        ax.annotate(short, (r["Memory newly short %"], r["Memory saved %"]), xytext=(7, 4), textcoords="offset points", fontsize=8, color="#191919")
ax.set_xlabel("Runs newly left short of memory (%)"); ax.set_ylabel("Requested memory saved (%)")
ax.set_title("Memory: saving against under-allocation (%s). Up and left is better." % SETS[sfx]); ax.legend(frameon=False, loc="lower right"); plt.show()'''),
("md", "## Source"), ("code", 'print(open("06_replay.py").read())'),
]

NB["05_scaling_tests"] = [
("md", "# 5. Scaling tests (Spark on YARN)\nWorkload: the Stage 1 path (full scan and shuffle aggregate, build the training sample, fit a 10-tree GBT, score the test days). Data share is taken by reading every k-th Parquet file. Executors are 2 cores / 4 GB each on the 2-worker cluster with dynamic allocation off, so the executor count stands in for worker count.\n\nCommand: bash run_scaling.sh"),
("code", SETUP),
("code", '''rows = [json.loads(l) for l in open("out_full/scaling.jsonl")] if os.path.exists("out_full/scaling.jsonl") else []
sc = pd.DataFrame([{**{k: v for k, v in r.items() if k != "timings_s"}, **r["timings_s"]} for r in rows])
cols = [c for c in ["data_frac", "executors", "rows", "total_s", "scan_aggregate", "build_training_sample", "fit_gbt_10_trees", "score_test_days",
        "input_gb", "shuffle_read_gb", "shuffle_write_gb", "peak_executor_heap_gb"] if c in sc.columns]
display(sc[cols].style.format("{:,.2f}", subset=[c for c in cols if c != "rows"]).format("{:,.0f}", subset=["rows"]) if len(sc) else "scaling.jsonl not found yet")'''),
("code", '''if len(sc):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    d = sc[sc["executors"] == sc["executors"].max()].sort_values("data_frac")
    axs[0].plot(100 * d["data_frac"], d["total_s"] / 60, color=C[0], lw=2, marker="o", ms=6)
    for x, y in zip(100 * d["data_frac"], d["total_s"] / 60): axs[0].annotate("%.1f" % y, (x, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    axs[0].set_xlabel("Share of the data (%)"); axs[0].set_ylabel("Runtime (minutes)"); axs[0].set_ylim(0); axs[0].set_title("Runtime by data share, %d executors" % d["executors"].max())
    e = sc[sc["data_frac"] == sc["data_frac"].min()].sort_values("executors")
    axs[1].plot(e["executors"], e["total_s"] / 60, color=C[0], lw=2, marker="o", ms=6)
    for x, y in zip(e["executors"], e["total_s"] / 60): axs[1].annotate("%.1f" % y, (x, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
    axs[1].set_xticks(list(e["executors"])); axs[1].set_xlabel("Executors (2 cores each)"); axs[1].set_ylabel("Runtime (minutes)"); axs[1].set_ylim(0)
    axs[1].set_title("Runtime by executor count, %d%% of the data" % round(100 * e["data_frac"].min())); plt.tight_layout(); plt.show()
    e = e.assign(speedup=e["total_s"].iloc[0] / e["total_s"], efficiency=lambda x: x["speedup"] / (x["executors"] / e["executors"].iloc[0]))
    display(e[["executors", "total_s", "speedup", "efficiency"]])'''),
("md", "## Source"), ("code", 'print(open("08_scaling.py").read())'), ("code", 'print(open("run_scaling.sh").read())'),
]

os.makedirs("notebooks", exist_ok=True)
for name, cells in NB.items():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if t == "md" else nbf.v4.new_code_cell(s) for t, s in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    try:
        ExecutePreprocessor(timeout=300, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
        print("ok  ", name)
    except Exception as e:
        print("FAIL", name, str(e)[-600:])
    # drop the Dataproc cell-monitoring widget outputs, which add megabytes and no content
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs = [o for o in c.outputs if "ManagedSparkCellWidget" not in str(o.get("data", {}).get("text/plain", ""))]
    nb.metadata.pop("widgets", None)
    nbf.write(nb, "notebooks/%s.ipynb" % name)
