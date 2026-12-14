"""Task Resource Recommendation (BIA 678 Team E).

Given a task's CPU and memory request, recommend what it should ask for, using the Phase 2 models trained with
Spark on the Alibaba Cluster Trace 2018.

Decision rule (same as 06_replay.py):
  Stage 1 failure risk < threshold  ->  request = min(original, max(predicted usage + P95 margin, floor))
  otherwise                         ->  keep the original request
  Floors: CPU 5 units (0.05 cores), memory 0.01.

Modes
  Enter a custom task   Live scoring with the trained Spark models. The typed-in task goes through
                        common.load_features() (the same preprocessing used in training), then stage1_gbt,
                        stage2_<cpu target>_gbt and stage2_mem_max_gbt, exactly as 06_replay.py scores runs.
                        Needs PySpark + Java, common.py and the model folders.
                        Without them, the app falls back to an estimate from the most similar recorded tasks,
                        clearly labelled as such.
  Choose a recorded task   Historical replay of a test-day task from replay_sample.csv.

Folder layout (all next to this file):
  common.py
  out_full_cpuavg/      replay_metrics.json, stage2_metrics.json, replay_sample.csv
  models_full_cpuavg/   stage1_gbt/, stage2_cpu_avg_gbt/, stage2_mem_max_gbt/

Run:
  streamlit run app.py
  streamlit run app.py -- --results out_full --models models_full      (another run)
"""
import argparse
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

MARGIN_Q = "0.95"                 # existing P95 safety margin
CPU_FLOOR, MEM_FLOOR = 5.0, 0.01  # floors from 06_replay.py (CPU: 100 = one core)
K_SIMILAR, MIN_SAME_TYPE = 50, 20  # fallback estimate: neighbours used, minimum rows to stay within a task type
BUCKET = "gs://bia678-alibaba-trace-2026/phase2"
SAMPLE_COLS = ["task_type", "raw_plan_cpu", "raw_plan_mem", "mem_max", "risk", "pred_cpu", "pred_mem"]
TASK_TYPES = list(range(1, 13))   # Alibaba 2018 batch task types
CPU_RANGE, MEM_RANGE = (0.05, 10.0), (0.02, 17.17)  # plan_cpu 5-1000 units and plan_mem range in batch_task (Phase 1)

p = argparse.ArgumentParser()
p.add_argument("--results", default="out_full_cpuavg")
p.add_argument("--models", default="models_full_cpuavg")
args, _ = p.parse_known_args()
HERE = os.path.dirname(os.path.abspath(__file__))
absp = lambda x: x if os.path.isabs(x) else os.path.join(HERE, x)
RES, MODELS = absp(args.results), absp(args.models)
FOLDER, MFOLDER = os.path.basename(os.path.normpath(RES)), os.path.basename(os.path.normpath(MODELS))

st.set_page_config(page_title="Task Resource Recommendation", page_icon="⚙️", layout="centered",
                   initial_sidebar_state="collapsed")
st.title("Task Resource Recommendation")


def need_msg(files, folder, src):
    return (f"Missing {', '.join(f'`{f}`' for f in files)}. Put {'them' if len(files) > 1 else 'it'} in "
            f"`{folder}`, copied from `{src}`.")


if not os.path.exists(os.path.join(RES, "replay_metrics.json")):
    st.error(need_msg(["replay_metrics.json"], RES, f"{BUCKET}/results/{FOLDER}/"))
    st.stop()
with open(os.path.join(RES, "replay_metrics.json")) as f:
    rp = json.load(f)
CPU_T = rp.get("cpu_target", "cpu_max")
THR = float(rp["risk_threshold"])
M_CPU = float(rp["margins"][CPU_T][MARGIN_Q])
M_MEM = float(rp["margins"]["mem_max"][MARGIN_Q])
CPU_KIND = "average" if CPU_T == "cpu_avg" else "peak"


def recommend(plan_cpu, plan_mem, risk, pred_cpu, pred_mem):
    """06_replay.py rule. Works on scalars or pandas Series."""
    low = risk < THR
    rc = np.minimum(plan_cpu, np.maximum(pred_cpu + M_CPU, CPU_FLOOR))
    rm = np.minimum(plan_mem, np.maximum(pred_mem + M_MEM, MEM_FLOOR))
    if isinstance(low, pd.Series):
        return rc.where(low, plan_cpu), rm.where(low, plan_mem), low
    return (float(rc), float(rm), bool(low)) if low else (float(plan_cpu), float(plan_mem), bool(low))


# ---------------------------------------------------------------- recorded tasks (historical replay)
@st.cache_data
def load_sample(path):
    return pd.read_csv(path)


d, sample_err = None, None
sp = os.path.join(RES, "replay_sample.csv")
if not os.path.exists(sp):
    sample_err = need_msg(["replay_sample.csv"], RES, f"{BUCKET}/results/{FOLDER}/")
else:
    raw = load_sample(sp)
    miss = [c for c in SAMPLE_COLS + [CPU_T] if c not in raw.columns]
    if miss:
        sample_err = f"`replay_sample.csv` is missing columns {', '.join(miss)}. Re-copy it from `{BUCKET}/results/{FOLDER}/`."
    else:
        d = raw.dropna(subset=SAMPLE_COLS + [CPU_T])
        if "label" in d.columns:
            d = d[d["label"] == 0]
        if d.empty:
            d, sample_err = None, "`replay_sample.csv` has no completed tasks with predictions."

# ---------------------------------------------------------------- live scoring with the trained models
MODEL_DIRS = {"risk": "stage1_gbt", "cpu": f"stage2_{CPU_T}_gbt", "mem": "stage2_mem_max_gbt"}
RAW_COLS = ["plan_cpu", "plan_mem", "task_type", "instance_num", "task_cpu_total", "task_mem_total", "mem_to_cpu_ratio",
            "job_n_tasks", "job_total_cpu", "is_dag_named", "dag_fan_in", "dag_fan_out", "host_cpu_util_at_start",
            "host_mem_util_at_start", "prior_failure_in_job", "seq_no", "is_retry", "trace_hour",
            "label", "trace_day", "cpu_max", "mem_max", "cpu_avg", "duration_s"]


def live_prereqs():
    """Reason live scoring is unavailable, or None."""
    if importlib.util.find_spec("pyspark") is None:
        return "PySpark is not installed (pip install pyspark==3.5.3)."
    if not os.path.exists(os.path.join(HERE, "common.py")):
        return "`common.py` (the training feature code) is not next to app.py."
    gone = [m for m in MODEL_DIRS.values() if not os.path.isdir(os.path.join(MODELS, m))]
    if gone:
        return need_msg([g + "/" for g in gone], MODELS, f"{BUCKET}/{MFOLDER}/")
    if not os.path.exists(os.path.join(RES, "stage2_metrics.json")):
        return need_msg(["stage2_metrics.json"], RES, f"{BUCKET}/results/{FOLDER}/")
    return None


@st.cache_resource(show_spinner=False)
def get_scorer(models_dir, res_dir):
    """Start local Spark and load the three models once. Returns (scorer dict, error message)."""
    try:
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import common  # the team's training code: load_features, prob1
        from pyspark.ml import PipelineModel
        from pyspark.sql import SparkSession, functions as F
        from pyspark.sql.types import DoubleType, StructField, StructType
        spark = (SparkSession.builder.master("local[1]").appName("task_recommendation")
                 .config("spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "1")
                 .config("spark.driver.memory", "1g").getOrCreate())
        spark.sparkContext.setLogLevel("ERROR")
        # file:///C:/... URIs avoid Windows backslash paths inside Spark/Hadoop
        models = {k: PipelineModel.load(Path(models_dir, v).resolve().as_uri()) for k, v in MODEL_DIRS.items()}
        with open(os.path.join(res_dir, "stage2_metrics.json")) as f:
            cpu_log = CPU_T in json.load(f).get("log_targets", [])
        meta = {}
        for k, v in MODEL_DIRS.items():
            try:
                with open(os.path.join(models_dir, v, "metadata", "part-00000")) as f:
                    meta[k] = json.loads(f.readline()).get("sparkVersion", "?")
            except Exception:
                meta[k] = "?"
        schema = StructType([StructField(c, DoubleType(), True) for c in RAW_COLS])
        return {"spark": spark, "models": models, "cpu_log": cpu_log, "common": common, "F": F, "schema": schema,
                "saved_with": meta, "local": spark.version}, None
    except Exception as e:  # Java missing, version clash, unreadable model...
        full = str(e).strip() or traceback.format_exc()
        detail = "\n".join(l for l in full.splitlines() if "Exception" in l or "Error" in l or "Caused by" in l)
        return None, (f"{type(e).__name__}: {full.splitlines()[0][:300]}", (detail or full)[:4000])


def score_live(sc, raw_row):
    """Score one task exactly as 06_replay.py does, after common.load_features() preprocessing."""
    spark, F, common = sc["spark"], sc["F"], sc["common"]
    df = spark.createDataFrame([tuple(raw_row.get(c) for c in RAW_COLS)], sc["schema"])

    class _Read:  # lets common.load_features read this one-row DataFrame instead of a Parquet path
        def parquet(self, *a):
            return df

    class _Spark:
        read = _Read()

    feats = common.load_features(_Spark(), "in-memory task")
    base = feats.columns
    m = sc["models"]
    x = m["risk"].transform(feats).withColumn("risk", common.prob1()).select(*base, "risk")
    x = m["cpu"].transform(x).withColumn("pred_cpu", F.expm1("prediction") if sc["cpu_log"] else F.col("prediction")
                                         ).select(*base, "risk", "pred_cpu")
    x = m["mem"].transform(x).withColumnRenamed("prediction", "pred_mem")
    r = x.select(*base, "risk", "pred_cpu", "pred_mem").first().asDict()
    return r


live_err = live_prereqs()
scorer, live_detail = None, None
if live_err is None:
    with st.spinner("Loading the trained Spark models (about 20 seconds the first time)…"):
        scorer, err = get_scorer(MODELS, RES)
    if err:
        live_err, live_detail = err
LIVE = scorer is not None

if not LIVE and d is None:
    st.error(sample_err + "\n\nLive scoring is also unavailable: " + live_err)
    st.stop()

# ---------------------------------------------------------------- 2. task input
CUSTOM = "Enter a custom task" if LIVE else "Enter a custom task (estimate)"
RECORDED = "Choose a recorded task"
modes = ([CUSTOM] if (LIVE or d is not None) else []) + ([RECORDED] if d is not None else [])
mode = st.radio("Task", modes, horizontal=True, label_visibility="collapsed") if len(modes) > 1 else modes[0]
custom = mode == CUSTOM

if not custom:
    rc_all, rm_all, low_all = recommend(d["raw_plan_cpu"], d["raw_plan_mem"], d["risk"], d["pred_cpu"], d["pred_mem"])
    smaller = low_all & ((rc_all < d["raw_plan_cpu"]) | (rm_all < d["raw_plan_mem"]))
    fits = (d[CPU_T] <= rc_all) & (d["mem_max"] <= rm_all)
    both = low_all & (rc_all < d["raw_plan_cpu"]) & (rm_all < d["raw_plan_mem"])
    pick = next((d.index[m] for m in (both & fits, smaller & fits, smaller) if m.any()), d.index)
    ids = list(d.index)

    def label(i):
        r = d.loc[i]
        return f"Task {i:,} · type {int(r['task_type'])} · {r['raw_plan_cpu'] / 100:.2f} cores · memory {r['raw_plan_mem']:.3f}"

    st.subheader("Choose a recorded task")
    st.caption(f"{len(d):,} completed tasks from the held-out test days. A recorded task keeps its saved inputs.")
    tid = st.selectbox("Recorded task", ids, index=ids.index(int(pick[0])), format_func=label)
    row = d.loc[tid]
    c = st.columns(3)
    c[0].number_input("Requested CPU (cores)", value=float(row["raw_plan_cpu"]) / 100, format="%.2f", disabled=True, key=f"cpu_{tid}")
    c[1].number_input("Requested memory (normalized)", value=float(row["raw_plan_mem"]), format="%.3f", disabled=True, key=f"mem_{tid}")
    c[2].text_input("Task type", value=str(int(row["task_type"])), disabled=True, key=f"type_{tid}")
    key = ("rec", tid)
else:
    st.subheader("Enter a custom task")
    if LIVE:
        st.caption("Scored live by the trained models. Everything here is known before the task starts.")
        lo_c, hi_c, lo_m, hi_m = CPU_RANGE[0], CPU_RANGE[1], MEM_RANGE[0], MEM_RANGE[1]
    else:
        st.caption("Live scoring is off, so risk and usage are estimated from the most similar recorded tasks. "
                   "Inputs are limited to the range those tasks cover.")
        lo_c, hi_c = float(d["raw_plan_cpu"].min()) / 100, float(d["raw_plan_cpu"].max()) / 100
        lo_m, hi_m = float(d["raw_plan_mem"].min()), float(d["raw_plan_mem"].max())
    c = st.columns(3)
    in_cpu = c[0].number_input("Requested CPU (cores)", min_value=lo_c, max_value=hi_c, value=min(max(1.0, lo_c), hi_c),
                               step=0.05, format="%.2f", key="in_cpu")
    in_mem = c[1].number_input("Requested memory (normalized)", min_value=lo_m, max_value=hi_m,
                               value=min(max(0.5, lo_m), hi_m), step=0.01, format="%.3f", key="in_mem")
    types = TASK_TYPES if LIVE else sorted(int(t) for t in d["task_type"].unique())
    in_type = c[2].selectbox("Task type", types, index=types.index(1) if 1 in types else 0, key="in_type")
    details = ()
    if LIVE:
        with st.expander("Task details (used by the models)"):
            c = st.columns(3)
            inst = c[0].number_input("Planned instances", 1, 100000, 1, key="inst")
            jn = c[1].number_input("Tasks in the job", 1, 100000, 1, key="jn")
            other = c[2].number_input("CPU requested by the job's other tasks (cores)", 0.0, 1e6, 0.0, step=1.0, key="other")
            c = st.columns(3)
            dag = c[0].checkbox("Part of a DAG", key="dag")
            fin = c[1].number_input("DAG fan-in (parents)", 0, 1000, 0, disabled=not dag, key="fin")
            fout = c[2].number_input("DAG fan-out (children)", 0, 1000, 0, disabled=not dag, key="fout")
            c = st.columns(3)
            seq = c[0].number_input("Attempt number", 1, 100, 1, key="seq")
            prior = c[1].checkbox("An earlier task in this job already failed", key="prior")
            hour = c[2].number_input("Hour of day (0–23)", 0, 23, 12, key="hour")
            c = st.columns(3)
            host = c[0].checkbox("Host load known", key="host")
            hcpu = c[1].slider("Host CPU load at start (%)", 0, 100, 50, disabled=not host, key="hcpu")
            hmem = c[2].slider("Host memory load at start (%)", 0, 100, 50, disabled=not host, key="hmem")
            details = (inst, jn, other, dag, fin, fout, seq, prior, hour, host, hcpu, hmem)
    key = ("custom", in_cpu, in_mem, in_type) + details

if st.button("Get recommendation", type="primary"):
    st.session_state.shown = key
if st.session_state.get("shown") != key:
    st.stop()

# ---------------------------------------------------------------- 3. results
nb = None
model_inputs = None
if not custom:
    plan_c, plan_m = float(row["raw_plan_cpu"]), float(row["raw_plan_mem"])
    pred_c, pred_m, risk = float(row["pred_cpu"]), float(row["pred_mem"]), float(row["risk"])
    source = "replay"
elif LIVE:
    plan_c, plan_m = in_cpu * 100, float(in_mem)
    inst, jn, other, dag, fin, fout, seq, prior, hour, host, hcpu, hmem = details
    task_cpu_total = plan_c * inst
    raw_row = {  # same definitions as 03_features.sh; NULLs are filled by common.load_features
        "plan_cpu": plan_c, "plan_mem": plan_m, "task_type": float(in_type), "instance_num": float(inst),
        "task_cpu_total": task_cpu_total, "task_mem_total": plan_m * inst, "mem_to_cpu_ratio": plan_m / (plan_c / 100),
        "job_n_tasks": float(jn), "job_total_cpu": task_cpu_total + other * 100, "is_dag_named": float(dag),
        "dag_fan_in": float(fin) if dag else None, "dag_fan_out": float(fout) if dag else None,
        "host_cpu_util_at_start": float(hcpu) if host else None, "host_mem_util_at_start": float(hmem) if host else None,
        "prior_failure_in_job": float(prior), "seq_no": float(seq), "is_retry": float(seq > 1), "trace_hour": float(hour)}
    try:
        with st.spinner("Scoring with the trained models…"):
            r = score_live(scorer, raw_row)
    except Exception as e:
        st.error(f"Live scoring failed: {type(e).__name__}: {str(e).strip().splitlines()[0][:300]}")
        st.stop()
    pred_c, pred_m, risk = float(r["pred_cpu"]), float(r["pred_mem"]), float(r["risk"])
    common = scorer["common"]
    model_inputs = {k: r[k] for k in common.NUMERIC + common.RETRY + common.CATEG}
    source = "live"
else:
    plan_c, plan_m = in_cpu * 100, float(in_mem)
    pool = d[d["task_type"] == in_type]
    same_type = len(pool) >= MIN_SAME_TYPE
    pool = pool if same_type else d
    lc, lm = np.log(d["raw_plan_cpu"].clip(lower=1)), np.log(d["raw_plan_mem"].clip(lower=1e-4))
    dist = (((np.log(max(plan_c, 1)) - lc[pool.index]) / lc.std()) ** 2 +
            ((np.log(max(plan_m, 1e-4)) - lm[pool.index]) / lm.std()) ** 2)
    nb = pool.loc[dist.nsmallest(min(K_SIMILAR, len(pool))).index]
    pred_c, pred_m, risk = float(nb["pred_cpu"].median()), float(nb["pred_mem"].median()), float(nb["risk"].median())
    source = "estimate"

far = source == "estimate" and (plan_c < nb["raw_plan_cpu"].min() * 0.5 or plan_c > nb["raw_plan_cpu"].max() * 2 or
                                plan_m < nb["raw_plan_mem"].min() * 0.5 or plan_m > nb["raw_plan_mem"].max() * 2)
rec_c, rec_m, low = recommend(plan_c, plan_m, risk, pred_c, pred_m)
if far:
    rec_c, rec_m = plan_c, plan_m

st.subheader("Recommendation")
st.caption({"live": "🧠 **Live prediction** from the trained Spark models.",
            "replay": "📼 **Historical replay**: a recorded task, scored by the trained models during the Spark replay.",
            "estimate": f"🔎 **Estimate from {0 if nb is None else len(nb)} similar recorded tasks**: not a fresh model prediction."}[source])
st.table(pd.DataFrame(
    {"Original request": [f"{plan_c / 100:.2f}", f"{plan_m:.3f}"],
     "Predicted usage": [f"{pred_c / 100:.2f} ({CPU_KIND})", f"{pred_m:.3f} (peak)"],
     "Recommended request": [f"{rec_c / 100:.2f}", f"{rec_m:.3f}"]},
    index=["CPU (cores)", "Memory (normalized)"]))

# ---------------------------------------------------------------- 4. decision
cut_c, cut_m = rec_c < plan_c, rec_m < plan_m
if far:
    st.info("Kept the original request: no recorded task of this type has a request close enough to this one, "
            "so the app does not estimate a cut.")
elif not low:
    st.warning(f"Kept the original request: this task's {'estimated' if source == 'estimate' else 'predicted'} "
               "failure risk is elevated, so it is not shrunk.")
elif cut_c and cut_m:
    st.success(f"Recommended a smaller request: failure risk is low, so CPU drops {100 * (1 - rec_c / plan_c):.0f}% "
               f"and memory {100 * (1 - rec_m / plan_m):.0f}%.")
elif cut_c or cut_m:
    what, other_r = ("CPU", "memory") if cut_c else ("memory", "CPU")
    pct = 100 * (1 - (rec_c / plan_c if cut_c else rec_m / plan_m))
    st.success(f"Recommended a smaller {what} request ({pct:.0f}% less): failure risk is low; {other_r} stays at the "
               f"original because predicted usage plus the safety margin does not fit below it.")
else:
    st.info("Kept the original request: failure risk is low, but predicted usage plus the safety margin is not "
            "below what the task asked for.")

SRC = {"live": "", "replay": ", saved in the replay", "estimate": ", median of similar tasks"}[source]
with st.expander("How this was calculated"):
    lines = []
    if source == "estimate":
        lines.append(f"- **Similar tasks**: the {len(nb)} recorded tasks "
                     f"{'of type ' + str(in_type) if same_type else 'of any type (type ' + str(in_type) + ' has too few)'} "
                     f"closest in CPU and memory request (CPU {nb['raw_plan_cpu'].min() / 100:.2f}–"
                     f"{nb['raw_plan_cpu'].max() / 100:.2f} cores, memory {nb['raw_plan_mem'].min():.3f}–"
                     f"{nb['raw_plan_mem'].max():.3f}). Risk and usage are medians of their saved model outputs.")
    lines += [
        f"- **Failure risk** (Stage 1 GBT{SRC}): **{risk:.3f}**. The threshold is **{THR:.3f}**, the "
        f"P{round(100 * rp.get('risk_quantile', 0.95))} of risk scores on the calibration day. "
        f"{'Below it, so the task may be shrunk.' if low else 'At or above it, so the original request is kept.'}",
        f"- **Predicted usage** (Stage 2 GBT{SRC}): CPU {CPU_KIND} {pred_c:.1f} units, memory peak {pred_m:.4f}.",
        f"- **P95 safety margin**: CPU +{M_CPU:.1f} units, memory {M_MEM:+.4f}.",
        f"- **Recommended** = min(original, max(predicted + margin, floor)), with floors of {CPU_FLOOR:.0f} CPU units "
        f"and {MEM_FLOOR} memory. CPU: {plan_c:.1f} vs max({pred_c:.1f} + {M_CPU:.1f}, {CPU_FLOOR:.0f}) → "
        f"**{min(plan_c, max(pred_c + M_CPU, CPU_FLOOR)):.1f}**. Memory: {plan_m:.4f} vs max({pred_m:.4f} {M_MEM:+.4f}, "
        f"{MEM_FLOOR}) → **{min(plan_m, max(pred_m + M_MEM, MEM_FLOOR)):.4f}**"
        f"{'' if low and not far else ' (not applied: original kept)'}.",
        f"- Units: CPU 100 = one core; memory is normalized as in the trace. Results: `{FOLDER}`."]
    if source == "live":
        lines.append(f"- Models: `{MFOLDER}/` {', '.join(MODEL_DIRS.values())}; saved with Spark "
                     f"{', '.join(sorted(set(scorer['saved_with'].values())))}, running on Spark {scorer['local']}.")
    st.markdown("\n".join(lines))
    if model_inputs:
        st.markdown("**Model inputs after `common.load_features()`**")
        st.dataframe(pd.DataFrame({"Value": model_inputs}).T, hide_index=True, use_container_width=True)


def status(used, original, recommended):
    if used > original:
        return "Already short at the original request"
    return "Fits" if used <= recommended else "Newly short"


if source == "replay":
    with st.expander("What the task actually used"):
        used_c, used_m = float(row[CPU_T]), float(row["mem_max"])
        st.table(pd.DataFrame(
            {"Observed usage": [f"{used_c / 100:.2f} ({CPU_KIND})", f"{used_m:.3f} (peak)"],
             "Recommended request": [f"{rec_c / 100:.2f}", f"{rec_m:.3f}"],
             "Outcome": [status(used_c, plan_c, rec_c), status(used_m, plan_m, rec_m)]},
            index=["CPU (cores)", "Memory (normalized)"]))
        extra = []
        if CPU_T != "cpu_max" and "cpu_max" in row and pd.notna(row["cpu_max"]):
            extra.append(f"CPU peak {row['cpu_max'] / 100:.2f} cores")
        if "duration_s" in row and pd.notna(row["duration_s"]):
            extra.append(f"runtime {row['duration_s']:,.0f} s")
        if extra:
            st.caption("Also recorded: " + ", ".join(extra) + ".")
        st.caption("Newly short = usage fits the original request but not the recommended one. A replay is an "
                   "estimate: a task given less might have behaved differently.")
elif source == "estimate":
    with st.expander("How similar tasks actually used resources"):
        st.table(pd.DataFrame(
            {"Median observed usage": [f"{nb[CPU_T].median() / 100:.2f} ({CPU_KIND})", f"{nb['mem_max'].median():.3f} (peak)"],
             "Recommended request": [f"{rec_c / 100:.2f}", f"{rec_m:.3f}"],
             "Similar tasks that fit": [f"{100 * (nb[CPU_T] <= rec_c).mean():.0f}%", f"{100 * (nb['mem_max'] <= rec_m).mean():.0f}%"]},
            index=["CPU (cores)", "Memory (normalized)"]))
        st.caption(f"Based on the {len(nb)} similar recorded tasks. 'Fit' = observed usage at or below the recommended request.")

if not LIVE and live_err:
    st.caption(f"Live scoring is off: {live_err}")
    if live_detail:
        with st.expander("Error details"):
            st.code(live_detail, language=None)
