# Risk-Aware Resource Right-Sizing on the Alibaba Cluster Trace 2018

BIA 678 – Big Data Technologies, Stevens Institute of Technology, Fall 2026
Team E: Aditya Patel, Akash Parthiban, Ghata Mehta

This repository holds the code, result files, logs and executed notebooks for the final project. The project predicts, before a batch run executes, (1) its failure risk and (2) its average CPU and peak memory use. It then recommends a smaller request for low-risk runs and replays the policy on held-out trace days. All 1,351,255,775 batch-instance records were processed with Google Cloud Storage, BigQuery and Spark MLlib on Dataproc.

## Repository layout

```
code/        pipeline scripts, the shared preprocessing module and the Streamlit app
  out_full/          Stage 1 metrics, first full-trace Stage 2 and replay (peak CPU), scaling log
  out_full_cpuavg/   final Stage 2 and replay (average CPU), replay sample used by the app
  out_s2/            the same pipeline on a 2% job sample
logs/        logs of every run on the cluster
notebooks/   executed notebooks, one per stage, showing each stage's code and results
```

## Pipeline, in run order

| Step | Script | Engine | What it does |
|---|---|---|---|
| 1 | `01_extract_batch_instance.sh` | Cloud Storage | Streams `batch_instance.tar.gz`, decompresses it in transit and writes 2 GB CSV pieces back to the bucket |
| 2 | `07_full_data.sh` | BigQuery | Loads all pieces into a table clustered by job, stops unless the count is exactly 1,351,255,775, runs step 3 and exports Parquet |
| 3 | `03_features.sh` | BigQuery SQL | Builds one row of pre-execution features per resolved run: job size, DAG fan-in/out, as-of machine load, strictly-earlier prior failure in the job, label, trace day |
| – | `02_probe.sh` | BigQuery | Exploratory checks of the source tables |
| – | `common.py` | Spark | Shared argument parsing, feature loading and encoding (one-hot + vector assembly) used by every Spark job and the app |
| 4 | `04_stage1_classifier.py` | Spark MLlib | Failure-risk classifiers: logistic regression, GBT, GBT without retry features. Trains on days 0–5, tests on days 6–7 |
| 5 | `05_stage2_regression.py` | Spark MLlib | CPU and memory usage regressors (linear, GBT). Trains on days 0–4, computes safety margins on day 5, tests on days 6–7 |
| 6 | `06_replay.py` | Spark | Replays uniform cuts and model policies (P90/P95/P99 margins, with and without the risk gate) over every test-day run |
| 7 | `08_scaling.py` | Spark | Timed reduced Stage 1 workload for the scaling tests |
| – | `run_all.sh` | Spark | Runs steps 4–6 on the 2% sample and on the full trace |
| – | `run_cpuavg.sh` | BigQuery + Spark | Rebuilds features and re-runs steps 5–6 with average CPU as the CPU target (final results) |
| – | `run_scaling.sh` | Spark | Scaling tests: 25–100% of the data on 4 executors; 1–4 executors on 25% of the data |
| – | `make_notebooks.py`, `finalize.sh` | Python | Build the executed notebooks and back up results |
| – | `app.py` | Streamlit | Demonstration app: recorded test-day tasks and live scoring of a user-entered task |

## Running it

Spark jobs run on a Dataproc cluster (Spark 3.5) with `common.py` shipped to the executors, for example:

```
spark-submit --py-files common.py 04_stage1_classifier.py --sfx full --neg-rate 0.005
```

The exact commands and settings are in `run_all.sh`, `run_cpuavg.sh` and `run_scaling.sh`. Bucket and dataset names in the scripts refer to the team's Google Cloud project; change them to your own.

### Demo app

Requires Python 3.12, PySpark 3.5.3, Java 21 and Streamlit (Google Cloud Shell works). The trained models are not stored in this repository because of their size; copy them from the project bucket (`phase2/models_full_cpuavg/`) into `code/models_full_cpuavg/`, then:

```
cd code
pip install pyspark==3.5.3 streamlit pandas numpy
streamlit run app.py
```

Without the models, the recorded-task mode still works from `out_full_cpuavg/replay_sample.csv`.

## Results

The final results reported in the project report are in `code/out_full/stage1_metrics.json` (Stage 1), `code/out_full_cpuavg/stage2_metrics.json` (Stage 2), `code/out_full_cpuavg/replay_metrics.json` (policy replay) and `code/out_full/scaling.jsonl` (scaling). Headline figures on the 414.6 million test-day runs:

- Stage 1 GBT PR-AUC 0.191 (failure rate 0.095%; logistic regression 0.036); 37.6% of failures in the riskiest 1% of runs.
- Stage 2 GBT MAE 45% below the request for average CPU and 69% below for peak memory.
- Ungated P95 policy: reserved CPU −14.9%, memory −16.5%, with 1.02% / 0.45% of runs newly under-provisioned (uniform 10% cut: 6.51% / 1.21%).
- Risk-gated P95 policy: reserved CPU −2.6%, memory −9.1%; failed runs resized 113,967 instead of 155,470.

## Data

Alibaba Cluster Trace 2018: https://github.com/alibaba/clusterdata. The raw data, Parquet features and trained models are not included here.
