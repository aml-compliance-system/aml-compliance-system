# FINDETECT

FINDETECT is an anti-money laundering (AML) project for developers running payment screening and analysts reviewing transaction evidence. The fast lane screens individual payments. The batch lane ranks accounts by day, and the investigator workspace turns saved batch alerts into cases for human review.

## Detection lanes

| Lane | Input | Processing | Output |
| --- | --- | --- | --- |
| Fast | One payment with point-in-time numerical features | XGBoost, sender history, and rules for velocity and unusual activity | `CONTINUE`, `FLAG`, or `STOP`, with the model score and reason codes |
| Batch | Engineered transaction Parquet, feature buckets, or a converted Fabric Silver export | LangGraph combines XGBoost, autoencoder, behavioral and customer-deviation signals, graph context, and a meta-learner | Account/day risk scores, investigation tiers, and saved runs for the workspace |

The fast lane uses a trailing 30-day sender baseline by currency. It reads history from local SQLite or from Fabric Eventhouse when configured. The batch lane analyzes links between accounts, including directed rings and currency-matched pass-through patterns. Its `STOP` label marks a high-priority account/day for review. The fast API returns a screening decision for the calling system to handle.

## Run locally

You need Python and the dependencies in [requirements.txt](requirements.txt), whose environment notes list Python 3.13.15. Install Git LFS before fetching the model bundle. To score a batch, you also need engineered transaction Parquet or a converted Silver export. The project’s [sample dataset folder](https://drive.google.com/drive/u/0/folders/15Jb5T64Ua99DMZWRbz8ptRSEMY2KBLKQ) is the source listed in the original README. Node.js is required only for the JavaScript tests. Ollama is optional for the investigator assistant.

1. From the repository root, set up the Python environment and fetch Git LFS artifacts.

   ```powershell
   git lfs pull
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

2. If you need a saved run, put the engineered sample at `data/processed/prod_sample_oct23_25.parquet` and score one day.

   ```powershell
   python -m src.batch.runner --date 2022-10-24 --input data/processed/prod_sample_oct23_25.parquet
   ```

3. Start the investigator API and frontend on port 8000.

   ```powershell
   python -m uvicorn main:app --host 127.0.0.1 --port 8000
   ```

4. Open [Cases](http://127.0.0.1:8000/ui/) and select an alert to check its score and transaction evidence. The queue reads the latest saved run by default. [Investigator API docs](http://127.0.0.1:8000/docs) list the case, graph, notes, and Suspicious Activity Report (SAR) endpoints.

### Run fast screening

For local sender history, refresh the SQLite store from a Parquet file with the required transaction columns. The example loads the 30 days of available history before midnight UTC on October 24. Refresh the store as newer transactions become available.

```powershell
python -m src.realtime.refresh_history --input data/processed/prod_sample_oct23_25.parquet --until 2022-10-24T00:00:00+00:00
python -m uvicorn src.realtime.api:app --host 127.0.0.1 --port 8001
```

Open the [fast API docs](http://127.0.0.1:8001/docs) to inspect `POST /realtime/score`. Send an aware timestamp, payment details, and the numerical features defined in [the fast lane feature list](src/realtime/features.py). The endpoint derives six fields from the payment details and validates that the remaining feature keys are present. If history is unavailable, the endpoint returns HTTP 503. The default XGBoost thresholds are 0.50 for `FLAG` and 0.95 for `STOP`. Rule matches can also produce `FLAG`.

### Run daily batches

Set `FINDETECT_FINAL_DATA_DIR` to the directory containing the `block_d_numerical_bucket_*.parquet` files. Use `--date` for one day, or run all dates in the buckets. The all-days command skips dates with complete saved results.

```powershell
python -m src.batch.runner --date 2022-10-24
python run_all_days.py
```

To score one Parquet file, use `--input` with an optional `--date` filter. The existing `run_full_pipeline.py` command forwards to the batch runner. If you use a single-day input and have a separate file or glob covering earlier days, set `FINDETECT_BATCH_HISTORY_PARQUET` for the customer-deviation stage.

Run folders are under `outputs/FINDETECT_Pipeline_Output/` by default. Each finished run contains `risk_scores.parquet`, `summary.json`, and `sar_reports.jsonl`. The workspace uses the saved risk scores to populate the queue and reads the evidence path from `summary.json`. Bucket runs save their evidence as `transactions.parquet` beside the scores. Single-file runs reference the original input. The JSONL file contains pipeline-generated report templates. The workspace stores versioned SAR drafts, case state, notes, and audit events in `outputs/workflow/workflow.db`.

## Microsoft Fabric

![FINDETECT data engineering workflow](docs/screenshots/work-flow.png)

The Fabric path sends replay events through Eventstream into Eventhouse. A Kusto Query Language (KQL) update policy normalizes `RawTransactions` into `CleanTransactions`. The `UniqueCleanTransactions` materialized view deduplicates payments by `EventId` for the sender baseline and dashboard. The local decision writer and the Fabric scoring notebooks publish decisions to `RealtimeDecisions`. The Gold analysis joins those decisions to Silver payments by `EventId`.

### Replay payments and score with the local API

Before you begin, you need access to a Fabric workspace with Eventstream and Eventhouse, permission to create the KQL objects and ingest decision rows, and an Azure CLI session with access to the KQL database.

1. Install the optional Azure client libraries and sign in.

   ```powershell
   python -m pip install azure-eventhub azure-kusto-data
   az login
   ```

2. Run the commands in [Eventhouse setup](docs/fabric/setup.kql) separately and in order in `FindetectRealtimeDB`. After creating the materialized views, connect the Eventstream custom endpoint source to `RawTransactions` using the `RawTransactionsJson` mapping.

3. Preview a few replay events from the engineered sample. If the payloads look correct, set `FINDETECT_EVENTSTREAM_CONNECTION_STRING` from the custom endpoint and rerun the command without `--dry-run`. Set `FINDETECT_EVENTSTREAM_HUB_NAME` if the connection string needs a separate hub name. For the optional simulated-timestamp replay files, see the [simple replay notes](data/simple%20run/README.md).

   ```powershell
   python -m src.realtime.replay_fabric --date 2022-10-23 --limit 3 --dry-run
   ```

4. Run the [Eventhouse verification queries](docs/fabric/verify.kql) to check ingestion, deduplication, and the sender baseline. Enable OneLake availability if you want to mirror the tables into the Lakehouse workflow.

5. Set `FINDETECT_KUSTO_QUERY_ENDPOINT` to the database Query URI in both terminals. If you use a different database name, set `FINDETECT_KUSTO_DATABASE` too. Start the fast API on port 8001. In the other terminal, preview pending payments, then run the writer without `--dry-run` to score and publish. Use `--watch` for continuous polling.

   ```powershell
   python -m src.realtime.decision_writer --date 2022-10-23 --limit 100 --dry-run
   python -m src.realtime.decision_writer --date 2022-10-23 --limit 100
   ```

### Schedule scoring in Fabric

Use the [Scheduled Eventhouse Scoring notebook](docs/fabric/FINDETECT%20Scheduled%20Eventhouse%20Scoring.ipynb) to read newly ingested `CleanTransactions` directly from Eventhouse, score them with the XGBoost bundle and sender-history features, and append decisions to `RealtimeDecisions`. Each run saves its ingestion cursor in a writable Lakehouse and exits. Decisions become available after the next scheduled run and KQL ingestion.

1. Import the notebook into Fabric. Set `KUSTO_QUERY_URI` to the Eventhouse Query URI, `BUNDLE_PATH` to the model ZIP in OneLake, and `STATE_FILES_ABFSS` to the writable Lakehouse's `Files` URI. Attach a published Fabric Environment with the notebook's pinned packages for scheduled runs.
2. Run `.show table CleanTransactions policy ingestiontime` in a KQL queryset and confirm the policy is enabled. The first run in each mode saves the current cursor. Use the backfill below for transactions already present when the first live run starts.
3. Create a Data Factory pipeline with a **Notebook** activity, select **FINDETECT Scheduled Eventhouse Scoring**, and choose a **Workspace identity** connection. Give that identity access to read the two KQL tables and the model ZIP, ingest into `RealtimeDecisions`, and write the checkpoint. For a missing token, check the identity's workspace role and the **Service principals can call Fabric public APIs** tenant setting. [Microsoft Learn notebook activity setup](https://learn.microsoft.com/fabric/data-factory/notebook-activity)
4. With `PREVIEW_ONLY = True`, run once to initialize the preview cursor. Ingest a fresh test payment, then run again and check the scoring counts. Switch to `PREVIEW_ONLY = False`, run once to initialize the live cursor, and verify a fresh transaction reaches `RealtimeDecisions` on the next run. Enable **Schedule** once that works. Keep one live writer for this input and reuse the same live checkpoint.

For a live input that already emits clean events, the [Realtime Scoring notebook](docs/fabric/FINDETECT%20Realtime%20Scoring.ipynb) reads a Fabric Eventstream with Spark Structured Streaming. Its input must match the `CleanTransactions` schema. It uses a separate Spark checkpoint and Lakehouse history buffer.

### Backfill pending transactions

Use [Backfill to RealtimeDecisions](docs/fabric/FINDETECT%20Backfill%20to%20RealtimeDecisions.ipynb) for clean rows that already exist and have no completed decision. Set the UTC `START_DATE` and `END_DATE_EXCLUSIVE`, then run with `PREVIEW_ONLY = True` to sample pending rows. Set it to `False` to write the results. The backfill skips completed decisions by `EventId` and reports invalid payments separately. Run it separately from live scoring for the same rows.

### Run a batch from Silver

Export `CleanTransactions` as Parquet, CSV, or JSON. The converter accepts a file, directory, or glob. It deduplicates payments by `EventId` and expands the numerical features from `FeaturesJson`.

```powershell
python -m src.batch.silver_input --input data/processed/CleanTransactions.parquet --date 2022-10-23
python -m src.batch.runner --date 2022-10-23 --input data/processed/silver_batch_2022-10-23.parquet
```

### Monitor decisions in Real-Time Dashboard

Follow the [Decision Monitor guide](docs/fabric/decision-monitor.md) to build a Real-Time Dashboard page with `STOP` / `FLAG` / `CONTINUE` counts and trend, a recent STOP/FLAG review table, and a drillthrough to payment evidence joined from `UniqueCleanTransactions`. The guide also links the STOP alert to the dashboard so an alert lands on the evidence.

### Review Gold analysis

Open the [Gold analysis notebook](docs/fabric/Findetect%20Gold%20Analysis.ipynb) in Fabric. Attach the Gold and Silver Lakehouses, make Gold the default, and check the source table names and UTC date window. Run with `PUBLISH_GOLD = False` to preview coverage, the review queue, rule counts, and the point-in-time feature handoff. Setting it to `True` replaces four derived Delta snapshots for the selected window. Join separately reviewed labels by `EventId` if you use the feature handoff for training.

## Investigator workspace

Use **Cases** to filter the queue and open an account/day. Review the score breakdown and inspect its transactions, then use **Graph** to expand connections or trace paths, cycles, and shared counterparties. Use notes and the timeline to record findings and track changes.

The [investigator assistant](AGENTIC_AI.md) uses three read-only tools for scores, transactions, and graph exposure. To enable local model responses, start Ollama and run `ollama pull qwen2.5`. When Ollama is unavailable, the assistant can return a deterministic evidence memo.

Use **SAR Reports** to generate a draft from case evidence, edit the narrative, check missing fields, and submit it for human review. After approval, export PDF or DOCX. The workflow ends at export. Risk scores and graph links are triage signals that require evidence review before you make a compliance decision.

## Screenshots

### Investigator workspace

**Case queue** — Triage account/day alerts from the latest completed batch. Search by account or case ID, filter by status, risk tier, date, or score, then open a case to review its evidence.

![FINDETECT case queue with filters and risk-ranked alerts](docs/screenshots/case.jpg)

**Case overview** — Review the final score, base model risk, graph penalty, and transaction count. Use the Transactions, Notes & findings, and Timeline tabs to inspect and record the case evidence.

![Case overview with risk score composition and investigation tabs](docs/screenshots/case-overview.jpg)

**Graph Explorer** — Inspect account-to-account transaction links. Filter by date and hop count, expand an account's neighbors, or trace a path between two selected accounts.

![Graph Explorer with a selected account and its transaction neighbors](docs/screenshots/graph.jpg)

**AI Assistant** — The selected case and a prompt for asking about the risk score, transaction evidence, or network exposure using the available evidence tools.

![Case-aware AI Assistant with a selected case and evidence prompt](docs/screenshots/assistant.jpg)

**SAR draft and review** — A versioned report with its review status, missing information, editable narrative, approval control, and PDF and DOCX export options.

![SAR draft workspace with review status, narrative, approval, and export controls](docs/screenshots/sar.jpg)

**Workspace settings** — API connection settings, service and model status, and controls for starting a batch from a local Parquet file.

![Workspace settings showing the API connection, model status, and batch controls](docs/screenshots/syt.jpeg)

### Microsoft Fabric

![FINDETECT data engineering workflow](docs/screenshots/work-flow.png)

**Eventstream routing** — The replay source passes events through the stream to Eventhouse. Use this view to check that the source is connected to the expected destination.

![Fabric Eventstream routing the payment replay source to Eventhouse](docs/screenshots/eventstreem.png)

**Eventhouse database** — The database explorer shows the raw payload table, cleaned transaction table, decision table, and materialized views. Use `UniqueCleanTransactions` to look up a payment by `EventId` and `AccountBaseline30d` to inspect the sender baseline.

![KQL database explorer with transaction tables and materialized views](docs/screenshots/KQL%20database.png)

**Decision Monitor** — Outcome cards, a cumulative trend, a decision-volume heatmap, and a recent-decision table show how the fast lane is screening payments. Use `DecisionTime` to check when decisions were produced and `EventTime` to locate the original replayed transaction. [Build the Decision Monitor](docs/fabric/decision-monitor.md)

![Decision Monitor showing outcome totals, trends, and decision volume with transaction details hidden](docs/screenshots/dashboard-redacted.png)

The dashboard image hides the transaction-level table.

**Gold analysis schedule** — The Gold notebook's schedule pane shows the recurrence, time zone, run window, and failure-notification settings. The Gold notebook refreshes analytical snapshots. The scheduled Eventhouse scoring notebook handles new payment decisions.

![Schedule settings for the Gold analysis notebook in Fabric](docs/screenshots/Schedueing%20notebook%20for%20gold%20tier%20%28user%20level%29.png)

## Configuration

Set environment variables before starting the relevant process. The shared defaults are in [src/config.py](src/config.py).

| Setting | Purpose and default |
| --- | --- |
| `FINDETECT_FINAL_DATA_DIR` | Feature bucket directory. Defaults to `data/processed/`. |
| `FINDETECT_DEFAULT_PARQUET` | Fallback evidence file. Defaults to `data/processed/prod_sample_oct23_25.parquet`. |
| `FINDETECT_BATCH_HISTORY_PARQUET` | Optional historical Parquet path or glob used by the batch runner. |
| `FINDETECT_XGBOOST_MODEL` | Shared XGBoost artifact. Defaults to `src/realtime/final_xgboost_aml_model.json`. |
| `FINDETECT_MODELS_DIR` | Overrides the default artifact directories for both lanes. Batch meta-learner files default to `src/batch/models/`. |
| `AUTOENCODER_MODEL_DIR` | Defaults to `src/batch/models/autoencoder_final64/`. Requires the fixed Keras model, metadata JSON, and preprocessing/scoring joblib bundle. |
| `FINDETECT_REALTIME_HISTORY_DB` | Local history store. Defaults to `outputs/realtime_history.db`. |
| `FINDETECT_KUSTO_QUERY_ENDPOINT`, `FINDETECT_KUSTO_DATABASE` | Enable Eventhouse sender history and configure the decision writer. The database defaults to `FindetectRealtimeDB`. |
| `FINDETECT_REALTIME_API_URL` | Base URL used by the decision writer. Defaults to `http://127.0.0.1:8001`. |
| `FINDETECT_INVESTIGATION_THRESHOLD`, `FINDETECT_TIER_1_THRESHOLD`, `FINDETECT_TIER_2_THRESHOLD` | Batch cutoffs. Defaults are 0.411 for investigation, 0.650 for Tier 1, and 0.522 for Tier 2. |
| `FINDETECT_API_TOKEN` | Optional shared bearer token for the APIs. If set, enter it in workspace settings and configure the same value for the decision writer. |
| `FINDETECT_DATA_ROOT` | Allowed directory for investigator API pipeline inputs. Defaults to `data/processed/`. |

Treat inputs, cached history, case evidence, and SAR drafts as sensitive. Keep local APIs on loopback for development. The shared API token controls access with one credential, and investigator attribution is stored separately. With Fabric configured, replay payloads and screening decisions are sent to the configured cloud resources. Keep connection strings and tokens out of source control.

## Project files

| Location | Role |
| --- | --- |
| [src/realtime/](src/realtime/) | Fast screening API, XGBoost model, history backends, Fabric replay, and decision writer |
| [src/batch/](src/batch/) | Batch orchestration, model fusion, graph patterns, Silver conversion, and batch artifacts |
| [main.py](main.py), [src/api/](src/api/), [src/services/](src/services/) | Investigator API, saved-run evidence, case workflow, and exports |
| [frontend/](frontend/) | Investigator workspace served at `/ui/` |
| [Cleaning_and_EDA/](Cleaning_and_EDA/), [feature_engineering/](feature_engineering/) | Data cleaning and feature engineering notebooks |
| [docs/fabric/](docs/fabric/), [docs/screenshots/](docs/screenshots/) | Fabric setup, verification queries, scoring and Gold notebooks, dashboard guide, and screenshots |

## Tests

Run the backend and frontend checks from the repository root. Install `pytest` and `httpx` for the backend tests.

```powershell
python -m pip install pytest httpx
python -m pytest tests -q
node tests/js/ui.test.mjs
```

The backend suite includes fast screening, batch graph patterns, Fabric conversion and decision writing, investigator workflow, and saved-run checks. Saved-run tests depend on local data and outputs.

## Evaluation results

The original README reported these results for `prod_sample_oct23_25.parquet`, covering 23–25 October 2022. The evaluation included 2,761,250 transactions with 4,833 labeled suspicious and 789,075 account/days with 4,184 labeled suspicious. The meta-learner was trained on an earlier, non-overlapping window. These historical figures describe the earlier batch pipeline and its component models. The Fabric integration and current screening lanes need a fresh evaluation.

### Individual models per transaction

The original evaluation selected the thresholds by sweeping scores on this same sample. Precision, recall, and F1 refer to the suspicious class. TP, FP, FN, and TN stand for true positives, false positives, false negatives, and true negatives.

| Model | Threshold | Precision | Recall | F1 | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | ≥ 0.50 | 0.1234 | 0.0368 | 0.0567 | 178 | 1,264 | 4,655 | 2,755,153 |
| Autoencoder (anomaly) | ≥ 0.98 | 0.0093 | 0.1202 | 0.0173 | 581 | 61,674 | 4,252 | 2,694,743 |
| Behavioral risk | ≥ 0.40 | 0.0509 | 0.1386 | 0.0744 | 670 | 12,503 | 4,163 | 2,743,914 |

### Final Risk Agent per account/day

The historical high-recall setting flagged 26,994 account/days for review and recovered 3,145 of the 4,184 labeled suspicious account/days.

| Metric | Value |
| --- | --- |
| Precision | 0.1165 (11.7%) |
| Recall | 0.7517 (75.2%) |
| F1 | 0.2017 |
| True positives | 3,145 |
| False positives | 23,849 |
| False negatives | 1,039 |
| True negatives | 761,042 |

When re-evaluating, keep transaction-level and account/day results separate because they count different units. Use a separate time window to measure performance after choosing thresholds. To assess daily review capacity from labeled batch output, run [the capacity evaluator](src/batch/evaluate_capacity.py) with `--eval-parquet`.

## License

FINDETECT uses the [MIT License](LICENSE.circ).
