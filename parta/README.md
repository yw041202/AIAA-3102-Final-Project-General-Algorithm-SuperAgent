# Part A — Autonomous orchestration

**Current API setup:** the user's key belongs to HKUST HPC AIGC, not Diandong Cloud. A live call succeeded on 2026-11-22. Use `parta/configs/hkust.env.example`; see [verified school endpoint, model and usage](HKUST_API_ZH.md). Older Diandong setup notes are historical.

**Live acceptance:** both released tasks completed on 2026-11-22; 142 tests passed. [Results, downloadable model bundles and B/C/D review checklist](LIVE_RESULTS_ZH.md).

**2026-11-27 review follow-up:** [Planner contract/error feedback repair, 184 passing tests, a new autonomous Headlines run and per-call ledger reconciliation](../PLANNER_FEEDBACK_AND_LEDGER_20261127_ZH.md). The November 22 artifacts remain historical evidence for their original source version.

**D extension integration:** A now consumes D's modality-specific capability registry, including native categorical boosting and joint word/character text features. [Integration acceptance and current evidence](../PARTD_INTEGRATION_20261129_ZH.md). Earlier test counts and live scores above describe their recorded source versions.

Run commands from the repository root with **CPython 3.11.5** for saved-model reproduction. See [locked environment instructions](../ENVIRONMENT.md). Install B/C/D into the same interpreter used by the executor:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install --no-build-isolation -r requirements.txt
.\.venv\Scripts\python.exe scripts/check_environment.py
```

## Offline acceptance

```powershell
.\.venv\Scripts\python.exe run_superagent.py demo --output runs/demo-tabular --modality tabular
.\.venv\Scripts\python.exe run_superagent.py demo --output runs/demo-text --modality text
$env:PARTB_ROOT = (Resolve-Path partb).Path
$env:PARTC_ROOT = (Resolve-Path partc).Path
New-Item -ItemType Directory -Force runs | Out-Null
.\.venv\Scripts\python.exe -m pytest parta/tests partb/tests partc/tests partd/tests --import-mode=importlib --basetemp=runs/tests -q -o addopts=
```

The pytest base directory is disposable test output and is cleared by pytest on rerun.
Keep it separate from experiment results. On restricted Windows sandboxes, taskkill
may fail with an authentication error; the process-tree test requires an environment
that allows termination of the test's own child processes.

Demo directories must be new. The demo planner is explicitly deterministic/offline and incurs no LLM usage. Training, validation, subprocess execution, persistence and prediction use real B/C/D code. Test labels deliberately contain invalid sentinels to catch accidental label loading. These are not official experiments.

## Live run

Copy `parta/configs/task.example.json` and set data_config to a B configuration and data_root to the instructor dataset. Paths resolve relative to the task JSON. Use stable task_id and one shared output_root for the budget ledger; each run_id must be new. Do not delete or relocate the ledger to reset a task's spending. Run one process at a time: C's ledger is not a concurrent accounting service.

Provide AIAA3102_API_KEY (preferred; ZZZ_API_KEY remains supported), ZZZ_BASE_URL and ZZZ_MODEL in environment variables or an ignored `.env`. Both key variables are removed from training subprocess environments. Do not commit credentials. The selected model must pass C's registry checks, and its pricing/version evidence needs review before official use.

```powershell
.\.venv\Scripts\python.exe run_superagent.py run --config parta/configs/task.example.json --env-file .env
```

If the key was saved as a Windows user environment variable after starting the terminal,
refresh only that variable before running (this command does not print it):

```powershell
$env:AIAA3102_API_KEY = [Environment]::GetEnvironmentVariable('AIAA3102_API_KEY', 'User')
```

Options: max_steps bounds LLM planning calls; patience bounds consecutive failed/non-improving steps; execution_timeout applies per training/prediction subprocess; max_tokens limits planning output. budget_rmb must be >0 and <=20, and must match an existing ledger for the same task. C accounting accumulates across run IDs. Unknown usage/provider failures stop calls; internal network retries are disabled to avoid unrecorded attempts.

## Flow and boundaries

```mermaid
flowchart TD
  Config[Task configuration] --> B[B: development data audit]
  B --> Plan[A via C: propose experiment]
  Plan --> Validate[A: validate structured decision]
  Validate --> Execute[C: execute D training]
  Execute --> Feedback[A: validation result or failure]
  Feedback --> Plan
  Feedback --> Stop[A: stopping rules]
  Plan --> Stop
  Stop --> Select[A: best successful validation metric]
  Select --> Export[D: saved model and B preprocessing]
  Export --> Predict[C executes D: final predictions]
```

A generates configuration rather than arbitrary executable Python. Only model and preprocessing choices are mutable; the metric, splits, paths, task identity and budget remain fixed. Selection maximizes/minimizes the configured metric, with the first candidate winning ties. Test input loading occurs only after selection; test scores never enter planning. With `final_evaluation: true`, test accuracy is computed once after successful final prediction, using B's explicit final-evaluation gate and checking sample IDs/order. It defaults to false.

Malformed/duplicate plans and training errors become next-step feedback. D's fit/convergence information, warnings, failure stage, execution timing and image cache hits also enter the history; full responses remain in results/. Budget refusal or uncertain usage stops planning immediately. With a successful candidate, the best available model is exported even if planning stops early. No successful candidate yields `failed`; a valid model with failed prediction yields `partial`; completed export/prediction yields `success`. CLI exit code is 0 only for success, otherwise 2.

## Run artifacts

Under output_root/task_id/run_id:

- config.json, data_audit.json: resolved configuration and development audit.
- capabilities.json: available models and constraints discovered before planning; missing optional backends are excluded.
- decisions.jsonl: planner responses, decisions, feedback and locked final selection.
- requests/, results/, execution/: exact experiment requests, responses and subprocess logs. Candidate artifacts live under output_root/artifacts/task_id/run_id to avoid duplicating path segments on Windows.
- llm_logs/: C call logs, including actual tokens and costs for live runs.
- state.json: latest completed experiment history and best candidate; a checkpoint for inspection, not automatic resume.
- selection.json, final_model/: selected candidate and complete copied model/preprocessing bundle.
- prediction_result.json, predictions.csv: final prediction status and output.
- final_evaluation.json: optional test accuracy, computed after selection and prediction only.
- summary.json: final status, stop reason, selected result, budget and source fingerprint.

Existing run directories are rejected. Successful live execution is not automatically labeled an official result: dataset rules, output format and pricing evidence require verification. The source hash captures working source, including uncommitted integration changes.

Independent prediction (same environment and B source version):

```powershell
.\.venv\Scripts\python.exe -m partd predict --artifact <run-directory>/final_model --data-root <dataset-directory> --output <new-predictions.csv>
```

## Limitations

Tabular/text candidates include LR/RF, linear/RBF SVM, ComplementNB, MLP, Gradient Boosting and tabular native CatBoost/HGB. The registry exposes model and metric constraints; it does not choose the winning model. A still selects exclusively by validation results, with fixed stopping and budget bounds. No arbitrary generated-code sandbox, automatic resume, parallel runs, final full-data retraining or official output-format customization is claimed. Final automatic test scoring currently implements accuracy only; other primary metrics can drive validation search with final_evaluation=false. The UTF-8 reservation estimate is conservative, not an exact provider tokenizer. Dated October 21 pricing evidence still needs team confirmation. See HKUST_API_ZH.md and VERIFICATION.md.

## Optional image technical validation

External pretrained weights require course clarification before use in official results. The default released-task configs do not enable image execution. For generated-data technical validation, install the optional CPU vision lock as described in ENVIRONMENT.md, provision both pinned checkpoints using D's explicit preparation command, and supply the `vision` object illustrated in [image.example.json](configs/image.example.json). These paths must point to your local inputs, weights and cache; the example does not include a dataset or checkpoints.

Image runs fail before any paid planning call if runtime configuration/backends/checkpoints are missing or weights fail their pinned hashes. Runtime paths, batch size and thread count come from task configuration, never from the LLM. The planner chooses a frozen backbone and classification head; D performs weight-specific transforms, preserves cache provenance and exports a complete prediction package. A copies D's returned artifact directory and uses the unified prediction entry point for both artifact formats. It does not resize images using B's 64px preprocessing. No checkpoint download occurs during autonomous execution.

AI assistance: Part A implementation, integration review, tests and documentation were developed with Codex assistance. Team members must review and understand these changes and incorporate this disclosure in their shared AI usage statement.

## Released datasets and historical platform notes

Both instructor datasets have completed live runs. Task configs reference the existing extracted folders without copying raw data into Git. [Earlier Diandong investigation](DATA_AND_DIANDONG_ZH.md) is historical; use the school HPC endpoint documented above. Existing run directories cannot be overwritten: for a new autonomous run, set a new run_id while keeping task_id, output_root and the persistent budget ledger unchanged.

## December configuration additions

`summary_mode` accepts `basic` (default) or `enhanced`. Enhanced mode adds the configuration fields `task_description` and `label_semantics`, training dtypes and up to three bounded training examples. It does not expose validation/test examples. `additional_metrics` defaults to balanced_accuracy, f1_macro, precision_macro and recall_macro; all are returned in planning feedback while the declared primary metric continues to select the final model. Probability-based metrics can be explicitly requested for compatible candidates.

Released configurations use 14 steps for Coupon, 10 for Headlines, and patience 5. Optional `deberta` deployment settings gate the text-pair candidate. For binary 0/1 tabular tasks, `tabular_ensemble` adapts raw D candidates, full multiseed ensembles and OOF fusion into the unified C execution/export/predict flow. See [full tabular ensembles and OOF scheduling](#full-tabular-ensembles-and-oof-scheduling) below and the [latest verification report](../OOF_AUTONOMY_20261201_ZH.md).

## Family exploration policy

A now defaults to `family_coverage`: compare available families before repeatedly tuning one family. The LLM still selects candidate parameters and exploration order; final selection remains the best successful validation metric. The policy never reads task names or historical benchmark scores to choose candidates.

```json
"exploration": {
  "mode": "family_coverage",
  "max_rounds": 6,
  "max_failures_per_family": 2
}
```

Both released configs use this six-round coverage limit within ten total planning rounds. Omitted `max_rounds` defaults to `max(1, max_steps - 2)`; omitted failure limit is two. Use `mode: "legacy"` for the earlier unconstrained strategy and controlled comparisons. The deterministic offline demo explicitly uses legacy mode.

Families are scheduling groups, not an exhaustive algorithm taxonomy:

- Tabular: encoded non-tree candidates; bagged trees; native/classic boosting; LightGBM; XGBoost. Raw CatBoost/ExtraTrees share their corresponding families with existing candidates. Only installed, contract-compatible algorithms enter the inventory; binary-only adapters remain excluded for other labels.
- Text: sparse-text candidates; each verified pretrained size (DeBERTa small/base separately). A GPU or weights that have not passed runtime discovery cannot create a required family.
- Images: each provisioned frozen backbone separately.

During coverage, the planner receives filtered capabilities, remaining families, attempt/failure counts and deployment limits. Covered families alone and early `stop` are rejected before execution. Mixed tabular ensembles can include earlier families, but a positive-weight member must cover an eligible family. Examples in the decision contract follow the filtered capabilities, including the remaining DeBERTa size.

Only a successful experiment with a valid validation metric marks a family successful. Untouched families precede retries; after the configured number of execution failures, a family is marked failure-limited for the coverage phase. Invalid decisions do not count as attempts. Consecutive rejected decisions are bounded by `patience`, preventing an invalid planner from looping indefinitely.

Ordinary no-improvement patience is deferred during coverage and reset when entering refinement. Coverage ends when all families succeed, remaining families reach their failure limits, or its planning-round allowance expires. The remaining rounds permit normal validation-driven refinement and stopping. Total `max_steps`, the existing cumulative API budget, uncertain-call stopping and per-execution timeout always apply. Coverage can therefore remain incomplete; it is never silently reported as successful.

`decisions.jsonl` records each `exploration_state`; `state.json` and `summary.json` expose successful, pending and failure-limited families. The coverage report distinguishes actual validated trials from rejected plans. These changes improve search breadth, but do not guarantee higher validation or test accuracy.

### Full tabular ensembles and OOF scheduling

The Coupon configuration now enables `tabular_search`, with 14 planning rounds, 16 expanded members, at most eight distinct candidate specifications and the five deployment-fixed seeds `[42,17,123,2026,61201]`. It permits 800 raw-tabular classifier fits per run, at most 400 per experiment, four CPU threads and 1,800 seconds per C execution. These are configurable compute limits, separate from the persistent RMB 20 model-API budget. Text/image configurations do not enable this policy.

After family coverage, A reserves opportunities for a fixed multiseed ensemble and five-fold OOF fusion of at least two distinct candidate specifications. Ordinary patience and `stop` cannot skip a pending stage, but API/budget stops and total planning rounds remain binding. A stage ceases to be required after success or two executed attempts; subsequent refinement may still propose more experiments of that kind. Failures and single-seed deployment exclusions are explicit. A still chooses all candidate specifications, seeds from the allowlist, feature rules and the fusion method. D never picks a winning validation combination inside a request.

`tabular_ensemble` accepts either expanded `members` or compact `groups`. A group is `{candidate: {...}, seeds: [42,17], weight: 1}`; its total weight is divided equally across its seeds. `threshold` remains 0.5. Optional `fusion: {method: "equal"|"simplex"|"logistic", folds: 3|5, strength: 0.1}` generates aligned training-only OOF predictions for every declared candidate/seed, fits the requested combination, then trains the identical members on all training rows and evaluates validation once. `equal` is also an OOF candidate-evaluation request; required learned-fusion coverage uses `simplex` or `logistic` with five folds. Learned fusion does not use the supplied fixed weights. Omit `fusion` for fixed-weight/multiseed training.

Feature-rule structures, target encoding and specialist models are described in the capability contract. Backend fit health checks run in isolated small synthetic subprocesses before paid planning; failed backends are excluded with diagnostics. No historical winning configuration or test score is supplied to the planner.

For a backend known to be unstable in the current environment, `tabular_search.disabled_algorithms` can explicitly quarantine it before health checks and paid planning. The quarantine is visible in `tabular-health.json` and `capabilities.json`; it does not count as successful family coverage. The current Windows acceptance run sets `['xgboost']` after intermittent native exits (3221226505). This is an environment-specific run override, not a universal ban or a claimed library fix; the same-version XGBoost checks pass on Linux.

Caches require matching train/validation content, IDs, labels, specification, seed, OOF fold assignment, source and dependency versions, and validated file checksums. They are trusted local runtime files under the run directory. Full fitted-model caching and OOF column caching allow later combinations to reuse prior work without refitting. OOF matrices stay in artifacts; the planner receives bounded metrics, correlations, learned weights and accounting, not sample-level OOF labels/probabilities.

`training-budget.json` reserves each global/local classifier fit before execution, including failed/interrupted attempts; it never silently resets. Target-encoding internal statistics are not classifier fits, and meta-model fits are recorded separately. `ensemble_exploration_state` and the final summary record completed/failed stages and budget consumption. Fitted meta-model training scores are explicitly **not unbiased CV estimates**. Validation remains the selection split, followed by one final test evaluation and independent prediction verification.
