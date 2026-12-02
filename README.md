# AIAA3102 — General Algorithm SuperAgent

A course project for autonomous classification development: inspect task data, plan experiments with an LLM, train and validate candidates, improve from results or failures, and export a selected model, preprocessing, predictions and usage records through one entry point.

**Latest local verification (2026-12-01–02):** A now supports full multiseed tabular ensembles and autonomously schedules five-fold OOF fusion after model-family coverage. A fresh Coupon run completed with **77.3749% test accuracy**; the new ensemble candidates did not beat its single LightGBM on validation. This establishes working orchestration, not an accuracy improvement. Update_B, DeBERTa from PR #4 and tabular tools from PR #5 remain integrated. Earlier results are retained under their original versions; Headlines was not rerun for this change.

## December integration and latest results

| Task / run ID | Selected model | Validation accuracy | Final test accuracy | LLM calls / course-accounted cost (RMB) |
|---|---|---:|---:|---:|
| Coupon / `oof_dec1_coupon` (latest) | LightGBM, single member | 75.4680% | **77.3749%** | 11 / 0.142020 |
| Coupon / `coverage_dec1_coupon` | LightGBM, single member | 75.4680% | **77.5719%** | 10 / 0.110491 |
| Headlines / `coverage_dec1_headlines` | DeBERTa-base | 78.1915% | **75.3094%** | 10 / 0.069016 |

A first explores available model families, then schedules multiseed and five-fold OOF fusion opportunities before ordinary refinement can stop. It supports `basic`/`enhanced` summaries and sends balanced accuracy, macro F1, macro precision and macro recall to D as additional metrics. The raw-tabular adapter supports up to **16 members, eight candidate specifications and five deployment-approved seeds** by default, including compact groups, specialist rules, fixed weights, equal OOF averaging, simplex weights and logistic stacking. OOF folds and final refits use matching candidate/seed specifications; model and OOF caches are content-validated. D executes the explicit plan; A selects using validation.

The latest Coupon run made 11 paid planning calls: nine training experiments succeeded and two invalid configurations were rejected. It executed two multiseed and two simplex OOF experiments, with **41 raw-tabular classifier fits** plus two meta-model fits (four conventional baseline fits are recorded separately in experiment feedback). The strongest OOF validation accuracy was **75.4187%**, below the selected single model's 75.4680%. Independent reload produced a byte-identical prediction CSV; archive SHA-256/CRC checks passed. The earlier 16-member fixed reference also passes the new unified interface at **77.1921% validation accuracy**, with zero LLM calls; its historical 78.64% test result is **not an autonomous Agent score**.

The final source passed **207 A/D checks across platforms: 205 on Windows and two XGBoost checks on Linux**, with no failures/errors/skips in those completed checks. Windows XGBoost still intermittently exits natively; this live run explicitly quarantined it before planning. Earlier aborted Windows checks remain in the evidence and are not counted as passes. Results remain engineering acceptance (`official_result=false`), pending team review. The latest run cost **RMB 0.142020**, excluding infrastructure; historical ledger entries were preserved.

- [Latest OOF implementation, results and limitations](OOF_AUTONOMY_20261201_ZH.md), [verification evidence](review-evidence/oof-autonomy-20261201/README.md)
- [Previous family-coverage experiment report](COVERAGE_RESULTS_20261201_ZH.md), [previous run evidence](review-evidence/coverage-live-20261201/README.md)
- [Integration and interfaces](INTEGRATION_20261201_ZH.md), [A exploration design and tests](A_EXPLORATION_20261201_ZH.md)
- [Earlier search diagnosis and standalone reference reproduction](FOLLOWUP_20261201_ZH.md)

## Team and responsibilities

| Part | Member | Main responsibilities | Module |
|---|---|---|---|
| **A — Agent planning and integration** | **Yingwen PENG** · [@yw041202](https://github.com/yw041202) | Unified entry point; LLM planning and configuration validation; scheduling and feedback; stopping, validation-based selection, export and integration verification. | [parta](parta/README.md) |
| **B — Data and preprocessing** | **Anqi ZHAO** · [@azhao258](https://github.com/azhao258) | Dataset loading and auditing; split and label/ID checks; train-only preprocessing; saved transformations and prediction-input handling. | [partb](partb/README.md) |
| **C — LLM, execution and accounting** | **Yilin WU** · [@ywu044](https://github.com/ywu044) | Model API access; persistent token/cost accounting and budget limits; subprocess execution, timeouts, structured logs and credential isolation. | [partc](partc/README.md) |
| **D — Training, evaluation and prediction** | **Wenjun LU** · [@Capry26](https://github.com/Capry26) | Candidate registry; training and metrics; native categorical/joint-text adapters; optional frozen-image pipeline; model save/load and independent prediction. | [partd](partd/README.md) |

Each member documents and explains their own technical work, contributes tests and cross-review, and collaborates on the shared report, presentation and AI usage statement. D's model-specific adapters build on B's data interfaces; A orchestrates the tools and owns final selection. See the [A/B/C/D handoff](partd/ABC_HANDOFF.md).

## System overview

```mermaid
flowchart LR
    Task[Task configuration] --> Data[B: development data audit]
    Data --> Plan[A via C: LLM experiment plan]
    Plan --> Check[A: validate configuration]
    Check --> Train[C executes D: train and validate]
    Train --> Feedback[Validation results or errors]
    Feedback --> Plan
    Feedback --> Select[A: stop and select by validation]
    Select --> Predict[Export model and preprocessing; predict]
    Predict --> Test[Optional final test evaluation]
```

- **Tabular:** LR/RF, linear/RBF SVM, ComplementNB, MLP, Gradient Boosting, CatBoost and HistGradientBoosting; optional raw-tabular LightGBM/XGBoost/ExtraTrees/CatBoost multiseed members, fixed probability fusion and OOF-learned fusion, subject to deployment and contract constraints.
- **Text:** word, character or joint word/character TF-IDF; concatenation or ordered two-text difference; optional DeBERTa small/base for ordered binary text pairs with verified local weights and explicit deployment settings.
- **Images:** optional frozen ResNet18/EfficientNet-B0 features with classification heads. Requires explicit local settings and verified weights.

A discovers D's available capabilities and receives training warnings, failure stages, timings and cache feedback. It generates structured configurations, not arbitrary executable training code, and does not select solutions by dataset name.

Default released-task settings: Coupon `max_steps=14`, Headlines `max_steps=10`, `patience=5`, model-family coverage for up to six rounds, default estimator `seed=42`, zero automatic client retries and a cumulative **RMB 20 per-task** model-usage limit. Coupon additionally allows seeds `[42,17,123,2026,61201]`, 800 raw-tabular classifier fits per run and 400 per experiment, with four CPU threads. The separate training ledger reserves each raw-tabular global/specialist classifier fit before execution, including OOF refits; it is not an API cost estimate. Preprocessing fits training data only. Selection uses validation results; test labels are read only after the selected model and predictions are fixed. Automatic final test scoring currently implements accuracy; other supported primary metrics can guide validation search with `final_evaluation=false`. See [A configuration and deployment options](parta/README.md).

## Released tasks

| Task | Input and objective | Train / validation / test | Required final metric |
|---|---|---:|---|
| Coupon | 21 coupon, driver and context features; predict accept/decline | 8,117 / 2,030 / 2,537 | Accuracy |
| Headlines | Two headlines; predict which had higher observed A/B-test click-through rate | 8,301 / 940 / 3,232 | Accuracy |

Instructor data are not distributed here. Configure their local paths using [coupon.released.json](parta/configs/coupon.released.json) or [headlines.released.json](parta/configs/headlines.released.json).

## Historical autonomous results (November)

Both run groups below use the **same production source**, SHA-256 `5b1edd0750a53d505487877e38729e270c8014f05052d8eb9bffd7e5f098997e`. Implementation commit `642aa83` was merged into main as `0df5c57`. Models were selected by validation accuracy within each run; test scores did not select experiments or determine which run to display.

| Date / run ID | Task | Automatically selected model | Validation accuracy | Final test accuracy | LLM calls / run cost (RMB) |
|---|---|---|---:|---:|---:|
| 2026-11-29 / `integration29` | Coupon | HGB | 75.7143% | 76.6259% | 5 / 0.031481 |
| 2026-11-29 / `integration29` | Headlines | Joint word/character difference + LR | 69.7872% | 67.0173% | 6 / 0.028938 |
| 2026-11-30 / `main30` | Coupon | HGB | 76.3054% | 76.9807% | 4 / 0.024522 |
| 2026-11-30 / `main30` | Headlines | Joint word/character difference + LR | 69.3617% | 66.9864% | 6 / 0.029112 |

The November 30 runs produced **2,537 / 3,232 predictions**, respectively. Independent processes reloaded both saved models and produced byte-identical prediction CSVs. November 30 verification incurred **10 calls / RMB 0.053634**; historical ledger entries and uncertain reservations were preserved, with no new uncertain calls. These are course-accounted costs, not verified provider account deductions.

- [November 30 main verification, models, logs and test evidence](review-evidence/main-20261130/README.md)
- [November 29 integration report](PARTD_INTEGRATION_20261129_ZH.md) and [archived evidence](review-evidence/partd-integration-20261129)

These completed engineering verification runs retain `official_result=false` until the team confirms its final submission. Earlier results remain attached to their original versions. Two repetitions are not a statistical benchmark or evidence of the best achievable score.

### Why can a fresh run produce different results?

1. **Reloading a saved model:** with the same inputs and locked environment, the tested artifacts reproduce identical predictions. This reuses the model and fitted preprocessing without planning or retraining.
2. **Starting a new SuperAgent run:** the LLM may propose different models, parameters or experiment sequences, changing stopping, cost and predictions. The current planner sets neither an explicit LLM temperature nor a provider seed. The local training seed of 42 does not control the remote LLM. The runs above selected different parameters despite identical production source; a new run may differ, but need not differ every time.

Describe a score as **“observed final test accuracy for the specified run and version”**, not as guaranteed accuracy. Use development data to compare changes; do not use test scores to select a winning run or steer further tuning. Preserve all run IDs, decisions, configurations and cumulative usage records.

## Setup and execution

Use **64-bit CPython 3.11.5**. The base lock pins 46 packages; optional CPU vision support adds 9 separately pinned packages. Windows is the verified platform; other environments require their own checks. Full instructions: [ENVIRONMENT.md](ENVIRONMENT.md).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip install --no-build-isolation -r requirements.txt
.\.venv\Scripts\python.exe scripts/check_environment.py
.\.venv\Scripts\python.exe -m pip check
```

Offline demos use generated data and a deterministic test planner, with real B/C/D training and prediction and no paid LLM calls. Each output directory must be new:

```powershell
.\.venv\Scripts\python.exe run_superagent.py demo --output runs/demo-tabular --modality tabular
.\.venv\Scripts\python.exe run_superagent.py demo --output runs/demo-text --modality text
```

For live execution, prepare a task configuration from the examples, set dataset paths and choose a **new `run_id`**. Relative paths resolve against the configuration file's directory. Retain the existing `task_id` and shared `output_root` so spending continues accumulating. Existing run directories cannot be overwritten.

Store the API key locally as `AIAA3102_API_KEY`; never put it in task JSON or Git. The public [school API settings](parta/configs/hkust.env.example) contain no key. See [API setup](parta/HKUST_API_ZH.md).

```powershell
# Replace the placeholder with your prepared task configuration.
.\.venv\Scripts\python.exe run_superagent.py run --config <task-config.json> --env-file parta/configs/hkust.env.example
```

Runs save configurations, capabilities, data audit, decisions, requests/results, execution and LLM logs, selected model/preprocessing, predictions and summary. The ledger is at `output_root/budget/ledger.json`. **Do not delete or relocate it to reset spending.** Run tasks serially against this ledger. Unknown usage/provider failures retain conservative reservations and stop further calls.

### Download the verified model bundles

The [2026-12-02 model-artifact prerelease](https://github.com/yw041202/AIAA-3102-Final-Project-General-Algorithm-SuperAgent/releases/tag/model-artifacts-20261202) provides both saved models as Release assets, outside Git history:

| Task / run | Model ZIP | Size | Matching source commit |
|---|---|---:|---|
| Coupon / `oof_dec1_coupon` | [Download Coupon model](https://github.com/yw041202/AIAA-3102-Final-Project-General-Algorithm-SuperAgent/releases/download/model-artifacts-20261202/coupon-oof_dec1_coupon-model.zip) | 871,874 bytes (~0.87 MB) | `6fbf325` |
| Headlines / `coverage_dec1_headlines` | [Download Headlines model](https://github.com/yw041202/AIAA-3102-Final-Project-General-Algorithm-SuperAgent/releases/download/model-artifacts-20261202/headlines-coverage_dec1_headlines-model.zip) | 599,977,764 bytes (~600 MB) | `ea8d5b5` |

Download [SHA256SUMS.txt](https://github.com/yw041202/AIAA-3102-Final-Project-General-Algorithm-SuperAgent/releases/download/model-artifacts-20261202/SHA256SUMS.txt) and [model-manifest.json](https://github.com/yw041202/AIAA-3102-Final-Project-General-Algorithm-SuperAgent/releases/download/model-artifacts-20261202/model-manifest.json) for file hashes, source fingerprints and run results. Verify each ZIP with PowerShell `Get-FileHash <model.zip> -Algorithm SHA256` before extraction. GitHub's automatically generated source archives do not contain these model bundles.

These are the original independently verified artifacts from **different source versions**, not a new joint run of both tasks. Use the corresponding code and locked environment to reproduce the recorded predictions; Headlines was verified with its Linux/CUDA DeBERTa deployment. Teacher data must be supplied separately. The Release is for team acceptance (`official_result=false`), and does not replace final submission-version verification.

To reproduce predictions, extract the appropriate model ZIP, keep its files together, and use the matching environment:

```powershell
.\.venv\Scripts\python.exe -m partd predict --artifact <extracted-model-directory> --data-root <dataset-directory> --output <new-predictions.csv>
```

## Tests and verification

Latest change verification: **207 A/D checks passed across Windows and Linux**, including 27 new tabular-search checks, real C execution, OOF alignment, cache integrity, fit budgets and model reloading. This is not a fresh all-module test run: the previous main verification was **238 passed, 0 failed, 0 errors, 0 skipped** on 2026-11-30. See the latest evidence for exact platform selection and the unresolved Windows XGBoost issue. The command below runs the broader suite and may encounter that native Windows failure unless those two backend checks are run separately on Linux.

```powershell
$env:PARTB_ROOT = (Resolve-Path partb).Path
$env:PARTC_ROOT = (Resolve-Path partc).Path
New-Item -ItemType Directory -Force runs | Out-Null
# For full image coverage, first follow ENVIRONMENT.md to install the vision
# lock and provision both verified checkpoints, then set VISION_WEIGHTS_ROOT.
.\.venv\Scripts\python.exe -m pytest parta/tests partb/tests partc/tests partd/tests --import-mode=importlib --basetemp=runs/tests -q -o addopts=
```

Pytest clears its base directory; keep it separate from experiments and ledgers. Image tests skip without optional dependencies/weights, so a reduced run is not full image acceptance. Windows timeout tests need permission to terminate their own child processes. Autonomous training/prediction never downloads checkpoints.

## Submission and documentation

Course deliverables include source and a unified entry point, environment instructions, runnable final solutions and predictions, `report.pdf`, execution/usage logs, a shared presentation and an AI usage statement. Formal reported results must come from the same final submitted Agent version. If execution-affecting code/configuration changes, rerun the full autonomous workflow and retain previous evidence under its original version.

- [Part A architecture and operating details](parta/README.md)
- [D integration and cross-review](PARTD_INTEGRATION_20261129_ZH.md)
- [Configuration feedback and historical ledger reconciliation](PLANNER_FEEDBACK_AND_LEDGER_20261127_ZH.md)
- [Budget, key isolation and environment fixes](FIXES_20261126_ZH.md)

External visual-weight eligibility and dated pricing evidence require team/course confirmation. B's separately reported calls remain pending original-log verification; local verified ledgers do not claim to cover every member's independent usage. No arbitrary-code sandbox, parallel ledger service or automatic resume is claimed.

AI tools, including Codex, assisted development, integration, tests and documentation. Every member remains responsible for understanding the system and disclosing their AI usage in the shared submission.
