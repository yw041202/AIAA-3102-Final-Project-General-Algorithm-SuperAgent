# Main verification — November 30, 2026

Verified main commit: `0df5c575c3ebd0c7fe0fc813d485301133eb5e1a`.
Production source SHA-256: `5b1edd0750a53d505487877e38729e270c8014f05052d8eb9bffd7e5f098997e`.
No runtime implementation changes were needed for this verification.

## Environment and tests

Windows, CPython 3.11.5, all 46 base and 9 optional vision package pins verified. The locked interpreter from the November 29 integration worktree was reused, with `PYTHONPATH` explicitly pointing to the main checkout and its `partc/src` and `partd/src` directories. Module locations were checked before execution. Both verified image checkpoints were provided locally.

The full suite completed with **238 passed, 0 failures, 0 errors, 0 skips** in approximately 17 minutes. See [full-tests.xml](full-tests.xml) and [verification.json](verification.json). The original run configuration, decisions and outputs are archived below; local absolute paths identify the original machine and must be adapted for another machine.

## Fresh autonomous runs

| Task / run ID | Selected experiment / model | Validation accuracy | Test accuracy | Predictions | Calls | New course-accounted cost |
|---|---|---:|---:|---:|---:|---:|
| Coupon / `main30` | `experiment_001` / HistGradientBoosting | 76.3054% | 76.9807% | 2,537 | 4 | RMB 0.024522 |
| Headlines / `main30` | `experiment_004` / joint word/character difference + LogisticRegression | 69.3617% | 66.9864% | 3,232 | 6 | RMB 0.029112 |

Both runs succeeded. Coupon stopped at the patience limit; Headlines reached six planning steps. Selection used validation accuracy. Final test evaluation followed selection and prediction. These are engineering verification runs with `official_result=false`, not a team-declared official submission. No manual model/configuration changes were made during either run.

- [Coupon summary](coupon/summary.json), [selection](coupon/selection.json), [final evaluation](coupon/final_evaluation.json), [predictions](coupon/predictions.csv), [model bundle](coupon/final_model.zip).
- [Headlines summary](headlines/summary.json), [selection](headlines/selection.json), [final evaluation](headlines/final_evaluation.json), [predictions](headlines/predictions.csv), [model bundle](headlines/final_model.zip).

Independent processes reloaded each exported model and produced prediction CSVs byte-identical to the original run. Raw command output is preserved in each task's `independent-prediction.log`; it includes warnings followed by a successful structured result. Coupon emitted a non-fatal physical-core detection warning and fell back to logical cores. Shared input rows were also reported by the data audit; the instructor's splits were preserved.

| Task | Prediction CSV SHA-256 |
|---|---|
| Coupon | `7081154f97e26747143f1bf0dab2347e253efa18d32ef905cf165da807a2f345` |
| Headlines | `eb4873d4411624ebca1e855cd01b2c5fc2bdb516477a3b60ddadf1b1d302def8` |

Saved-artifact reproducibility does not imply identical results from a fresh LLM planning run. See the [root README](../../README.md) for the November 29 comparison and variability explanation.

## Budget reconciliation

The two runs were executed serially using the existing shared ledger. All historical entries and uncertain reservations were preserved. The 10 new calls were settled and matched to individual LLM logs, totaling **RMB 0.053634**, with no new uncertain usage.

| Task | Cumulative settled cost after these runs | Existing uncertain reservation |
|---|---:|---:|
| Coupon | RMB 0.075248 | RMB 0.014576 |
| Headlines | RMB 0.082907 | RMB 0.010817 |

These amounts follow the configured course pricing table (`course_off_peak_20261021`); they are not verified provider deductions. Historical amounts cover this ledger, not every member's independent activity. Previously reported B usage without raw evidence remains separate. Dated pricing evidence still needs course confirmation.

Run the offline reconciliation check from the repository root:

```powershell
python review-evidence/main-20261130/verify_ledger.py
```

The check compares [ledger-before.json](ledger-before.json) with [ledger-after.json](ledger-after.json), preserves the old prefix exactly, and recomputes each new cost from logged tokens. [manifest.json](manifest.json) records SHA-256 hashes of all other files in this evidence directory, including the model archives. No API key or raw instructor dataset is included.
