# Follow-up: autonomous rerun versus fixed-candidate development

See [Chinese report](../../FOLLOWUP_20261201_ZH.md). No production code changed for these runs.

- `headlines/`: complete ten-step autonomous run with verified small/base weights available, configuration, planner observations/decisions, execution logs, validation results, final selection, predictions, evaluation and exported model ZIP. The planner tried seven LR and three SVM configurations, selecting calibrated SVM. Validation accuracy 69.6809%, test accuracy 67.6361%. The separate fixed DeBERTa experiment does not replace this selection.
- `headlines-full-proof.json`: independent reloaded predictions matched byte for byte; ten calls cost RMB 0.069088 under course accounting.
- `ledger-before.json`, `ledger-after.json`: append-only cumulative accounting; all previous entries preserved.
- `coupon-reference/`: D's original fixed 16-member request reproduced through C using train/validation only. Accuracy 77.1921% and log loss 0.48067891860659157 match D's report. Independent reloaded validation probabilities matched exactly. This is development reproduction, not an autonomous Agent result; no new test evaluation.
- `pr-reports.json`: PR #4/#5 metadata and descriptions retrieved during the follow-up. D's 78.19% is DeBERTa-base validation; D's 78.64% is a prior fixed Coupon model's test score.

No full teacher datasets or credentials are included. Enhanced planner observations contain a few truncated training examples. Large fixed-reference model artifacts remain outside Git. The manifest and offline verifier preserve byte-level evidence integrity; they do not claim these results are official course submissions.

The separate DeBERTa-base reproduction completed four epochs, selected epoch 2, and matched D's 735/940 (78.1915%) validation accuracy and log loss 0.500519. Macro F1: 78.1677%; ROC-AUC: 0.864423. Training took about 714 seconds. It used train/validation only and made no LLM calls. See the base result, prediction and proof JSON files.
