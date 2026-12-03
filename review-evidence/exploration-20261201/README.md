# A family exploration verification

See [Chinese implementation report](../../A_EXPLORATION_20261201_ZH.md) and [A configuration reference](../../parta/README.md#family-exploration-policy).

This acceptance uses synthetic data, scripted planners and the real C/D execution path. It makes no paid LLM calls and does not measure accuracy on teacher datasets. Unit tests separately check pretrained-size coverage, optional-dependency gating, failure limits, rejected-plan bounds, and budget/API failure precedence.

The three-family execution uses LR, Random Forest and LightGBM with `patience=1`. All three attain the same perfect accuracy on intentionally simple artificial data; coverage still completes before refinement/stop. Final export and independent C prediction succeed on twelve inputs whose test-label cells are sentinels that must never enter planner context. The perfect synthetic score is an interface check, not a project performance claim.

The source fingerprint and final test counts are in `verification.json`. `regression.xml` contains the final A and related D regression results; `new-policy.xml` contains the focused policy checks. `synthetic-run/` retains the run summary, exploration states, configuration, decisions, requests, results and predictions. The model files and temporary fixture paths remain local test artifacts. `manifest.json` records SHA-256 hashes of the curated evidence files.

Initial default temporary paths exceeded existing Windows path-length limits for some executor log directories. The final tests use a short workspace base directory and include the originally affected cases. Legacy interface/cache tests explicitly retain the legacy policy; the new policy has dedicated coverage tests. No GitHub push was performed.
