# December 1 integration verification

See [integration report](../../INTEGRATION_20261201_ZH.md) for merged branches, implementation details and limitations.

Production SHA-256: `c3bbeb38aaef8adf5925ad7d548ca99eaf7a89567764bc50cc40b407b19e801a` on both Windows CPU and Linux GPU.

- Windows full suite: **280 passed, 1 failed, 0 skipped**. The failing descendant-process cleanup test passed separately outside execution restrictions. Both original and repeat XML reports are retained.
- Linux GPU preflight: **11 passed** (new A integration, DeBERTa and process cleanup).
- Coupon autonomous test accuracy: **75.6405%**, validation **76.1084%**, selected HGB, 10 calls / RMB 0.112037.
- Headlines autonomous test accuracy: **68.0074%**, validation **69.7872%**, selected joint TF-IDF difference + LR, 3 calls / RMB 0.016054. DeBERTa was available but was not selected or trained by this three-step planner run.
- Independent saved-model predictions were byte-identical for both autonomous runs. These remain engineering verification (`official_result=false`).

Each task folder contains its configuration, planner observations, decisions, execution records, validation results, selection, final predictions/evaluation and complete exported model ZIP. Enhanced planner observations include a few truncated training examples; full teacher datasets are excluded.

The separate DeBERTa check used train/validation only, fixed small-model settings, two epochs and no paid LLM calls. It reached 69.3617% validation accuracy; independently reloaded IDs, labels and probabilities matched (maximum probability difference 0). See `deberta-validation-result.json`, `deberta-validation-prediction.json` and `deberta-reproduction-proof.json`. Its large portable model ZIP is retained locally under `runs/integration-dec1` and is excluded from Git. It is not an autonomous final test result.

Budget snapshots show the original ledger, the explicit import of B's 45 documented calls (21 Coupon / 24 Headlines), and the subsequent 13 calls in these runs. Historical entries and uncertain reservations are preserved; all new calls settled. Source task ID mappings are in `b-import-provenance.json`. B's original comparison pricing versions are preserved; price-date provenance still requires team confirmation. Undocumented historical teammate usage is not silently treated as verified.

`verification.json` records the key measurements. `gpu-environment.txt` is the exact CUDA environment snapshot; `manifest.json` hashes all other curated evidence files. `verify_evidence.py` validates the archive and ledger append operations offline without model API calls.
