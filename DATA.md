# Data access and redistribution

The study uses HotpotQA, 2WikiMultiHopQA, and MuSiQue. This repository does not redistribute their questions, contexts, annotations, or answers. Obtain each benchmark from its official project or repository and comply with its terms.

The JSON files under `outputs/cas_q2/empirical_analysis_v1/` are sealed aggregate
study results. The compressed
`outputs/reproduction_v1/TRACE_NUMERIC.jsonl.gz` file contains the 18,000
trace-level numeric analysis inputs: common eligibility, policy scores, realized
actions, and original/repaired EM and token-F1 outcomes. It replaces each
benchmark sample identifier with a dataset-local `qNNNN` ordinal. The ordinal
preserves the canonical tie order and the three-retriever sibling grouping.

`outputs/reproduction_v1/DEVELOPMENT_NUMERIC.jsonl.gz` contains 13,500
text-free development traces with the 11 numeric score inputs, binary original
and repaired EM outcomes, eligibility, and frozen fit/calibration role. It uses
the same dataset-local opaque-ordinal convention. The file permits numerically equivalent
refitting of the five Qwen logistic Recovery heads, with fixed `1e-10` absolute/relative
parameter tolerances and exact structural/ranking checks. Their accepted parameters
and fit metadata are in `CURRENT_HEADS.json`.

The numeric bundle contains no question text, context text, reference answer,
generated answer, retrieved passage, annotation, or original benchmark sample
identifier. `outputs/reproduction_v1/MANIFEST.json` binds the bundle to the
sealed private inputs and accepted aggregate outputs by SHA-256.

The accepted experiment used fixed, dataset-specific pools derived from the
selected benchmark contexts. Those pools and the generated candidate pairs
remain outside this public repository. The public repository supports numerically equivalent current-head refitting,
exact point-estimate and full-bootstrap reconstruction, source
inspection, and aggregate-result verification. It does not support end-to-end
retrieval, generation, or neural scoring.

Editors or reviewers who require deeper evidence may request access through a channel approved by the handling editor, subject to benchmark, model, institutional, and confidentiality constraints.

## Mistral numerical companion

This snapshot additionally contains the compressed text-free Mistral bundle and its original exact recursive manifest. It provides 13,500 development rows with explicit grouped CV folds, 18,000 formal numeric traces, sanitized selected/C1 parameter records, 168 fitting events representing 84 actual refits, and complete 20,000-draw analysis/weight storage. Every score, action, point estimate, interval and stored draw/weight file matches the accepted scientific execution. Only anonymous identity annotations are rebound; no scientific parameters or calculations are changed.

The bundle includes a redacted 359-entry failure/supersession/diagnostic ledger; two missing original inventory-tool cache snapshots remain explicit. This count is not the number of failed scientific experiments. Historical fit-time evidence gaps remain. The companion archive and full replay entry point are included in this snapshot. Final manuscript author approval remains separate and pending. See `docs/MISTRAL_DELIVERY_RUNBOOK.md`.
