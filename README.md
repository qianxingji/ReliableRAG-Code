# ReliableRAG

Code and aggregate verification artifacts for **Selecting Between Original and Repaired RAG Answers: A Controlled Study of Accuracy and Harmful Replacements**.

ReliableRAG studies a fixed post-generation decision: after the same reader has produced an original answer and a repaired answer, should the system keep the original or switch to the repair? The accepted Qwen2.5-3B-Instruct experiment and prospective Mistral-7B-Instruct-v0.3 extension each use the same known 6,000 question groups, 18,000 traces, three multi-hop QA datasets, three retrievers, and a fixed global budget of 900 replacements per non-Keep policy. Mistral repeats the three-head protocol with reader-specific refitting; it is not a new-question holdout or unchanged-head transfer.

## What this repository contains

- the byte-identical historical state-symmetric HGB feature and selector source used by the study;
- the paired Generate-but-Verify NLI scoring component;
- the supervision-matched logistic fitting and disjoint calibration procedure used by all five current heads;
- fixed cohort, eligibility, top-K allocation, and aggregate analysis code;
- a text-free 18,000-trace numeric bundle with opaque question-group IDs;
- a text-free 13,500-trace development bundle and the five accepted fitted
  parameter records, permitting numerically equivalent refitting of all current
  Recovery heads across the tested platforms;
- sealed aggregate point estimates and confidence-interval summaries;
- a standard-library verifier that checks 129 reporting statements; and
- tests that exercise the released code without downloading models or benchmark data.

For Qwen, the only supported joint positive comparison is `HGB_GBV_R` versus `GBV_ONLY_R`. Neither primary Mistral comparison passes its joint rule. Both readers show reduced Damage relative to HGB-only under their separate adjusted families, without establishing EM superiority or non-inferiority. The study does not establish a joint advantage over `HGB_ONLY_R`, advancement of `ROA-FULL`, reader transfer, unseen-domain transfer, a new selector architecture, or an end-to-end deployment claim.

## Mistral numeric reproduction

This snapshot includes the [Mistral numeric bundle](outputs/mistral_reproduction_v1/MISTRAL_NUMERIC_BUNDLE.tar.gz) (45,367,677 bytes; SHA-256 `36f15db98f00b975837b9e84c2c8d57ba8449b038e4585717175cc9131a47cd8`). Full numeric replay reconstructs all 84 development fits, all 18,000 scores/actions, and all 20,000 draws and stored weights exactly. See [the complete Mistral runbook](docs/MISTRAL_DELIVERY_RUNBOOK.md) for extraction, hashes, exact commands, and scope. The existing Qwen workflow below is unchanged.

Use Python 3.10 in a new virtual environment, from the repository root:

```sh
python -m pip install -r requirements-mistral-lock.txt
python -m pip install --no-deps -e .
python scripts/verify_repository.py
python -m tarfile -e outputs/mistral_reproduction_v1/MISTRAL_NUMERIC_BUNDLE.tar.gz reproduced/mistral_v1
python scripts/replay_mistral_public_all.py --bundle reproduced/mistral_v1
```

Extract into a new empty destination. Successful complete replay requires exit code zero and `PASS_COMPLETE_PUBLIC_MISTRAL_NUMERIC_REPLAY`. The original execution receipt records publication status at its execution date; it is preserved as historical evidence. Code/numeric availability does not imply final author approval of the manuscript or Submission Ready status.

## Qwen public statistical reproduction

Python 3.10 or newer is required. The lock file records the exact tested
non-neural environment.

```bash
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
python scripts/reproduce_all.py
```

The workflow first refits the five current heads from the released numeric
development bundle and verifies their preprocessing values, coefficients, and
calibrators to a fixed `1e-10` absolute/relative tolerance. Iterations, target
counts, design hashes, ranking metadata, and the complete eligible probe
ordering remain exact checks. It then
rebuilds all nine-policy point estimates and the complete 20,000-draw
dataset-stratified question-cluster bootstrap from released trace-level numeric
records. The rebuilt point estimates and intervals must equal the sealed public
files exactly. It then runs the unit suite, the 129-statement reporting verifier,
and the repository-integrity verifier. The workflow performs ten CPU logistic
fits and no neural forward pass.

The trace bundle contains scores, actions, and numeric EM/F1 outcomes. It uses
dataset-local `qNNNN` group identifiers that preserve the canonical tie order;
benchmark sample IDs and all question, context, reference, answer, and passage
text are absent.

## Repository map

- `src/mars/state_symmetric.py`: authenticated historical 48-feature HGB implementation.
- `src/verification/gbv_nli.py`: paired post-answering NLI scorer.
- `src/arbitration/empirical_contract.py`: fixed development and fresh-cohort membership rules.
- `src/arbitration/empirical_panel.py`: eligible-row preprocessing, L2-logistic fitting, and disjoint Platt calibration for the five current Recovery heads.
- `src/evaluation/`: answer normalization and resampled top-K allocation.
- `scripts/empirical_analysis_math.py`: frozen point-estimate and bootstrap arithmetic.
- `scripts/reproduce_paper_statistics.py`: exact point-estimate and full-bootstrap reconstruction.
- `outputs/cas_q2/empirical_analysis_v1/`: sealed aggregate results. The historical directory name is retained because its hashes are cited by the verifier; the paper's current target is CAS Q3.
- `outputs/reproduction_v1/`: compressed text-free trace-level numeric inputs and their release manifest.
- `outputs/reproduction_v1/DEVELOPMENT_NUMERIC.jsonl.gz`: opaque numeric
  development features, binary EM outcomes, and frozen fit/calibration roles.
- `outputs/reproduction_v1/CURRENT_HEADS.json`: accepted preprocessing,
  coefficient, Platt-calibration, iteration, target-count, and hash records.
- `docs/`: method, data, reproduction, and Claim boundaries.

## Data and model boundary

Benchmark questions, contexts, answers, generated candidates, original sample
identifiers, model weights, historical learned estimators, indexes, and private
forensic receipts are not redistributed. The public numeric bundles are
sufficient to refit the five current logistic heads and reconstruct the reported
selection statistics and bootstrap, but not to rerun retrieval, generation, or
neural scoring. Download benchmark data
and pretrained models from their official sources under their respective terms.
See `DATA.md`, `THIRD_PARTY_NOTICES.md`, and `docs/REPRODUCIBILITY.md`.

The public package reproduces the statistical analysis from released numeric
traces and exposes the method code. It does not regenerate the accepted 18,000
neural traces from benchmark text and model assets.

## License

Project-authored source code is available under Apache License 2.0. Dataset, model, dependency, aggregate-result, manuscript, and third-party rights remain separate; see `LICENSE_SCOPE.md`.

## Citation

Citation metadata is in `CITATION.cff`. Replace its manuscript status with the final article DOI after publication and archive the exact release in a DOI-minting repository.
