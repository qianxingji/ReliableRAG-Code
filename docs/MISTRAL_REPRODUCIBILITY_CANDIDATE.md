> Historical preparation document. The obsolete unified/V5 build route below remains documented for provenance; the accepted standard-route delivery uses `MISTRAL_STANDARD_ROUTE_RELEASE_CANDIDATE.md` and `MISTRAL_DELIVERY_RUNBOOK.md`. Do not fabricate a V5 completion receipt.

# Prospective Mistral second-reader reproduction

This branch contains the result-independent public replay code prepared before the Mistral development experiment completed. It is not evidence that Mistral has passed development acceptance or formal confirmation, and it does not change the current Qwen-based paper claims.

The future text-free Mistral bundle must provide:

- 13,500 anonymous development rows with the frozen fit/calibration role and explicit three-fold membership;
- all development candidate, selected-model and fixed-C=1 fitting records;
- 18,000 anonymous formal-test rows containing label-blind HGB/GBV features, regenerated scores, fixed-cap actions and numeric EM/F1 outcomes;
- the exact 20,000-draw bootstrap files, independent validations, final Claim audit and complete sanitized failure ledger.

The anonymous IDs preserve the private IDs' dataset-local lexicographic order. This retains canonical input order, score-tie behavior, question-group order and bootstrap strata without publishing private identifiers. The explicit `cv_fold` field preserves the original private-ID-derived development folds.

The prospective exporter is also result-independent. It refuses to create a bundle
unless the development tuning client acceptance, one-time formal-test completion,
post-test client audit, and prospective interpretation lock all pass and bind one
another. It validates every producer manifest and independent validation before
reading numeric rows. Private sample IDs, answer text, benchmark text, retrieved
passages, paths, diagnostics, tracebacks, and private fold hashes are not released.
The complete private failure index is retained by hash; the public ledger includes
one redacted entry per indexed failure. Indexed evidence may be structured JSON or
opaque artifacts such as nonempty stderr logs and superseded controller sources;
only format, size, hashes, and redacted metadata are released.

After those gates exist, create the bundle with:

```bash
python scripts/build_mistral_public_reproduction_bundle.py \
  --development-root <accepted-development-root> \
  --development-client-acceptance <development-client-acceptance.json> \
  --test-root <accepted-formal-test-root> \
  --formal-completion <formal-completion.json> \
  --client-audit <post-test-client-audit.json> \
  --interpretation-lock <prospective-interpretation-lock.json> \
  --failure-index <complete-private-failure-index.json> \
  --output <new-public-bundle-directory> \
  --failure-output <new-local-failure-record.json>
```

The output directory must not already exist. The exporter regenerates explicit folds,
joins only numeric outcomes, copies the independently validated analysis artifacts,
seals exact recursive hashes, and runs all three public replay stages before making
the output directory visible. A failed build leaves the staging directory and a local
failure record for audit.

Once the accepted bundle exists, run the three stages in order:

```bash
python scripts/replay_mistral_public_tuning.py --bundle <bundle> --source-root .
python scripts/replay_mistral_public_actions.py --bundle <bundle> --source-root .
python scripts/replay_mistral_public_analysis.py --bundle <bundle> --source-root .
```

The first stage refits all three reader heads and exempts only private identity hashes. The second regenerates every test score and the fixed global 900 actions. The third regenerates point estimates, all bootstrap draws, simultaneous intervals and binary weight storage. The final release must require all three PASS receipts.
