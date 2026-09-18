# Prospective Mistral second-reader reproduction

This branch contains the result-independent public replay code prepared before the Mistral development experiment completed. It is not evidence that Mistral has passed development acceptance or formal confirmation, and it does not change the current Qwen-based paper claims.

The future text-free Mistral bundle must provide:

- 13,500 anonymous development rows with the frozen fit/calibration role and explicit three-fold membership;
- all development candidate, selected-model and fixed-C=1 fitting records;
- 18,000 anonymous formal-test rows containing label-blind HGB/GBV features, regenerated scores, fixed-cap actions and numeric EM/F1 outcomes;
- the exact 20,000-draw bootstrap files, independent validations, final Claim audit and complete sanitized failure ledger.

The anonymous IDs preserve the private IDs' dataset-local lexicographic order. This retains canonical input order, score-tie behavior, question-group order and bootstrap strata without publishing private identifiers. The explicit `cv_fold` field preserves the original private-ID-derived development folds.

Once the accepted bundle exists, run the three stages in order:

```bash
python scripts/replay_mistral_public_tuning.py --bundle <bundle> --source-root .
python scripts/replay_mistral_public_actions.py --bundle <bundle> --source-root .
python scripts/replay_mistral_public_analysis.py --bundle <bundle> --source-root .
```

The first stage refits all three reader heads and exempts only private identity hashes. The second regenerates every test score and the fixed global 900 actions. The third regenerates point estimates, all bootstrap draws, simultaneous intervals and binary weight storage. The final release must require all three PASS receipts.
