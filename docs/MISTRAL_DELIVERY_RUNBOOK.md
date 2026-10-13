# Mistral exact numeric replay

This snapshot contains the text-free numerical companion and complete replay entry.
The accepted experiment and exporter source are preserved. Numerical reproducibility
does not establish a positive scientific result or Submission Ready status.

## Files and authenticity

The archive is `outputs/mistral_reproduction_v1/MISTRAL_NUMERIC_BUNDLE.tar.gz`:

- size: 45,367,677 bytes;
- SHA-256: `36f15db98f00b975837b9e84c2c8d57ba8449b038e4585717175cc9131a47cd8`;
- original uncompressed manifest SHA-256: `5fbd90f0517c0f33628a814daa1e4ee08ca724fa7ce3b9247735ac11d608e425`;
- original full replay acceptance SHA-256: `0aaad9fbfd7e9d520b6f01b9ac3aefea03872fc581f8908b6e46026a7da3f973`;
- exporter/replay source commit: `535944a10b031c6039e176d320dabf0d6eb9ddaf`.

The archive contains thirteen regular files (twelve payloads and their exact
recursive manifest). Compression changes no payload bytes or expected scientific
hash. A separate delivery manifest describes packaging; it does not replace the
scientific manifest. Allow at least 1 GB free space for extraction and temporary
bootstrap replay storage. A GPU, model downloads, API keys and benchmark text are
not needed for this numeric replay.

## Reproduce from this snapshot

Use Python 3.10 and the actual Mistral versions in `requirements-mistral-lock.txt`. From the
repository root, in a new virtual environment:

```sh
python -m pip install -r requirements-mistral-lock.txt
python -m pip install --no-deps -e .
python scripts/verify_repository.py
python -m tarfile -e outputs/mistral_reproduction_v1/MISTRAL_NUMERIC_BUNDLE.tar.gz reproduced/mistral_v1
python scripts/replay_mistral_public_all.py --bundle reproduced/mistral_v1
```

Extract into a new empty destination. Before extraction, compare the archive
SHA-256 to the value above using `sha256sum` or PowerShell `Get-FileHash`.
The replay entry verifies complete extracted membership, sizes and hashes before
reading rows. It runs development refitting, score/action reconstruction and the
complete bootstrap in dependency order. Success requires exit code zero and
`PASS_COMPLETE_PUBLIC_MISTRAL_NUMERIC_REPLAY`, with all three stage statuses:

1. `PASS_EXACT_PUBLIC_MISTRAL_DEVELOPMENT_TUNING_REPLAY`
2. `PASS_EXACT_PUBLIC_MISTRAL_SCORE_AND_ACTION_REPLAY`
3. `PASS_EXACT_PUBLIC_MISTRAL_ANALYSIS_REPLAY`

No success is inferred from the existence of old output files. Failure should
retain the full command, runtime versions, exit code and traceback; do not edit
expected hashes, round numbers or substitute a smaller bootstrap.

## What is checked

Development: 13,500 traces/4,500 groups, fixed fit/calibration roles and explicit
three grouped folds. Eight candidates per head are C={0.01,0.1,1,10} crossed with
none/balanced class weights. All 84 fits and 168 begin/end events are reconstructed.
Effective fit/calibration counts are 2,903/681 and Recovery positives 670/130.
Selected C values are fusion10, HGB-only1 and GbV-only0.1, all unweighted.

Actions: all 18,000 rows/6,000 groups, 5,060 eligible rows, every score and action,
and exactly 900 replacements per primary/fixed-C1 policy. Anonymous development
key hashes are derived in memory solely to bind model-role identity annotations.
Coefficient, preprocessing and calibration values are unchanged.

Analysis: seed20260930, dataset-stratified question-cluster bootstrap, 20,000
draws, per-draw top-K900 reallocation, four primary endpoints and adjusted
quantiles 0.00625/0.99375. Points and intervals match exactly; both the complete
draw JSONL and 240,000,000-byte weight file match their original byte hashes.

## Scope and scientific boundary

Neither Mistral primary comparison passes its strict joint EM/Damage rule.
Against HGB-only, fusion reduces Damage15 to3 but its EM interval crosses zero.
Against GbV-only, its EM interval is positive but its Damage interval crosses
zero. Fixed-C1 and fixed-action sensitivity results cannot rescue either rule.
This repeats a protocol with refitted heads on the known Qwen cohort; it is not
unchanged-head transfer, an independent new-question holdout, architecture
innovation, a model-size experiment or evidence of deployment-cost savings.

The text-free bundle reconstructs downstream numerical fitting and selection,
not retrieval/generation/NLI neural execution or EM/F1 scoring from raw answers.
Original IDs, question/context/answer/reference/passage text, model weights and
private logs are absent. Identity-hash exemptions are limited to anonymized
keys; numerical comparisons introduce no tolerance. Exact behavior has been
tested on the recorded host/runtime; other-platform equality is not guaranteed.

The redacted ledger retains all359 indexed records, including two explicitly
missing inventory-tool generated caches with their original expected hashes.
These are not restored original bytes. The count includes diagnostics and
supersessions, not359 failed experiments. Original historical fit-time provenance
gaps remain; this prospective replay cannot repair them.

Code/numeric availability is separate from final manuscript author approval, which
remains pending. Institutional review requirements have not been established for
this code release; no completed institutional approval is claimed. The historical
execution receipt retains its original publication-status field, describing the
state at that execution date. CAS Q3 STATUS: NOT READY.

## Completed delivery restoration

A separate process restored the full code archive bound to commit `af0848754083471de97274486feffcd579eba891` into a new empty directory, checked all13 extracted numeric files, passed the318-check repository verifier and replayed all84 fits/18000 scores-actions/20000 draws with real exit0 and empty stderr. The code archive SHA-256 is `2bd8829a10d030bb032146e064775772b65e157b17abd2df9bb8b0f9900783fe`. This was a separate process on the same Windows host using the existing numerical runtime, not a newly installed environment or other-host certification.

The original Qwen lock file has joblib1.6.0 and threadpoolctl3.7.0; actual Mistral execution used joblib1.5.3 and threadpoolctl3.6.0. Its separate lock file records that distinction. A subsequent fresh-environment installation and full replay has now passed actual terminal and client acceptance. Its exact tested source commit is `682a16c3bfc676e241bfdbed4458722079dd35d1`; its code archive SHA-256 is `cb8b200d9c3da095a9a6c3cc9e69b79ff39984a1f0be0ca0bd2560e0feaa8669`. The run removed the old PYTHONPATH, disabled user-site packages, installed all six exact versions from PyPI into a new isolated virtual environment, reconstructed all84 fits/18000 scores-actions/20000 draws, and passed31 public tests plus323 repository checks. All six bound child processes exited zero. The numerical replay stderr was empty; unittest success was recorded in its normal stderr stream. This remains same-host Windows reproduction, not another-host or OS validation. The public receipt is `outputs/mistral_reproduction_v1/FRESH_ENVIRONMENT_REPLAY_ACCEPTANCE.json`. Scientific core and replay code bytes are unchanged from the accepted snapshot.
