# Claim and evidence summary

## Study object

Each trace has a fixed original answer and a fixed repaired answer. A policy
selects Keep or Replace after both candidates and all policy scores have been
acquired. The initial accepted reader is Qwen2.5-3B-Instruct at revision
`aa8e72537993ba99e69dfaafa59ed015b17504d1`.

The population contains 6,000 question groups and 18,000 traces from
HotpotQA, 2WikiMultiHopQA and MuSiQue, each crossed with BM25, dense and hybrid
retrieval. The bounded source pools contain 19,352, 11,746 and 23,618 rows,
respectively. These are source-pool sizes rather than evaluation denominators.

## Policies and fairness

The complete Qwen policy set is Keep, HGB, GbV, ROA-FULL, ROA-NOGBV, HGB_GBV_R,
HGB_ONLY_R, GBV_ONLY_R and V2. HGB is an upstream signal and comparator. GbV is
a paired adaptation of Generate but Verify Post-Answering NLI. HGB_GBV_R is an
ordinary calibrated logistic head over HGB and GbV signals.

Five fitted heads use the same development identities, labels, fit budget,
eligibility mask and global top-K allocation. The Qwen phase recorded 185 scientific
fit calls: 178 control/panel fits and seven historical reproduction fits.
Every non-Keep policy acts on 900 of 18,000 traces under the primary fixed
allocation.

## Outcomes and intervals

EM Recovery counts selected 0-to-1 transitions. Damage counts selected 1-to-0
transitions. Net equals Recovery minus Damage, and full-population EM change is
`100 * Net / 18,000` percentage points. Damage rate is
`100 * Damage / 18,000` percent; differences between those rates are percentage points.

The primary family comprises EM and Damage for three ordered comparisons.
Intervals use 20,000 dataset-stratified question-cluster bootstrap draws. Each
question's three retriever siblings share its multiplicity, and the global
900-action allocation is recomputed in every primary draw. Bonferroni-adjusted
percentile bounds use quantiles 0.05/12 and 1-0.05/12. Fixed original actions on
the same draws are secondary sensitivity results.

| Ordered comparison | EM difference, pp | Damage difference, pp | Joint rule |
|---|---:|---:|---|
| ROA-FULL - HGB_GBV_R | +0.0444 [-0.1333,+0.2037] | +0.0611 [+0.0000,+0.1278] | Not met |
| HGB_GBV_R - HGB_ONLY_R | +0.0556 [-0.1556,+0.3167] | -0.0833 [-0.1833,-0.0056] | Not met |
| HGB_GBV_R - GBV_ONLY_R | +0.2333 [+0.0722,+0.4333] | -0.0722 [-0.1444,-0.0278] | Met |

The joint rule requires a strictly positive adjusted EM range and a strictly
negative adjusted Damage range. A bound touching zero is inconclusive.

## Claim boundary

The evidence supports a comparison-dependent empirical result on one fixed
Qwen reader condition. It does not support method novelty, joint EM/Damage superiority or EM non-inferiority relative to
HGB_ONLY_R, advancement of ROA-FULL, reader transfer, unseen-domain transfer,
causal or counterfactual identification, a formal risk guarantee, improved
faithfulness, or reduced end-to-end computation.

ID-level separation was checked for the recorded cohorts, but semantic overlap
and pretrained-model contamination were not audited. Phi evidence terminated
at a failed semantic validation gate. The prospective Mistral extension has now completed all eleven producer/independent-validator stages, including the full formal outcome and statistical pipeline. Its separate within-reader findings and exact numeric reproduction are summarized below. It supplies second-reader effect evidence, while providing neither unchanged-head transfer nor a new-question holdout.

## Accepted Mistral extension

The reader is `mistralai/Mistral-7B-Instruct-v0.3` at revision `c170c708c41dac9275d15a8fff4eca08d52bab71`, NF4/double-quant/BF16. It uses the same known6000 question groups and18000 traces, with independent reader-specific head fits. Effective fit/calibration rows are2903/681, with670/130 Recovery positives. Three grouped development folds evaluate8 candidates per head; selected C values are fusion10/HGB-only1/GbV-only0.1, all unweighted. The producer records84 fits and its independent validator84 audit refits; these are distinct from the earlier Qwen-phase account.

Fusion has422 Recovery/3 Damage/475 Neutral, versus HGB-only430/15/455 and GbV-only371/10/519. Primary contrasts, in percentage points:

| Comparator | EM difference and adjusted range | Damage difference and adjusted range | Joint rule |
|---|---|---|---|
| HGB-only | +0.0222 [-0.1944,+0.2556] | -0.0667 [-0.1333,-0.0111] | Not met |
| GbV-only | +0.3222 [+0.1444,+0.5000] | -0.0389 [-0.0778,+0.0056] | Not met |

All20000 draws use seed20260930, question-cluster resampling stratified by dataset, per-draw top-K900 reallocation and the separate four-endpoint adjusted quantiles0.00625/0.99375. Neither C1 descriptions nor fixed-action sensitivity rescues a primary joint rule. Separate reader families do not establish a formal interaction or combined familywise guarantee.

Damage is reduced relative to HGB-only in both reader-specific primary families without establishing EM superiority/non-inferiority. Joint improvement relative to GbV-only is supported for Qwen and not for Mistral. These are bounded empirical findings, not architecture novelty, universal fusion, unseen-question or domain generalization, or deployment savings. The historic fit-time proof gap remains.

The Mistral text-free numerical companion has passed full export replay, archive-only restoration and a freshly installed isolated Python3.10 environment:84 refits, every18000 score/action row, all20000 bootstrap draws/weights/intervals and31 public tests. See `MISTRAL_DELIVERY_RUNBOOK.md` and the sanitized acceptance receipt. This snapshot includes the companion archive and replay entry point; no raw neural regeneration is claimed. Code/numeric availability is separate from final manuscript author approval.
