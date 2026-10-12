# Released method definition

## Historical HGB signal

HGB is the frozen historical histogram-based gradient-boosting pairwise selector implemented in `src/mars/state_symmetric.py`. For answer `a_i` and evidence `E_j`, `L_ij` is the mean teacher-forced token log probability of the answer under that evidence. Each branch has eight features: own likelihood, cross likelihood, their difference, answer token length, added-document lexical compatibility, removed-document lexical compatibility, added-document sequence similarity, and removed-document sequence similarity.

The selector forms eight repaired-minus-original differences and interacts each with five pair-context variables: evidence-ID overlap, added-minus-removed retrieval score, new-document novelty, answer token F1, and saved BGE answer similarity. The resulting input has 48 dimensions. Dataset and retriever identity are not HGB inputs.

Historical fitting includes only pairs where exactly one answer is exact-match correct. The label is one for an incorrect original followed by a correct repair, and zero for the reverse transition. Every `(x,y)` is augmented with `(-x,1-y)`. At scoring time,

`h(x) = 0.5 * [p_H(1|x) + 1 - p_H(1|-x)]`.

A larger score favors the repaired answer. Fixed HGB parameters are 300 iterations, 15 maximum leaf nodes, learning rate 0.08, L2 regularization 1.0, and seed 20261834. The released source has SHA-256 `3724b5ac77722b70cabdf2589379d5584942f34ec81f3f5a04f88e0665f8f717`.

## Paired GbV signal and current heads

The GbV component assigns each branch the maximum entailment probability over its evidence chunks. The paired signal is repaired-branch score minus original-branch score. The fixed verifier is `MoritzLaurer/deberta-v3-large-zeroshot-v2.0` at revision `5a4338ab2151dc8db04ad53b42b6153382bf4f99`.

Raw HGB ranks directly by the frozen score. `HGB_ONLY_R` is a separate calibrated L2-logistic Recovery head using HGB, its missingness indicator, and retriever indicators. `HGB_GBV_R` adds the paired GbV margin and its missingness indicator. Neither current head refits historical HGB.

The five current Qwen heads use `src/arbitration/empirical_contract.py` for the fixed development split, feature widths, Recovery target, and logistic settings. `src/arbitration/empirical_panel.py` filters each partition to eligible rows, derives imputation and standardization values from eligible fitting rows only, fits the L2-logistic base head, and fits a separate Platt logistic model on disjoint calibration logits. Missingness flags and retriever indicators are not standardized. The released procedure records partition, design, and target hashes.
The numerical fit uses 2,572 eligible rows (557 positive, 2,015 negative), and
the disjoint Platt calibration uses 630 eligible rows (132 positive, 498
negative). The released text-free development bundle and accepted parameter
records permit numerically equivalent refitting of all five current heads across
the tested platforms without disclosing benchmark text or original sample
identifiers. Model parameters use a fixed `1e-10` absolute/relative tolerance;
design hashes, fit counts, iterations, and complete probe ranking remain exact
checks.

## Mistral reader-specific fitting

The Mistral extension compares only HGB_GBV_R, HGB_ONLY_R and GBV_ONLY_R. It retains the same frozen historical HGB estimator, paired verifier, Recovery target and downstream feature widths7/5/5. It acquires new reader-conditioned features and independently fits heads rather than transferring Qwen coefficients. There are2903 eligible fit rows/681 calibration rows with670/130 Recovery positives. The eight-candidate C{0.01,0.1,1,10} x none/balanced grid uses three explicit question-group folds and pooled eligible validation log loss. Selected C is10/1/0.1, all unweighted; C1 is descriptive only. The public companion reconstructs all84 development fits exactly after anonymous identity-only annotations, all18000 scores/actions and all20000 bootstrap draws. Mistral uses its own actual runtime lock. The same known6000-question evaluation cohort and one rank-5 repair are retained. These facts do not establish unseen-question holdout, unchanged-head transfer, algorithm novelty or matched total historical label budgets.
