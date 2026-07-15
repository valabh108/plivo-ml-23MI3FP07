# End-of-Turn Search Run Log

All validation predictions below are out-of-fold predictions from five-fold `GroupKFold`, grouped by complete `turn_id`; no pause from a validation turn is used to fit that fold's model. Scores are from the supplied `score.py` at no more than 5% interrupted turns. The final full-fit predictions are listed separately and are not treated as evidence of generalization.

## Run 0 - Silence-only reference

- English: **1600 ms**, 0.0% interrupted, AUC 0.506; Hindi: **850 ms**, 5.0% interrupted, AUC 0.516.
- The same always-EOT policy behaves very differently because English has much longer within-turn pauses; this established the need for language-aware reporting and predictive speech features.
- Listening: not applicable to a discriminative model; the longest English `hold` pauses were queued for human review.

## Run 1 - Regularized logistic regression, all causal features

- English: **1215 ms**, 5.0% interrupted, AUC 0.681; Hindi: **826 ms**, 5.0% interrupted, AUC 0.725.
- Added standardized multi-window energy, pitch, spectral, voicing, and past-only context features; this beat the English baseline but captured too few nonlinear cue combinations.
- Listening: automated error triage showed errors at acoustically ambiguous early pauses; human perceptual notes are still required.

## Run 2 - Extra Trees

- English: **1108 ms**, 5.0% interrupted, AUC 0.733; Hindi: **820 ms**, 5.0% interrupted, AUC 0.807.
- Replaced the linear decision boundary with randomized trees using leaf regularization; ranking improved strongly, especially in Hindi.
- Listening: high-confidence false-cutoff candidates were added to `analysis/error_queue.csv`.

## Run 3 - Histogram gradient boosting

- English: **1081 ms**, 5.0% interrupted, AUC 0.697; Hindi: **753 ms**, 4.0% interrupted, AUC 0.815.
- Added shallow boosted interactions with minimum leaf size 12 and L2 regularization; lower AUC than Extra Trees in English still produced a better operational delay.
- Listening: errors clustered around long holds and endings whose final pitch/energy did not show a conventional boundary.

## Run 4 - Random forest

- English: **1049 ms**, 5.0% interrupted, AUC 0.716; Hindi: **731 ms**, 4.0% interrupted, AUC 0.800.
- Bagged trees were more conservative in the low-false-cutoff region and produced the best individual English score.
- Listening: `en__091` and `en__002` were prioritized because the model assigned high EOT scores to exceptionally long hold pauses.

## Run 5 - Three-model convex ensemble

- English: **1090 ms**, 5.0% interrupted, AUC 0.729; Hindi: **687 ms**, 5.0% interrupted, AUC 0.823.
- Blended 0.10 logistic, 0.60 Extra Trees, and 0.30 histogram boosting using the grouped out-of-fold operational metric weighted toward Hindi.
- Listening: the ensemble reduced Hindi misses, but English performance remained behind the random forest.

## Run 6 - Sigmoid-calibrated three-model ensemble

- English: **1073 ms**, 5.0% interrupted, AUC 0.729; Hindi: **709 ms**, 5.0% interrupted, AUC 0.823.
- Fitted a sigmoid only on out-of-fold scores; ranking stayed fixed, but the scorer's coarse 0.05 threshold grid made Hindi delay worse, so calibration was not retained for deployment.
- Listening: unchanged ranking meant the same perceptual error queue as Run 5.

## Run 7 - Final two-model ensemble

- English: **1056 ms**, 5.0% interrupted, AUC 0.710; Hindi: **665 ms**, 5.0% interrupted, AUC 0.818.
- Added the random forest to the convex search; the selected stable mixture is 0.60 histogram gradient boosting and 0.40 random forest.
- Listening: five English turns and four Hindi turns cause false cutoffs at their respective selected operating points; these are listed for focused human review.

## Run 8 - Sigmoid diagnostic on final ensemble

- English: **1073 ms**, 5.0% interrupted, AUC 0.710; Hindi: **750 ms**, 3.0% interrupted, AUC 0.818.
- The calibration map was again too compressed for the official threshold grid, confirming the raw convex probability average as the better deployment output.
- Listening: no new ranking errors were introduced because calibration is monotonic.

## Run 9 - Full-data fit, required provided-folder predictions

- English: **100 ms**, 4.0% interrupted, AUC 1.000; Hindi: **100 ms**, 1.0% interrupted, AUC 1.000.
- These are intentionally identified as training-set predictions required for the two provided folders; they are not validation results and must not be used to claim hidden-set performance.
- Listening: not used for model selection; grouped out-of-fold errors remain the honest review set.

## Run 10 - Nested model-selection audit

- Used five language-stratified, turn-grouped outer folds and four turn-grouped inner folds; the inner search compared full, acoustic-only, and compact feature views plus regularized HGB/RF recipes and fixed blends.
- Aggregated untouched outer-fold results were **1190 ms English / 750 ms Hindi** at 5%, with AUC 0.723 / 0.808; selected recipes varied across folds, while every outer fold selected the full feature view.
- A compact 0.75/0.25 blend won the final all-data inner search but no outer fold selected any compact recipe, so it was treated as an unstable selection and was not promoted.

## Run 11 - Repeated grouped-CV stability audit

- Froze six candidate recipes and evaluated each over five independently shuffled, language-stratified, turn-grouped five-fold partitions; the robust objective averages the 3%, 4%, and 5% safety budgets and weights Hindi 3:1.
- The deployed 0.60 HGB / 0.40 random-forest recipe ranked first: **922 ms mean**, 33 ms standard deviation, and 967 ms worst repeat; the nearest alternative scored 925 ms mean and 974 ms worst repeat.
- For the deployed recipe, repeated-CV mean delays at 5% were **1075 ms English / 791 ms Hindi**; these intentionally more conservative estimates accompany, rather than replace, the deterministic Run 7 OOF figures.

## Run 12 - Causality hardening and exact reproduction

- Replaced every waveform sample after an English pause boundary with seeded random noise; the decoded prefix and all **266 acoustic features remained exactly identical**.
- Inference now ignores the label field unless training explicitly requests it, and the prefix decoder asserts that it never crosses the requested frame boundary.
- `train_final.py` refit the frozen final recipe and reproduced both provided-folder prediction CSVs exactly; the deployed `model.pkl` was not overwritten and remains byte-identical to the pre-audit archive.

## Ablation summary

- Context-only boosting: 1435 ms English / 872 ms Hindi.
- Acoustic-only boosting: 1090 ms English / 709 ms Hindi.
- All-feature boosting: 1081 ms English / 753 ms Hindi.
- Individual energy, pitch, or spectral groups were weaker than the complete acoustic representation, supporting the hypothesis that EOT is signalled by interacting, redundant cues rather than one universal contour.

## Human listening checklist

Perceptual observations must be completed by the human participant rather than invented by the coding agent. Start with `en__091` at 0.6 s, `en__002` at 16.1 s and 22.3 s, `en__030` at 5.3/8.0/10.4 s, and the Hindi false-cutoff rows in `analysis/error_queue.csv`; record whether each sounds syntactically complete, lengthened, rising/falling, hesitant, noisy, or breathy.
