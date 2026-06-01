# Train/Test Evaluation Design Notes

## Checks performed

- Read the current `eval/train/` and `eval/test/` evaluators side by side.
- Checked that `scripts/evaluate_test.sh` calls `eval/test/` and writes `scoring/scores_test.json`.
- Checked that `scripts/evaluate_train.sh` calls `eval/train/` and writes `scoring/scores_train.json`.
- Grepped for train/test cross-imports and paper-agreement metric names.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs are present.
- Ran `bash -n` on both train/test evaluation scripts.

## Changes made

- Fixed an artifact-forging shortcut: train/test evaluators now load target `features` and `image_index` from the canonical evaluation feature file instead of trusting those arrays from method-produced `*_predictions.npz` files.
- Kept the method interface artifact-based and lightweight: method artifacts still provide `predictions` and `param_count`, and the evaluators do not import from `method/`.
- Added shape and finite-value validation for `predictions`, plus required `param_count` checks, so malformed artifacts fail before producing misleading scores.
- Added the target feature path to train/test score metadata to make the evaluated target set auditable.
- Added required `description` fields for every nonzero metric in `scoring/reference.json`.

## Remaining runtime concerns for the next iteration

- The evaluator still assumes the default canonical target file exists at `data/downloads/gpn_small_v3/test_features.npz`; the runner should verify `scripts/download.sh` reliably recreates it on a fresh node.
- The split is a deterministic grouped half split over the same target feature file. This is useful for catching narrow data overfit, but it does not hide target features from an intentionally oracle-like method that directly copies next-glimpse embeddings from the evaluation data. A stronger future design would have the test runner generate predictions from inputs that exclude the held-out target glimpse or use a hidden target file unavailable during method development.
- Metrics triangulate co-occurrence, spatial specificity, next-glimpse cosine, gains over input, integration slope, and parameter count. The runner should watch for saturation, especially if a method reports near-perfect next-glimpse cosine or spatial metrics.
- Because test matches methods listed in `scores_train.json` when available, runner order should be train first, test second.
