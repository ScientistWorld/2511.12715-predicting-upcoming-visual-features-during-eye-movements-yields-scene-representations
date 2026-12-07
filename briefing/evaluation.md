# Evaluation Protocol

## Interface

Export a method as a TorchScript module (`torch.jit.save`) to
`checkpoints/submissions/<name>.pt`.

`forward(glimpses, saccades)` takes:
- `glimpses`: float32 `[B, T, 2048]`, the embeddings of glimpses 0..T-1 of B
  scanpaths;
- `saccades`: float32 `[B, T, 2]`, where saccade t is the displacement from
  fixation t to fixation t+1, in image-width units.

It returns the predicted embedding of the glimpse after the last one,
`[B, T, 2048]` (only position T-1 is used) or `[B, 2048]`.

The evaluator calls the module itself for T = 1..6, so a prediction can only
depend on what has been seen.
- Each call holds scanpaths from distinct scenes only.
- The module is reloaded from its file for every group of calls, so no state
  carries over between scanpaths of the same scene.
- It runs in eval mode, under `torch.no_grad()`, on GPU if available.

`scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` take no arguments.
They score every `.pt` file in `checkpoints/submissions/`:
- `evaluate_train.sh` scores the dev split (`data/downloads/gpn_v4/dev_features.npz`,
  384 COCO train2017 scenes × 4 scanpaths) and writes `scoring/scores_train.json`;
- `evaluate_test.sh` scores the hidden test (384 COCO test2017 scenes × 4
  scanpaths, kept in `eval/test/`) and writes `scoring/scores_test.json`.

`scripts/evaluate.sh` writes the dev scores to `scoring/scores.json`. Every
number is computed by the evaluator from the module's outputs.

## Failure

The run gets the worst value of every metric if the module:
- fails to load or raises;
- returns a wrong shape or non-finite values;
- has more than 40M parameter + buffer elements;
- has an archive larger than 160 MB.

The score file is deleted before each run, so a crash cannot leave old numbers.

## Metrics

Computed over all 6 prediction steps of every scanpath. The candidates are the
true next glimpses (targets) of all test scanpaths. Near-duplicates of the
target (cosine > 0.999, refixations) are excluded from the negatives.

| metric | definition | scored |
|---|---|---|
| `heldout_contrastive_margin` | cos(pred, target) − ½ (mean cos to the other targets of the same scanpath + mean cos to targets of all other scanpaths) | **1.0 (primary)** |
| `late_step_margin` | the same, steps 3-5 only | **0.5** |
| `within_scene_auc` | fraction of the scene's other glimpses ranked below the target (ties ½) | **0.5** |
| `scene_retrieval_auc` | fraction of other-scene glimpses ranked below the target | 0 |
| `late_step_scene_auc`, `late_step_within_auc` | the AUCs on steps 3-5 | 0 |
| `next_glimpse_mrr`, `next_glimpse_recall_at_10` | rank of the target among all candidates | 0 |
| `spatial_delta` | cos to target − mean cos to the scene's other glimpses | 0 |
| `cooccurrence_delta`, `other_scene_cosine` | step 0: mean cos to the scene's other glimpses − mean cos to other scenes' glimpses; mean cos to other scenes' glimpses | 0 |
| `*_gain_over_input` | the statistic minus its value for the "Input" condition (prediction = current glimpse) | 0 |
| `next_glimpse_cosine`, `integration_slope` | mean cos to target; its slope over steps | 0 |
| `param_count_M`, `model_size_MB` | measured model size (constraint) | 0 |

The rank sums, over scored metrics, the coefficient times the improvement over
the reference, divided by each metric's spread across ranked attempts. The
"Input" condition's statistics are stored in `_metadata.input_condition`.
Per-step and per-scene breakdowns are stored in `_diagnostics`.

## Reference (hidden test)

| | margin | late margin | within-scene AUC |
|---|---|---|---|
| reference model | 0.315 | 0.321 | 0.722 |
| simplest learned baseline | 0.206 | 0.204 | 0.473 |
| Input (copy current glimpse) | 0.161 | 0.157 | 0.453 |

Seed-to-seed spread of the reference recipe is about ±0.001 margin and ±0.002
AUC. The paired test noise (384 scenes) is about ±0.0012 margin.
