# Evaluation Targets

All targets are on experiment `scaled_coco_behavior`. They are measured on the
hidden test (`scripts/evaluate_test.sh`, written to `scoring/scores_test.json`)
and, with identical definitions, on the agent-visible dev split
(`scripts/evaluate_train.sh`, `scoring/scores_train.json`).

## Primary

Maximize `heldout_contrastive_margin` (coefficient 1.0): the paper's held-out
next-glimpse prediction criterion. Reference GPN-RS: 0.315 (paper, Fig. S2B,
same backbone: about 0.315).

## Secondary Benefits

- `late_step_margin` (coefficient 0.5): the same criterion on prediction steps
  3-5 (integration across glimpses). Reference 0.321.
- `within_scene_auc` (coefficient 0.5): saccade-specific spatial retrieval of the
  true next glimpse among the scene's other glimpses. Reference 0.722.

## Constraints

- The method is exported as a TorchScript module with at most 40M parameter and
  buffer elements and 160 MB, both measured by the evaluator. Above either cap
  the run fails: worst value on every metric. `param_count_M` and
  `model_size_MB` are reported.
- Predictions are produced causally by the evaluator. The model receives only
  the glimpses seen so far and the saccade vectors up to the upcoming one.
- Training data are fixed: see `CONSTRAINTS.md`.

## Reported (coefficient 0)

`scene_retrieval_auc`, `late_step_scene_auc`, `late_step_within_auc`,
`next_glimpse_mrr`, `next_glimpse_recall_at_10`, `spatial_delta`,
`spatial_gain_over_input`, `cooccurrence_delta`, `cooccurrence_gain_over_input`,
`other_scene_cosine`, `next_glimpse_cosine`, `next_glimpse_gain_over_input`,
`integration_slope`. They are kept for comparison with the paper's figures.
They are not scored because they are saturated or can be raised by copying or
blending the input.

## Ablation targets (paper's 2x2 design, hidden test)

| variant | margin | late margin | within-scene AUC |
|---|---|---|---|
| GPN-RS (recurrence + saccades) | 0.315 | 0.321 | 0.722 |
| GPN-S (saccades only) | 0.264 | 0.261 | 0.660 |
| GPN-R (recurrence only) | 0.250 | 0.251 | 0.508 |
| GPN-B (neither) | 0.206 | 0.204 | 0.473 |
| Input (copy current glimpse) | 0.161 | 0.157 | 0.453 |
