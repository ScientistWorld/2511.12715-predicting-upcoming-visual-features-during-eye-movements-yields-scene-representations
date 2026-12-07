# Scientist Constraints

## Fixed Problem Setup

- **Data.** Train only on the agent-visible glimpse data built by
  `python3 -m data.gpn_sequences`, stored in `data/downloads/gpn_v4/`:
  - `train`: 16,384 COCO train2017 scenes × 10 scanpaths;
  - `val`: 512 scenes × 10 scanpaths, for model selection;
  - `dev`: 384 scenes × 4 scanpaths, scored by `scripts/evaluate_train.sh`.
  Every scanpath has 7 fixations starting at the image centre. Each 91 px glimpse
  is embedded with the ImageNet ResNet-50 (avgpool, 2048-D). Saccade vectors are
  in units of image width.
- **No extra data.** Do not add more scenes, other datasets, other scanpaths or
  labels to training. Only the eye-movement signal and the glimpse embeddings
  may be used. Scaling the training set is resource scaling, not a methodological
  contribution: the reference recipe on twice the scenes already gains +0.02
  margin.
- **Hidden test is off-limits.** Never read, train on, or tune against
  `eval/test/` (hidden scenes and their features) or `scoring/scores_test.json`.
- **Backbone.** Keep the provided glimpse embeddings as the input
  representation, and keep the backbone frozen.

## Evaluation Protocol

- Export every method as a TorchScript module (`torch.jit.save`) to
  `checkpoints/submissions/<name>.pt`.
- Its `forward(glimpses [B,T,2048], saccades [B,T,2])` must return the predicted
  next-glimpse embedding, as `[B,T,2048]` or `[B,2048]` for the last position.
- The evaluators run the module themselves, one prefix at a time. They score
  every `.pt` file in that directory.
- Do not modify `eval/`, and do not write score files yourself.

## Resource Constraints

- At most 40M parameter and buffer elements (the paper's architecture has 27.3M)
  and at most 160 MB per exported archive.
- Both are measured by the evaluator. Above either cap the run gets the worst
  value of every metric.
- Ensembles count against the cap as a whole.

## Compliance Checklist

- [ ] Trained only on `train` (selected on `val`, checked on `dev`) from `data/downloads/gpn_v4`.
- [ ] No use of `eval/test/` contents or hidden-test scores.
- [ ] Exported as TorchScript within the 40M-element / 160 MB caps.
- [ ] Predictions depend only on the glimpses and saccades given to `forward`.
