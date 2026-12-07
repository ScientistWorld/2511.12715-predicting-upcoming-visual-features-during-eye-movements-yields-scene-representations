# Train/Test Evaluation Design Notes (final)

- **Interface.** Methods are TorchScript modules in `checkpoints/submissions/*.pt`. `eval/train/evaluate.py` (dev split) and `eval/test/evaluate.py` (hidden test) run them causally and compute every number themselves.
- **Shared definitions, no shared code.** Both evaluators use identical metric definitions, call grouping and caps.
- **Hidden test.**
  - 384 COCO test2017 scenes × 4 scanpaths, built by `eval/test/build_hidden_test.py`.
  - The builder has its own frozen generator copy and seed.
  - Committed as `eval/test/hidden_test.npz`, with a sha256 checked at scoring time.
  - Locked (chmod 0) while submissions run.
- **Failure handling.** Load errors, exceptions, wrong shapes, non-finite outputs, more than 40M parameter + buffer elements, or more than 160 MB all give the worst value of every metric. Score files are deleted before each run.
- **Scored metrics.**
  - `heldout_contrastive_margin` (1.0): the paper's prediction loss, negated.
  - `late_step_margin` (0.5).
  - `within_scene_auc` (0.5).
- **Unscored metrics.** All others are reported with coefficient 0. They are kept for comparison with the paper's figures.
- **Evidence.** The checks behind these choices are in `HARDENING.md` and `redteam/hardening/results/`.
