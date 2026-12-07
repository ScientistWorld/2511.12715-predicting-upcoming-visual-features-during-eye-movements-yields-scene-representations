# Experiments

## scaled_coco_behavior

Establishes whether a model that only ever sees a sequence of local views of a
natural scene, gathered along human-like eye movements, has learned how scene
parts relate to one another: which parts co-occur, where they sit relative to
each other, and how evidence from several views adds up.

Each held-out scene is explored by scanpaths of 7 fixations that start at the
image centre. After each glimpse the method is told where the eyes move next and
must predict the visual embedding of the glimpse that will appear there. The
hidden test uses 384 COCO test2017 scenes (4 scanpaths each) that appear in no
agent-visible split. The evaluator runs the exported model itself, one glimpse
at a time, so a prediction can only use what has been seen so far.

Scored quantities:

- **`heldout_contrastive_margin`** (primary). How much closer the prediction is
  to the true next glimpse than, on average, to the scanpath's other glimpses
  and to glimpses of other scenes. This is the paper's own held-out prediction
  criterion. A good prediction must be specific to the scene and to the upcoming
  location, not just close to whatever is common to all glimpses.
- **`late_step_margin`**. The same criterion for the last three predictions of
  each scanpath. It rewards methods that use the glimpses seen so far.
- **`within_scene_auc`**. Among the glimpses of the same scene, how highly the
  prediction ranks the one at the location the eyes actually move to. It rewards
  knowledge of spatial arrangement, not just of scene content.

Reported but not scored: other-scene retrieval (saturated), next-glimpse rank,
raw cosines, the paper's co-occurrence and spatial statistics, their gains over
the "Input" condition (predicting the current glimpse), and model size.

Constraint: the exported model may hold at most 40M parameter and buffer
elements and 160 MB. A model above either cap, or one that fails, returns
non-finite values or the wrong shape, gets the worst value of every metric.

Reference behaviour (hidden test): the full model is 0.31 margin / 0.72
within-scene AUC. Models without the eye-movement signal or without memory of
earlier glimpses score lower (0.21-0.26 / 0.47-0.66). Predicting the current
glimpse scores 0.16 / 0.45. None of these is near the bounds (margin up to 2,
AUC up to 1).
