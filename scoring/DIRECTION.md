# Research Direction

## Research Problem

Self-supervised scene representation learning from active vision: predict the
visual features of the upcoming glimpse along an eye-movement scanpath, given
the glimpses seen so far and the next saccade. Good predictions must capture:

- which scene parts co-occur;
- where they sit relative to one another;
- how evidence accumulates over a sequence of fixations.

## Core Contribution Scope

Better next-glimpse prediction from the same glimpse sequences and saccade
signals, under the same model-size budget.

## In Bounds

- Sequence-state mechanisms and how saccade vectors are used, for example
  keeping track of where earlier glimpses were.
- Prediction heads, objectives and negatives for future-representation
  prediction, plus regularisation, schedules and curricula.
- Any architecture or ensemble that fits the 40M-element / 160 MB cap and runs
  causally through the TorchScript interface.

## Out of Bounds

- More or different training data (scenes, scanpaths, datasets, labels, captions).
- A different or fine-tuned backbone.
- Anything derived from `eval/test/`.
- Changes to `eval/`.
- Replacing the task with supervised classification or captioning.
