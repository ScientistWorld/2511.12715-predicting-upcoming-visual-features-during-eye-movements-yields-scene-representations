# Problem Definition
# Problem Definition

The task is to learn scene-part structure from active visual experience. Inputs are sequences of local image glimpses sampled from natural scenes, starting at the image center and followed by eye-movement-like fixation locations. Each glimpse is represented by a pretrained vision backbone embedding. A method must predict the embedding of the next glimpse from the current glimpse sequence and, when allowed, the relative saccade vector to the next fixation.

Success is measured by whether predictions capture scene structure rather than merely copying inputs: predicted embeddings should be closer to other glimpses from the same scene than to glimpses from different scenes, closer to the actual next glimpse than to other same-scene glimpses when saccade information is available, and improve over successive glimpses when recurrence integrates context.
What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
