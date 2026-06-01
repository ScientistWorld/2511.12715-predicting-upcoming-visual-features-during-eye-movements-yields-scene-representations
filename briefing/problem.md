# Problem Definition

The task is to learn scene-part structure from active visual experience. Inputs are sequences of local image glimpses sampled from natural scenes, starting at the image center and followed by eye-movement-like fixation locations. Each glimpse is represented by a pretrained vision backbone embedding. A method must predict the embedding of the next glimpse from the current glimpse sequence and, when allowed, the relative displacement vector to the next fixation.

Success is measured by whether predictions capture scene structure rather than merely copying inputs: predicted embeddings should be closer to other glimpses from the same scene than to glimpses from different scenes, closer to the actual next glimpse than to other same-scene glimpses when spatial transition information is available, and improve over successive glimpses when a method can use prior context.

## Research Question

Can a model learn useful scene representations from sequential local views alone, using the temporal and spatial regularities that arise during active visual exploration?

## Why It Matters

Natural scene understanding depends on relationships among parts, not just isolated object appearance. A reusable benchmark for active-vision prediction tests whether a method captures co-occurrence, spatial arrangement, and temporal integration without relying on labels for the evaluation target.

## Success Criteria

A successful method produces next-glimpse embeddings that score well on same-scene co-occurrence, displacement-specific next-location prediction, and improvement over a fixation sequence, while reporting model size so gains can be compared under a resource constraint.
