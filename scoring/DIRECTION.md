# Research Direction

## Research Problem

This benchmark studies self-supervised scene representation learning from active visual glimpse sequences. The goal is to predict upcoming visual features during fixation sequences and test whether those predictions capture scene co-occurrence, spatial arrangement, and temporal integration.

## Core Contribution Scope

Future work should stay within the GPN-style next-glimpse prediction family: sequential glimpse embeddings, optional saccade conditioning, recurrent or memory-based integration, and contrastive or representation-prediction objectives over future glimpses.

## In Bounds

Valid improvements include better recurrent/state mechanisms, better use of saccade vectors, improved contrastive objectives, regularization or curriculum changes, and scanpath substitutes that preserve the active-vision problem. Alternative backbones or model sizes may be explored only when documented and evaluated under the same artifact format.

## Out of Bounds

Do not replace the task with supervised object classification, captioning, full-image recognition, or a generic model that ignores sequential glimpse prediction. Do not use external labels or test-scene information to make prediction easier. Do not modify `eval/` to favor a particular method.
