# Research Direction

## Research Problem

This benchmark studies self-supervised scene representation learning from active visual glimpse sequences. The goal is to predict upcoming visual features during fixation sequences and test whether those predictions capture scene co-occurrence, spatial arrangement, and temporal integration.

## Core Contribution Scope

Future work should stay within the active-vision future-glimpse prediction family: sequential glimpse embeddings, optional spatial transition inputs, context integration across the sequence, and objectives that predict future visual representations.

## In Bounds

Valid improvements include better sequence-state mechanisms, better use of spatial transition vectors, improved future-representation objectives, regularization or curriculum changes, and scanpath substitutes that preserve the active-vision problem. Alternative backbones or model sizes may be explored only when documented and evaluated under the same artifact format.

## Out of Bounds

Do not replace the task with supervised object classification, captioning, full-image recognition, or a generic model that ignores sequential glimpse prediction. Do not use external labels or test-scene information to make prediction easier. Do not modify `eval/` to favor a particular method.
