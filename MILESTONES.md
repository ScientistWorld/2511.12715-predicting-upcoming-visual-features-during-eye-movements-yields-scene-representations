# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-01 17:45] - method_runs
- First GPU smoke job ran GPN-RS and GPN-B end to end on scaled COCO glimpse features.
- The method produced prediction artifacts and scores through the method-agnostic evaluator.

### [2026-06-01 18:16] - core_claim
- Longer scaled COCO run showed GPN-RS improving over GPN-B on next-glimpse prediction, spatial specificity, and temporal integration diagnostics.
- The implementation preserves the paper's GPN computation: next-glimpse feature prediction from current glimpse features, optional saccade vectors, recurrent state, and contrastive negatives.

### [2026-06-01 18:25] - core_claim_plus
- Completed the full 2x2 recurrence-by-saccade ablation grid: GPN-B, GPN-S, GPN-R, and GPN-RS.
- Results support the paper's behavioral mechanism on an additional ablation axis: recurrence improves prediction/integration, and saccade access improves spatial specificity.

## Stop Justification
- Completed at milestone `core_claim_plus`; higher milestones would require gated/large NSD brain RSA data or additional paper backbones.
