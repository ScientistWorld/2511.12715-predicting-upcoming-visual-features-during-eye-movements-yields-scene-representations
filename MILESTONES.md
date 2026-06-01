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

### [2026-06-01 22:35] - core_claim
- Continuation audit reset the milestone to `core_claim` and found that non-recurrent controls used a generic feed-forward stack rather than the paper's LSTM-equivalent no-temporal-state control.
- Patched the non-recurrent control to run an LSTM independently at each time step and scheduled a fresh full ablation run in `checkpoints/gpn_repro_v6_lstmcontrol`.

### [2026-06-01 22:42] - core_claim_plus
- Job `fe1cc000-02a` completed the fresh fixed-control ablation run for GPN-B, GPN-S, GPN-R, and GPN-RS.
- The corrected all-LSTM ablation restores `core_claim_plus`: recurrent variants improve next-glimpse prediction and integration, saccade-conditioned variants improve spatial specificity, and GPN-RS remains the best combined variant on prediction, spatial specificity, and temporal integration diagnostics.

## Stop Justification
- Reached `core_claim_plus` after rerunning the full scaled behavioral ablation with the corrected non-recurrent LSTM control. Higher milestones would require adding NSD brain RSA or additional paper backbones beyond the current budgeted public-data reproduction.
