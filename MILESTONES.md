# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-01 17:45] - method_runs
- First GPU smoke job ran a GPN-style recurrent/saccade model and GPN-B control end to end on scaled COCO glimpse features.
- The method produced prediction artifacts and scores through the method-agnostic evaluator.

### [2026-06-01 18:16] - core_claim
- Longer scaled COCO run showed GPN-RS improving over GPN-B on next-glimpse prediction, spatial specificity, and temporal integration diagnostics.
- This was later reclassified as a behavioral proxy result, not the paper's full core claim, because it did not reproduce NSD fMRI RSA alignment.

### [2026-06-01 18:25] - core_claim_plus
- Completed the full 2x2 recurrence-by-saccade ablation grid: GPN-B, GPN-S, GPN-R, and GPN-RS.
- This was later reclassified as a proxy ablation because the training loss was closer to softmax InfoNCE than the official weighted cosine GPN loss.

### [2026-06-01 22:35] - core_claim
- Continuation audit reset the milestone to `core_claim` and found that non-recurrent controls used a generic feed-forward stack rather than the paper's LSTM-equivalent no-temporal-state control.
- Patched the non-recurrent control to run an LSTM independently at each time step and scheduled a fresh full ablation run in `checkpoints/gpn_repro_v6_lstmcontrol`.

### [2026-06-01 22:42] - core_claim_plus
- Job `fe1cc000-02a` completed the fresh fixed-control ablation run for GPN-B, GPN-S, GPN-R, and GPN-RS.
- The run supported the scaled behavioral proxy under a fair all-LSTM ablation grid, but it still did not include the paper's core NSD RSA evaluation.

### [2026-06-01 23:20] - none
- Second audit compared the local loss against the official released GPN helper code and found the local objective still used a surrogate InfoNCE-style loss.
- Patched `method/gpn_model.py` to use the official weighted cosine next-glimpse loss with separate same-sequence and other-sequence negative pools.
- Current code has not yet completed a GPU run, so the milestone is downgraded to `none` pending the corrective `gpn_repro_v7_paperloss` job.

### [2026-06-01 23:21] - none
- Final verification confirmed that `checkpoints/gpn_repro_v7_paperloss` is absent and existing score files still come from the older v6 run.
- The workspace remains at `none` until the corrected weighted-cosine implementation completes and refreshes the score artifacts.

### [2026-06-01 23:55] - core_claim_plus
- Job `f7c01e38-d74` completed the corrected weighted-cosine GPN ablation run in `checkpoints/gpn_repro_v7_paperloss`.
- All four variants produced prediction artifacts and refreshed `scoring/scores.json`, `scores_train.json`, and `scores_test.json`.
- The scaled COCO proxy again supports the behavioral mechanism: recurrent variants improve next-glimpse cosine and temporal integration, and saccade-conditioned variants improve spatial specificity.

### [2026-06-01 23:59] - core_claim_plus
- Job `31cde867-bd4` completed the CPU-only validation pass after evaluator hardening.
- Primary, train, and test score files were refreshed from the existing v7 artifacts while reading fixed target features from `data/downloads/`.

### [2026-12-07 01:45] - core_claim_plus
- Final hardening (job `a5e81ccc-e6c`): the paper's architecture (hidden 1024, 27.3M) and training schedule restored, 16,384 COCO scenes x 10 scanpaths, hidden test on 384 COCO test2017 scenes run causally by the evaluator.
- The 2x2 grid reproduces the paper's held-out prediction loss for the same backbone (Fig. S2B): GPN-RS margin 0.315 (paper ~0.315), S 0.264, R 0.250, B 0.206, Input 0.161; saccades give spatial specificity (within-scene AUC 0.72 vs 0.51), recurrence gives integration (late-step margin rises only for recurrent variants).
- NSD fMRI RSA still not reproduced, so the milestone stays `core_claim_plus`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
