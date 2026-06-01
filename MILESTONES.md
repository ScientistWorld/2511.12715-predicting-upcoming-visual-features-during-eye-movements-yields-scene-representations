# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-01 21:29] - none
- Read the paper and official code release.
- Implemented a scaled GPN reproduction pipeline preserving the paper's GPN architecture, contrastive next-glimpse objective, COCO glimpse-sequence setup, and recurrent/saccade ablation.
- Prepared scripts and scoring for a first submitted GPU smoke job; no method run has completed yet.

### [2026-06-01 21:43] - none
- First GPU smoke job failed before method execution because `python` was not available in the CUDA container.
- Patched scripts to call `python3` and added a `python` symlink in the container definition.

### [2026-06-01 22:18] - method_runs
- GPU job `3da8325b-669` completed successfully.
- Extracted scaled COCO glimpse features, trained GPN-RS and GPN-B for two smoke epochs, wrote prediction artifacts, and generated `scoring/scores.json`.
- The smoke run showed the full algorithm executes end-to-end, but the behavioral metrics do not yet support the paper's core claim.

### [2026-06-01 22:36] - method_runs
- GPU job `14517db6-552` completed a 12-epoch v2 run with hidden size 512.
- GPN-RS validation loss and next-glimpse cosine improved steadily and exceeded GPN-B on next-glimpse cosine.
- Core claim is still not met: co-occurrence remains below the identity-input diagnostic and spatial specificity is weak, so the next run regenerates less-overlapping scanpaths and trains longer.

### [2026-06-01 22:51] - core_claim
- GPU job `29899ab6-182` completed a 24-epoch v3 run on less-overlapping scanpaths and a larger scaled COCO split.
- GPN-RS reproduced the scaled behavioral core: higher next-glimpse prediction than GPN-B, positive spatial specificity where GPN-B remains negative, positive spatial gain over input, and positive integration slope.
- Limitation: raw co-occurrence is positive and near the paper scale, but remains below the identity-input diagnostic on this scaled crop-embedding setup.

### [2026-06-01 23:05] - core_claim
- GPU job `eeb66b22-bc5` completed a 36-epoch same-data v4 run.
- Final GPN-RS scores strengthened over v3: next-glimpse cosine 0.4031, co-occurrence delta 0.3543, spatial delta 0.00795, spatial gain over input 0.0930, and integration slope 0.00554.
- Stopping at `core_claim`: the scaled behavioral claim is reproduced, while NSD brain RSA and additional paper ablations are not included.

## Stop Justification
- Final packaged result reaches `core_claim`; higher milestones would require additional data modalities and paper experiments beyond the completed scaled behavioral reproduction.
