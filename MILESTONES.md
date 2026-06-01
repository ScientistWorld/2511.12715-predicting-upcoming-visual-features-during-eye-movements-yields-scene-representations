# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-01 22:22] - core_claim
- Packaged a scaled behavioral GPN reproduction on public COCO images with deterministic active-vision scanpaths and ResNet-50 glimpse embeddings.
- Final 36-epoch run shows GPN-RS outperforming the nonrecurrent/no-saccade control on next-glimpse prediction, spatial specificity, spatial gain over input, and temporal integration.
- Workspace validates with `python3 validate.py --compare`; `scoring/scores.json` contains the reproduced proposed and baseline results for `scaled_coco_behavior`.

### [2026-06-01 22:23] - core_claim
- Continuation audit restored confidence in the previous `core_claim`: method code implements GPN next-glimpse contrastive prediction, evaluation reads saved artifacts independently, and repository validation passes.
- Added first-class `gpn_r` and `gpn_s` variants to pursue the paper's full recurrence-by-saccade behavioral ablation before attempting to claim `core_claim_plus`.

### [2026-06-01 22:29] - core_claim_plus
- Job `62baae2a-342` trained the remaining `gpn_r` and `gpn_s` variants and evaluated the full recurrence-by-saccade behavioral grid.
- The scaled reproduction now shows recurrence improving next-glimpse prediction and integration, saccade access improving spatial specificity, and the recurrent+saccade model giving the best combined behavioral profile.
- `python3 validate.py --compare` passes with all four scored methods in `scaled_coco_behavior`.

## Stop Justification
- Completed at milestone `core_claim_plus`.
- Higher milestones require NSD fMRI RSA assets and/or additional backbone families beyond this scaled behavioral reproduction.
