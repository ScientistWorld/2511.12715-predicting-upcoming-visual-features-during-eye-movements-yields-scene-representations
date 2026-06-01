# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 22:22] - core_claim
- Packaged a scaled behavioral GPN reproduction on public COCO images with deterministic active-vision scanpaths and ResNet-50 glimpse embeddings.
- Final 36-epoch run shows GPN-RS outperforming the nonrecurrent/no-saccade control on next-glimpse prediction, spatial specificity, spatial gain over input, and temporal integration.
- Workspace validates with `python3 validate.py --compare`; `scoring/scores.json` contains the reproduced proposed and baseline results for `scaled_coco_behavior`.

## Stop Justification
- Completed at milestone `core_claim`.
- Higher milestones would require large/gated NSD brain RSA assets or broader paper ablations/backbones; the reusable scaled behavioral gym is complete and supports the central active-vision prediction claim.
