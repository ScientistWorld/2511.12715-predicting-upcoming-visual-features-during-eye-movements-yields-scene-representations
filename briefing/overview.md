# Overview

The paper argues that predicting the visual features of the next fixation during
eye movements is a self-supervised route to scene representations aligned with
human visual cortex.

This environment reproduces the paper's behavioural results:
- Glimpse Prediction Networks (GPNs) with the paper's architecture and training
  procedure, trained on COCO glimpse sequences;
- the paper's 2×2 recurrence × saccade ablation;
- a hidden test on held-out COCO test2017 scenes, where the evaluator runs each
  exported model causally.

## Paper

- **Paper ID:** 2511.12715
- **Title:** Predicting upcoming visual features during eye movements yields scene representations aligned with human visual cortex
- **Domain:** Computational neuroscience / self-supervised computer vision
- **TL;DR:** Recurrent networks trained to predict the next glimpse's embedding
  along human-like scanpaths learn the co-occurrence and spatial arrangement of
  scene parts and integrate across glimpses.

## Key Results (hidden test, 384 held-out scenes)

Held-out contrastive margin (the negative of the paper's prediction loss):

| variant | here | paper, Fig. S2B, same backbone |
|---|---|---|
| GPN-RS | 0.315 | ≈0.315 |
| GPN-S | 0.264 | ≈0.28 |
| GPN-R | 0.250 | ≈0.245 |
| GPN-B | 0.206 | ≈0.235 |
| Input (copy the glimpse) | 0.161 | ≈0.152 |

- **Saccades give spatial specificity.** Within-scene AUC is 0.72 for RS vs 0.51
  for R, and 0.66 for S vs 0.47 for B.
- **Recurrence integrates across glimpses.** RS's margin rises from step 0 to
  step 5; S's does not.
- All four GPNs orthogonalise other scenes (other-scene cosine ≈ 0, vs 0.19 for
  Input).
- Every effect is ≥ 20× the seed spread (±0.001).
- Milestone: `core_claim_plus`. The NSD fMRI RSA analysis is not reproduced.
