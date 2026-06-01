# Overview

This paper argues that predicting upcoming visual features during eye movements is a self-supervised route to scene representations aligned with human visual cortex. The implemented reproduction trains Glimpse Prediction Networks on COCO glimpse sequences and evaluates whether next-glimpse predictions learn co-occurrence, saccade-conditioned spatial specificity, and recurrent integration.

The environment includes a scaled, portable COCO benchmark, the GPN method, a nonrecurrent/no-saccade baseline, and method-agnostic scoring scripts.

## Paper

- **Paper ID:** 2511.12715
- **Title:** Predicting upcoming visual features during eye movements yields scene representations aligned with human visual cortex
- **Domain:** Computational neuroscience / self-supervised computer vision
- **TL;DR:** Active next-glimpse feature prediction can learn scene structure from fixation sequences and produce representations that match behavioral structure-learning claims.

## Key Results

- The reproduced GPN-RS variant improves over the no-recurrence/no-saccade control on next-glimpse cosine, spatial specificity, and temporal integration in the scaled COCO benchmark.
- The full 2 by 2 ablation grid is implemented: `gpn_b`, `gpn_s`, `gpn_r`, and `gpn_rs`.
- The current milestone is `core_claim_plus`; higher milestones would require adding NSD fMRI RSA or additional backbone comparisons.
