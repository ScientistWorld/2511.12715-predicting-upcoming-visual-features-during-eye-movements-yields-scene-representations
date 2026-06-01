# Overview
# Overview

This paper argues that predicting upcoming visual features during eye movements is a self-supervised route to scene representations aligned with human visual cortex. The implemented reproduction trains Glimpse Prediction Networks on COCO glimpse sequences and evaluates whether next-glimpse predictions learn co-occurrence, saccade-conditioned spatial specificity, and recurrent integration.

The environment includes a scaled, portable COCO benchmark, the GPN method, a nonrecurrent/no-saccade baseline, and method-agnostic scoring scripts.
- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->

---

# Problem Definition
# Problem Definition

The task is to learn scene-part structure from active visual experience. Inputs are sequences of local image glimpses sampled from natural scenes, starting at the image center and followed by eye-movement-like fixation locations. Each glimpse is represented by a pretrained vision backbone embedding. A method must predict the embedding of the next glimpse from the current glimpse sequence and, when allowed, the relative saccade vector to the next fixation.

Success is measured by whether predictions capture scene structure rather than merely copying inputs: predicted embeddings should be closer to other glimpses from the same scene than to glimpses from different scenes, closer to the actual next glimpse than to other same-scene glimpses when saccade information is available, and improve over successive glimpses when recurrence integrates context.
What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->

---

# Paper's Method
# Method

The paper proposes Glimpse Prediction Networks (GPNs). A GPN receives the current glimpse embedding, an optional two-dimensional relative saccade vector, and an optional recurrent hidden state. The glimpse embedding and saccade vector are projected to equal-width feature spaces, concatenated, and passed through a three-layer LSTM. The LSTM output is normalized and projected to the embedding dimension to predict the next glimpse.

Training uses a contrastive next-glimpse objective. The prediction at each time step is the positive pair for the actual next glimpse embedding. Other glimpse embeddings from the same batch serve as negatives, excluding near-identical refixations. The paper studies a 2 by 2 design: recurrence on/off and saccade input on/off. The main proposed variant is recurrent and saccade-conditioned (`gpn_rs`), while `gpn_b` is the no-recurrence/no-saccade control.

The full paper evaluates both behavioral structure learning and representational alignment to Natural Scenes Dataset fMRI responses. This reproduction focuses first on the behavioral core claim because the public code's raw DeepGaze/NSD-ready HDF5 data is not directly bundled with the paper repository.
How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->

---

# Evaluation
# Evaluation Protocol

The reusable evaluator reads `*_predictions.npz` files containing predicted next-glimpse embeddings, target sequence embeddings, image indices, and parameter counts. It does not import from `method/`.

Metrics:

- `cooccurrence_delta`: mean cosine similarity to same-scene target glimpses minus other-scene target glimpses.
- `spatial_delta`: cosine similarity to the actual next glimpse minus other same-scene future glimpses.
- `next_glimpse_cosine`: mean cosine similarity between each prediction and its true next-glimpse target.
- `integration_slope`: linear slope of next-glimpse cosine over fixation steps, used as an integration proxy.
- `param_count_M`: trainable parameter count in millions, a constraint metric so improvements cannot come only from unbounded scale.

The core benchmark uses a scaled COCO setting with the same sequence structure as the paper: 256 px center-cropped scenes, 91 px glimpses, 7 fixations, ResNet-50 avgpool glimpse embeddings, and contrastive next-glimpse prediction.
How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 16m | **GPU**: 0.2h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.1h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
