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

---

# Problem Definition

The task is to learn scene structure from active visual experience.

**Inputs.**
- A natural scene, 256 × 256 px, is explored by a scanpath of 7 fixations.
  Every scanpath starts at the image centre; later fixations follow a
  centre-biased, saliency-driven eye-movement model.
- Each fixation reveals a 91 px glimpse, represented by a frozen pretrained
  vision backbone embedding (ImageNet ResNet-50 avgpool, 2048-D).
- After each glimpse, the method also receives the saccade vector to the next
  fixation (displacement, in units of image width).

**Task.** After glimpse t, predict the embedding of glimpse t+1. The prediction
may use only glimpses 0..t and the saccades so far, including the upcoming one.

**What a good prediction does.** It should reflect the scene's structure rather
than the current glimpse. It should:
- be specific to the scene, ignoring what all glimpses have in common;
- point to the content at the location the eyes are about to land on, rather
  than elsewhere in the same scene;
- improve as more of the scene has been seen.

## Research Question

Can a model learn the co-occurrence, spatial arrangement and integration of
scene parts from sequential local views alone, using the temporal and
sensorimotor regularities of active vision, without labels?

## Why It Matters

Scene understanding depends on relations among parts, not only on isolated
object appearance. In the paper, representations learned this way align with
human visual cortex responses to natural scenes better than label- or
caption-trained controls. This benchmark measures the behavioural side of that
claim: does the predictor know what goes with what, and where?

## Success Criteria

On held-out scenes, success means three things:
- a high contrastive prediction margin: the prediction is closer to the true
  next glimpse than to other glimpses of the scanpath and of other scenes;
- a high margin late in the scanpath;
- correct spatial retrieval of the next glimpse among the scene's other glimpses.

All of this within a fixed model-size budget and on fixed training data.

---

# Method

The paper proposes Glimpse Prediction Networks (GPNs), implemented in
`method/gpn_model.py` and trained by `method/train_gpn.py`.

## Architecture

The paper's architecture, 27.3M parameters:
1. Glimpse embedding → dropout → Linear(2048→512) → LayerNorm → ReLU.
2. Saccade vector → Linear(2→512) → LayerNorm → ReLU.
3. Concatenate the two → 3-layer LSTM (hidden 1024) → LayerNorm.
4. Linear(1024→341) → LayerNorm → ReLU → Linear(341→2048) → LayerNorm
   = predicted next-glimpse embedding.

## The 2×2 design

| variant | recurrence | saccade input |
|---|---|---|
| `gpn_rs` (proposed) | yes | yes |
| `gpn_r` | yes | zeroed |
| `gpn_s` | no | yes |
| `gpn_b` (baseline) | no | zeroed |

"No recurrence" runs the same LSTM on every glimpse from a zero state.

## Objective

The contrastive next-glimpse loss:
- maximise the cosine to the true next-glimpse embedding;
- minimise the mean cosine to the other glimpses of the same sequence and the
  mean cosine to glimpses of the other sequences in the batch;
- weight the two negative terms equally;
- drop negatives with cosine > 0.999 to the positive (refixations).

## Training (paper settings)

- Adam at 1e-4, batch 256 sequences.
- Reduce the learning rate ×0.1 on a plateau of the training loss, until 1e-8.
- Stop early if the validation loss rises more than 1% above its minimum.
- Keep the best-validation checkpoint; epoch cap 80.
- Dropout per variant (Table S5, RN50-ILSVRC): B (0.1, 0.1), S (0.1, 0.1),
  R (0.25, 0.25), RS (0.1, 0.1).

The trained model is exported with TorchScript to
`checkpoints/submissions/<variant>.pt`.

## Data

- 16,384 COCO train2017 scenes × 10 scanpaths × 7 fixations.
- 91 px glimpses embedded with the ImageNet ResNet-50 (avgpool). The paper's
  RN50-ILSVRC variant; its main backbone is SimCLR.
- Scanpaths come from a centre-biased local-saliency model with inhibition of
  return, a portable stand-in for DeepGaze3.

The paper's headline NSD fMRI RSA analysis is not reproduced. This gym measures
the paper's behavioural claims: co-occurrence, saccade-conditioned spatial
arrangement, and integration across glimpses.

---

# Evaluation Protocol

## Interface

Export a method as a TorchScript module (`torch.jit.save`) to
`checkpoints/submissions/<name>.pt`.

`forward(glimpses, saccades)` takes:
- `glimpses`: float32 `[B, T, 2048]`, the embeddings of glimpses 0..T-1 of B
  scanpaths;
- `saccades`: float32 `[B, T, 2]`, where saccade t is the displacement from
  fixation t to fixation t+1, in image-width units.

It returns the predicted embedding of the glimpse after the last one,
`[B, T, 2048]` (only position T-1 is used) or `[B, 2048]`.

The evaluator calls the module itself for T = 1..6, so a prediction can only
depend on what has been seen.
- Each call holds scanpaths from distinct scenes only.
- The module is reloaded from its file for every group of calls, so no state
  carries over between scanpaths of the same scene.
- It runs in eval mode, under `torch.no_grad()`, on GPU if available.

`scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` take no arguments.
They score every `.pt` file in `checkpoints/submissions/`:
- `evaluate_train.sh` scores the dev split (`data/downloads/gpn_v4/dev_features.npz`,
  384 COCO train2017 scenes × 4 scanpaths) and writes `scoring/scores_train.json`;
- `evaluate_test.sh` scores the hidden test (384 COCO test2017 scenes × 4
  scanpaths, kept in `eval/test/`) and writes `scoring/scores_test.json`.

`scripts/evaluate.sh` writes the dev scores to `scoring/scores.json`. Every
number is computed by the evaluator from the module's outputs.

## Failure

The run gets the worst value of every metric if the module:
- fails to load or raises;
- returns a wrong shape or non-finite values;
- has more than 40M parameter + buffer elements;
- has an archive larger than 160 MB.

The score file is deleted before each run, so a crash cannot leave old numbers.

## Metrics

Computed over all 6 prediction steps of every scanpath. The candidates are the
true next glimpses (targets) of all test scanpaths. Near-duplicates of the
target (cosine > 0.999, refixations) are excluded from the negatives.

| metric | definition | scored |
|---|---|---|
| `heldout_contrastive_margin` | cos(pred, target) − ½ (mean cos to the other targets of the same scanpath + mean cos to targets of all other scanpaths) | **1.0 (primary)** |
| `late_step_margin` | the same, steps 3-5 only | **0.5** |
| `within_scene_auc` | fraction of the scene's other glimpses ranked below the target (ties ½) | **0.5** |
| `scene_retrieval_auc` | fraction of other-scene glimpses ranked below the target | 0 |
| `late_step_scene_auc`, `late_step_within_auc` | the AUCs on steps 3-5 | 0 |
| `next_glimpse_mrr`, `next_glimpse_recall_at_10` | rank of the target among all candidates | 0 |
| `spatial_delta` | cos to target − mean cos to the scene's other glimpses | 0 |
| `cooccurrence_delta`, `other_scene_cosine` | step 0: mean cos to the scene's other glimpses − mean cos to other scenes' glimpses; mean cos to other scenes' glimpses | 0 |
| `*_gain_over_input` | the statistic minus its value for the "Input" condition (prediction = current glimpse) | 0 |
| `next_glimpse_cosine`, `integration_slope` | mean cos to target; its slope over steps | 0 |
| `param_count_M`, `model_size_MB` | measured model size (constraint) | 0 |

The rank sums, over scored metrics, the coefficient times the improvement over
the reference, divided by each metric's spread across ranked attempts. The
"Input" condition's statistics are stored in `_metadata.input_condition`.
Per-step and per-scene breakdowns are stored in `_diagnostics`.

## Reference (hidden test)

| | margin | late margin | within-scene AUC |
|---|---|---|---|
| reference model | 0.315 | 0.321 | 0.722 |
| simplest learned baseline | 0.206 | 0.204 | 0.473 |
| Input (copy current glimpse) | 0.161 | 0.157 | 0.453 |

Seed-to-seed spread of the reference recipe is about ±0.001 margin and ±0.002
AUC. The paired test noise (384 scenes) is about ±0.0012 margin.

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

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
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

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 16m | **GPU**: 0.1h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 1.2h
- **Jobs**: 12 total (11 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 12 total (11 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 29m | **GPU**: 0.0h
- **Jobs**: 12 total (11 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 14m | **GPU**: 1.3h
- **Jobs**: 13 total (12 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
