# Progress

## Current Status

The workspace has a runnable GPN reproduction scaffold and has reached `core_claim_plus` on the scaled COCO behavioral proxy. Job `f7c01e38-d74` completed the corrected paper-loss implementation for the full 2x2 recurrence-by-saccade ablation grid in `checkpoints/gpn_repro_v7_paperloss`.

The reproduction remains a scaled behavioral result, not the paper's full NSD fMRI RSA result. The implemented method now uses the paper-style weighted cosine objective: same-sequence negatives and other-sequence negatives are averaged separately and subtracted from next-glimpse positive similarity.

## What Works

- Paper analysis completed for the GPN architecture, loss, datasets, ablations, and brain-alignment evaluation.
- Implemented a portable scaled COCO glimpse-sequence generator in `data/`.
- Implemented GPN variants in `method/`: recurrence on/off and saccade input on/off, with non-recurrent controls implemented as LSTMs reset independently at each step.
- Implemented method-agnostic evaluation over saved `*_predictions.npz` artifacts in `eval/`.
- Packaged scripts and environment files so jobs run without compute-node internet.

## Results Achieved

Corrected proxy run `checkpoints/gpn_repro_v7_paperloss` produced the following scaled COCO behavioral results:

- `gpn_b`: next-glimpse cosine 0.3063, co-occurrence delta 0.3273, spatial delta -0.0128, spatial gain over input 0.0723, integration slope -0.00303, 7.27M parameters.
- `gpn_s`: next-glimpse cosine 0.3044, co-occurrence delta 0.3126, spatial delta 0.0245, spatial gain over input 0.1096, integration slope -0.00294, 7.27M parameters.
- `gpn_r`: next-glimpse cosine 0.3809, co-occurrence delta 0.3413, spatial delta -0.0060, spatial gain over input 0.0791, integration slope 0.00872, 7.27M parameters.
- `gpn_rs`: next-glimpse cosine 0.3833, co-occurrence delta 0.3066, spatial delta 0.0417, spatial gain over input 0.1268, integration slope 0.00983, 7.27M parameters.

These results show the scaled proxy can distinguish recurrence and saccade effects with the corrected loss. Recurrent variants improve next-glimpse prediction and temporal integration over non-recurrent controls; saccade-conditioned variants improve spatial specificity. The co-occurrence values remain below the paper's reported 0.41 but are on the same scale.

## What Remains

- Refresh scores once through the hardened primary evaluator that reads trusted target features from `data/downloads/` instead of method-supplied target arrays.
- Higher milestones require adding NSD brain RSA data or official OSF analysis assets and reproducing the paper's visual-cortex alignment tables.

## Final Verification

Post-job verification found that the v7 artifacts and score files now match the patched method. A final CPU-only validation job is queued because the primary evaluator was hardened after the GPU run to read fixed target features from `data/downloads/`, matching the train/test evaluators.

## Issues Encountered

- The official repository expects precomputed DeepGaze/COCO/NSD HDF5 assets; its README says some raw HDF5 inputs require contacting the authors. This reproduction therefore builds a portable scaled dataset from public COCO images.
- Public NSD metadata is directly accessible, but full beta extraction for the paper's fMRI RSA experiment is substantially larger than the current scaled behavioral run and still needs a careful data plan.
- Local login-node Python lacks runtime packages such as NumPy and Torch. Lightweight syntax checks are still possible; actual computation runs in the packaged container on jobs.

## Deviations from Paper

- Paper: DeepGaze3 fixation sequences over large COCO splits, SimCLR/ILSVRC/DINO backbones, hidden size 1024, and NSD fMRI RSA. Reproduction: public COCO subset, deterministic center-biased local saliency scanpaths, local ResNet-50 ILSVRC avgpool embeddings, configurable smaller hidden size, and behavioral proxy metrics first.
- Reason: the official raw DeepGaze HDF5 inputs are not directly bundled and the full NSD/OSF analysis assets are large. The current corrective run preserves the GPN computation and official weighted cosine next-glimpse objective at reduced data scale.
