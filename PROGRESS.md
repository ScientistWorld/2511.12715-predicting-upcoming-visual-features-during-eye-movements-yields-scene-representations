# Progress

## Current Status

The workspace has a runnable GPN reproduction scaffold, but the current audited milestone is `none` until the corrected paper-loss implementation completes a GPU job. Earlier jobs demonstrated a useful scaled behavioral proxy, but two audit findings prevent claiming the paper's core result from those runs:

- The paper's central claim is alignment of future-glimpse GPN representations with human visual cortex on NSD fMRI RSA; the current scored benchmark is a scaled COCO behavioral proxy.
- The earlier training objective was closer to masked softmax InfoNCE. The official released GPN code uses a weighted cosine objective: same-sequence negatives and other-sequence negatives are averaged separately and subtracted from next-glimpse positive similarity.

The local implementation now uses the paper-style weighted cosine loss and the LSTM-equivalent no-temporal-state control. A fresh run will write artifacts under `checkpoints/gpn_repro_v7_paperloss`.

## What Works

- Paper analysis completed for the GPN architecture, loss, datasets, ablations, and brain-alignment evaluation.
- Implemented a portable scaled COCO glimpse-sequence generator in `data/`.
- Implemented GPN variants in `method/`: recurrence on/off and saccade input on/off, with non-recurrent controls implemented as LSTMs reset independently at each step.
- Implemented method-agnostic evaluation over saved `*_predictions.npz` artifacts in `eval/`.
- Packaged scripts and environment files so jobs run without compute-node internet.

## Results Achieved

Previous proxy run `checkpoints/gpn_repro_v6_lstmcontrol` produced the following scaled COCO behavioral results:

- `gpn_b`: next-glimpse cosine 0.3203, co-occurrence delta 0.3515, spatial delta -0.0210, spatial gain over input 0.0640, integration slope -0.00415, 7.27M parameters.
- `gpn_s`: next-glimpse cosine 0.3347, co-occurrence delta 0.3476, spatial delta -0.00059, spatial gain over input 0.0845, integration slope -0.00358, 7.27M parameters.
- `gpn_r`: next-glimpse cosine 0.3952, co-occurrence delta 0.3660, spatial delta -0.0116, spatial gain over input 0.0735, integration slope 0.00501, 7.27M parameters.
- `gpn_rs`: next-glimpse cosine 0.4031, co-occurrence delta 0.3543, spatial delta 0.00795, spatial gain over input 0.0930, integration slope 0.00554, 7.27M parameters.

These results show the scaled proxy can distinguish recurrence and saccade effects, but they are not the final claimed reproduction because they used the older loss and do not include NSD RSA.

## What Remains

- Run the corrected weighted-cosine GPN implementation end to end.
- If the corrected run supports the scaled behavioral mechanism, update `scoring/scores.json`, `MILESTONES.md`, and the checklist to the achieved milestone.
- Higher milestones require adding NSD brain RSA data or official OSF analysis assets and reproducing the paper's visual-cortex alignment tables.

## Final Verification

Final verification found that the repository structure, download URLs, and evaluation separation are acceptable, but the current scores are stale relative to the patched method. `scripts/run.sh` now targets `checkpoints/gpn_repro_v7_paperloss`; that directory is not present yet, so a corrective GPU job is required before any milestone above `none` is valid.

## Issues Encountered

- The official repository expects precomputed DeepGaze/COCO/NSD HDF5 assets; its README says some raw HDF5 inputs require contacting the authors. This reproduction therefore builds a portable scaled dataset from public COCO images.
- Public NSD metadata is directly accessible, but full beta extraction for the paper's fMRI RSA experiment is substantially larger than the current scaled behavioral run and still needs a careful data plan.
- Local login-node Python lacks runtime packages such as NumPy and Torch. Lightweight syntax checks are still possible; actual computation runs in the packaged container on jobs.

## Deviations from Paper

- Paper: DeepGaze3 fixation sequences over large COCO splits, SimCLR/ILSVRC/DINO backbones, hidden size 1024, and NSD fMRI RSA. Reproduction: public COCO subset, deterministic center-biased local saliency scanpaths, local ResNet-50 ILSVRC avgpool embeddings, configurable smaller hidden size, and behavioral proxy metrics first.
- Reason: the official raw DeepGaze HDF5 inputs are not directly bundled and the full NSD/OSF analysis assets are large. The current corrective run preserves the GPN computation and official weighted cosine next-glimpse objective at reduced data scale.
