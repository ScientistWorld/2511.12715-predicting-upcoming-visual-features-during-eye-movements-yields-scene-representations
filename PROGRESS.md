# Progress

## What Works

- Paper analysis completed for GPN architecture, training objective, datasets, and behavioral/brain-alignment evaluation.
- Implemented a portable scaled COCO glimpse-sequence generator.
- Implemented the GPN recurrent/saccade model and nonrecurrent/no-saccade control with the paper's contrastive next-glimpse loss.
- Implemented method-agnostic evaluation over prediction artifacts.
- GPU smoke job `3da8325b-669` successfully ran the full pipeline: feature extraction, GPN-RS training, GPN-B training, prediction export, and scoring.

## Results

- Smoke run on the initial scaled COCO split:
  - `gpn_rs`: next-glimpse cosine 0.0652, co-occurrence delta 0.0546, spatial delta -0.0015, integration slope 0.0017, 2.04M parameters.
  - `gpn_b`: next-glimpse cosine 0.0553, co-occurrence delta 0.0524, spatial delta -0.0016, integration slope -0.0008, 0.66M parameters.
  - `input_identity`: next-glimpse cosine 0.6786, co-occurrence delta 0.4847, spatial delta approximately 0, 0 parameters.
- This reaches `method_runs`: the paper's algorithm executes end-to-end. It does not yet reach `core_claim`, because the trained predictions are still much weaker than the identity-input diagnostic on raw similarity metrics.

## Remaining

- Run the longer v2 job with locally coherent scanpaths, hidden size 512, and 12 epochs.
- Inspect gain-over-input metrics and determine whether GPN-RS now improves over GPN-B and identity-copy diagnostics.
- Higher milestones would require adding NSD brain RSA data or more paper ablations.

## Issues

- The official repository expects precomputed DeepGaze/COCO/NSD HDF5 assets; the README says some raw HDF5 inputs require contacting the authors. This reproduction therefore builds a portable scaled dataset from public COCO images.
- Job `e98cc861-003` failed before running the method because the CUDA Ubuntu container exposes `python3` but not `python`. Patched scripts and container definition to use/provide `python3`.
- Job `3da8325b-669` completed. The method ran, but the initial independent saliency jumps made the saccade-conditioned spatial signal too weak, and raw same-image feature similarity strongly favored identity copying. Patched the scanpath generator to use locally coherent saliency walks and added gain-over-input evaluation diagnostics.

## Deviations from Paper

- Paper: DeepGaze3 fixations over large COCO splits, SimCLR/ILSVRC/DINO backbones, hidden size 1024, and NSD fMRI RSA. Reproduction: public COCO subset, deterministic center-biased local saliency scanpaths, local ResNet-50 ILSVRC avgpool embeddings, configurable smaller hidden size for smoke tests, and behavioral metrics first. Reason: the official raw DeepGaze HDF5 inputs are not directly bundled and NSD brain data is large/gated; the GPN computation and contrastive procedure are preserved.
