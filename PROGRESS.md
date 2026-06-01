# Progress

## What Works

- Paper analysis completed for GPN architecture, training objective, datasets, and behavioral/brain-alignment evaluation.
- Implemented a portable scaled COCO glimpse-sequence generator.
- Implemented the GPN recurrent/saccade model and nonrecurrent/no-saccade control with the paper's contrastive next-glimpse loss.
- Implemented method-agnostic evaluation over prediction artifacts.

## Results

- No completed job results yet. The next submitted job will extract features, train a short GPN-RS and GPN-B smoke run, and write `scoring/scores.json`.

## Remaining

- Run the first GPU job and inspect `scoring/scores.json`.
- If the smoke run completes, increase epochs and/or dataset size until the behavioral metrics support the core claim.
- Higher milestones would require adding NSD brain RSA data or more paper ablations.

## Issues

- The official repository expects precomputed DeepGaze/COCO/NSD HDF5 assets; the README says some raw HDF5 inputs require contacting the authors. This reproduction therefore builds a portable scaled dataset from public COCO images.
- Job `e98cc861-003` failed before running the method because the CUDA Ubuntu container exposes `python3` but not `python`. Patched scripts and container definition to use/provide `python3`.

## Deviations from Paper

- Paper: DeepGaze3 fixations over large COCO splits, SimCLR/ILSVRC/DINO backbones, hidden size 1024, and NSD fMRI RSA. Reproduction: public COCO subset, deterministic center-biased saliency scanpaths, local ResNet-50 ILSVRC avgpool embeddings, configurable smaller hidden size for smoke tests, and behavioral metrics first. Reason: the official raw DeepGaze HDF5 inputs are not directly bundled and NSD brain data is large/gated; the GPN computation and contrastive procedure are preserved.
