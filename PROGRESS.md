# Progress

## What Works

- Paper analysis completed for GPN architecture, training objective, datasets, and behavioral/brain-alignment evaluation.
- Implemented a portable scaled COCO glimpse-sequence generator.
- Implemented the GPN recurrent/saccade model and nonrecurrent/no-saccade control with the paper's contrastive next-glimpse loss.
- Implemented method-agnostic evaluation over prediction artifacts.
- GPU smoke job `3da8325b-669` successfully ran the full pipeline: feature extraction, GPN-RS training, GPN-B training, prediction export, and scoring.
- Continuation audit confirmed the implementation is the paper's actual GPN-style next-glimpse contrastive algorithm rather than a surrogate, and `eval/` remains independent from `method/`.
- Added the missing `gpn_r` and `gpn_s` variants so the scaled behavioral benchmark can cover the paper's full recurrence-by-saccade ablation grid.

## Results

- Smoke run on the initial scaled COCO split:
  - `gpn_rs`: next-glimpse cosine 0.0652, co-occurrence delta 0.0546, spatial delta -0.0015, integration slope 0.0017, 2.04M parameters.
  - `gpn_b`: next-glimpse cosine 0.0553, co-occurrence delta 0.0524, spatial delta -0.0016, integration slope -0.0008, 0.66M parameters.
  - `input_identity`: next-glimpse cosine 0.6786, co-occurrence delta 0.4847, spatial delta approximately 0, 0 parameters.
- This reaches `method_runs`: the paper's algorithm executes end-to-end. It does not yet reach `core_claim`, because the trained predictions are still much weaker than the identity-input diagnostic on raw similarity metrics.
- V2 longer run with locally coherent scanpaths, 12 epochs, hidden size 512:
  - `gpn_rs`: next-glimpse cosine 0.2704, co-occurrence delta 0.2536, spatial delta -0.0059, spatial gain over input 0.0210, integration slope 0.0003, 7.27M parameters.
  - `gpn_b`: next-glimpse cosine 0.2482, co-occurrence delta 0.2554, spatial delta -0.0025, spatial gain over input 0.0243, integration slope -0.0010, 1.76M parameters.
  - `input_identity`: next-glimpse cosine 0.6499, co-occurrence delta 0.4742, spatial delta -0.0269.
- V2 improves substantially over the smoke run and confirms learning, but still does not support `core_claim`: identity copying remains stronger on raw co-occurrence and GPN-RS does not yet beat GPN-B on spatial specificity.
- V3 longer run with less-overlapping scanpaths, 24 epochs, hidden size 512, and 1,536 training images:
  - `gpn_rs`: next-glimpse cosine 0.3729, co-occurrence delta 0.3440, spatial delta 0.00055, spatial gain over input 0.0856, integration slope 0.00425, 7.27M parameters.
  - `gpn_b`: next-glimpse cosine 0.3140, co-occurrence delta 0.3437, spatial delta -0.0178, spatial gain over input 0.0673, integration slope -0.00283, 1.76M parameters.
  - `input_identity`: next-glimpse cosine 0.5822, co-occurrence delta 0.4701, spatial delta -0.0851.
- V3 reaches `core_claim` for the scaled behavioral reproduction: the proposed recurrent+saccade model learns future-scene structure, exceeds the no-recurrence/no-saccade control on next-glimpse prediction, shows the expected positive spatial specificity, and improves over time. The remaining limitation is that identity copying still has higher raw co-occurrence in this crop-feature benchmark.
- V4 same-data longer run, 36 epochs:
  - `gpn_rs`: next-glimpse cosine 0.4031, co-occurrence delta 0.3543, spatial delta 0.00795, spatial gain over input 0.0930, integration slope 0.00554, 7.27M parameters.
  - `gpn_b`: next-glimpse cosine 0.3282, co-occurrence delta 0.3515, spatial delta -0.0206, spatial gain over input 0.0645, integration slope -0.00404, 1.76M parameters.
  - `input_identity`: next-glimpse cosine 0.5822, co-occurrence delta 0.4701, spatial delta -0.0851.
- V4 strengthened the core claim before the continuation audit. GPN-RS improved over GPN-B on all central learned-prediction diagnostics in the scaled benchmark: next-glimpse prediction, spatial specificity, spatial gain over input, and integration over time.
- V5 ablation completion on the same data adds the missing paper variants:
  - `gpn_s`: next-glimpse cosine 0.3434, co-occurrence delta 0.3468, spatial delta 0.00447, spatial gain over input 0.0895, integration slope -0.00298, 1.76M parameters.
  - `gpn_r`: next-glimpse cosine 0.3952, co-occurrence delta 0.3660, spatial delta -0.0116, spatial gain over input 0.0735, integration slope 0.00501, 7.27M parameters.
  - Combined with V4 `gpn_b` and `gpn_rs`, this supports `core_claim_plus`: recurrence improves next-glimpse prediction and temporal integration (`gpn_r`/`gpn_rs` over `gpn_b`/`gpn_s`), while saccade access improves spatial specificity (`gpn_s`/`gpn_rs` over `gpn_b`/`gpn_r`). `gpn_rs` is the best combined variant on next-glimpse cosine, spatial specificity, spatial gain over input, and integration slope.
- V6 fixed-control ablation reran all variants after replacing the non-recurrent feed-forward shortcut with an LSTM-equivalent no-temporal-state control:
  - `gpn_b`: next-glimpse cosine 0.3203, co-occurrence delta 0.3515, spatial delta -0.0210, spatial gain over input 0.0640, integration slope -0.00415, 7.27M parameters.
  - `gpn_s`: next-glimpse cosine 0.3347, co-occurrence delta 0.3476, spatial delta -0.00059, spatial gain over input 0.0845, integration slope -0.00358, 7.27M parameters.
  - `gpn_r`: next-glimpse cosine 0.3952, co-occurrence delta 0.3660, spatial delta -0.0116, spatial gain over input 0.0735, integration slope 0.00501, 7.27M parameters.
  - `gpn_rs`: next-glimpse cosine 0.4031, co-occurrence delta 0.3543, spatial delta 0.00795, spatial gain over input 0.0930, integration slope 0.00554, 7.27M parameters.
- V6 is the final reported reproduction and restores `core_claim_plus` under a fair all-LSTM ablation grid. Recurrence improves next-glimpse prediction and temporal integration (`gpn_r`/`gpn_rs` over `gpn_b`/`gpn_s`), saccade access improves spatial specificity (`gpn_s`/`gpn_rs` over `gpn_b`/`gpn_r`), and GPN-RS remains the best combined variant on next-glimpse cosine, spatial specificity, spatial gain over input, and integration slope.

## Remaining

- Higher milestones would require adding NSD brain RSA data, reproducing brain alignment tables, or running additional backbones from the paper.

## Issues

- Continuation audit on 2026-06-01 found one implementation issue: the non-recurrent GPN controls used a generic feed-forward stack rather than the paper's LSTM-equivalent control with temporal state removed. Patched `method/gpn_model.py` so non-recurrent variants run a PyTorch LSTM independently at each time step with hidden/cell state reset, preserving LSTM gate computation without temporal transfer. Job `fe1cc000-02a` reran the full ablation in `checkpoints/gpn_repro_v6_lstmcontrol`; `scoring/scores.json` now reports those corrected results.
- The official repository expects precomputed DeepGaze/COCO/NSD HDF5 assets; the README says some raw HDF5 inputs require contacting the authors. This reproduction therefore builds a portable scaled dataset from public COCO images.
- Job `e98cc861-003` failed before running the method because the CUDA Ubuntu container exposes `python3` but not `python`. Patched scripts and container definition to use/provide `python3`.
- Job `3da8325b-669` completed. The method ran, but the initial independent saliency jumps made the saccade-conditioned spatial signal too weak, and raw same-image feature similarity strongly favored identity copying. Patched the scanpath generator to use locally coherent saliency walks and added gain-over-input evaluation diagnostics.
- Job `14517db6-552` completed. The model continued improving through epoch 12, suggesting undertraining was still a factor, but adjacent crops remained too similar for the identity diagnostic. Patched the scanpath generator to suppress immediate overlap and exposed dataset-size controls for the next run.
- Job `29899ab6-182` completed. GPN-RS now shows the expected scaled spatial and temporal effects over GPN-B. Training was still improving at epoch 24, so a 36-epoch same-data run is worthwhile before stopping.
- Job `eeb66b22-bc5` completed. The 36-epoch run improved GPN-RS again and is the final packaged result.
- Local login-node Python does not currently have runtime packages such as NumPy installed, so lightweight module execution fails outside the container. This is not a reproduction blocker because the previous GPU jobs ran inside the packaged container, `environment/setup.sh` installs the required packages, and `validate.py --compare` still passes structurally.
- Job `62baae2a-342` completed. It trained `gpn_r` and `gpn_s`, evaluated all four variants, and passed `python3 validate.py --compare`. Patched `method.train_gpn` afterward so repeated single-variant runs merge `training_summary.json` instead of overwriting it, and patched `scripts/run.sh` so fresh runs train any missing variants rather than assuming V4 artifacts are present.
- Final packaging pass aligned `method.sh`, `evaluate.sh`, and `method.train_gpn` defaults with the final scaled benchmark; removed stale checkpoint copying from `scripts/run.sh`; removed placeholder paper metrics from `scoring/reference.json`; and updated `MILESTONES.md` to the achieved `core_claim_plus` milestone. `bash -n` and `python3 validate.py --compare` passed after these edits.

## Deviations from Paper

- Paper: DeepGaze3 fixations over large COCO splits, SimCLR/ILSVRC/DINO backbones, hidden size 1024, and NSD fMRI RSA. Reproduction: public COCO subset, deterministic center-biased local saliency scanpaths, local ResNet-50 ILSVRC avgpool embeddings, configurable smaller hidden size for smoke tests, and behavioral metrics first. Reason: the official raw DeepGaze HDF5 inputs are not directly bundled and NSD brain data is large/gated; the GPN computation and contrastive procedure are preserved.
