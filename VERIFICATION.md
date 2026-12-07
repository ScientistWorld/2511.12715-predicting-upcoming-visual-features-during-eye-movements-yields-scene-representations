# Verification Report

> Historical report from iteration 9 (old gym: `*_predictions.npz` interface, 7.27M model, `gpn_small_v3` data). It is superseded by the final hardening in `HARDENING.md`. The current gym uses TorchScript submissions run causally by `eval/`, the `gpn_v4` data and a hidden COCO test2017 test.

# Verification Report

## Initial Assessment

The corrective job `f7c01e38-d74` completed successfully. It ran the corrected paper-style weighted-cosine next-glimpse objective for all four scaled COCO ablation variants and wrote artifacts under `checkpoints/gpn_repro_v7_paperloss`. The follow-up CPU validation job `31cde867-bd4` refreshed the primary, train, and test score files through the hardened evaluator.

## Issues Found

- Minor: the top-level primary evaluator read target features and image indices from method-produced prediction files, while train/test evaluators already loaded trusted targets from `data/downloads/`. This was a gym-integrity gap for future agents, even though the current v7 artifacts used the correct target arrays.
- Cosmetic: `validate.py --compare` emits warnings for `eval/train/evaluate.py` and `eval/test/evaluate.py` because deterministic train/test slicing uses `np.random.default_rng`. Manual inspection confirms both evaluators read `*_predictions.npz` method artifacts and do not regenerate method outputs.

## Fixes Applied

- Updated `eval/evaluate_gpn.py` and `scripts/evaluate.sh` so primary scoring reads fixed target features from `data/downloads/gpn_small_v3/test_features.npz` and only reads predictions plus parameter count from method artifacts.
- Ran the hardened evaluator inside the container via job `31cde867-bd4`; it completed with exit code 0 and refreshed `scoring/scores.json`, `scores_train.json`, and `scores_test.json`.
- Verified that `eval/` and `data/` do not import from `method/`, and that committed code does not reference `shared/`.
- Verified all `scripts/download.sh` URLs with `curl -I -L --max-time 15`; COCO train2017, COCO val2017, COCO annotations, and ResNet-50 weights all returned 200 responses.
- Reviewed job logs and v7 score artifacts. The corrected run supports the scaled behavioral proxy: recurrence improves next-glimpse prediction and temporal integration, while saccade conditioning improves spatial specificity.

## Final Judgment

The workspace is ready for gym use at `core_claim_plus`. The problem/evaluation boundary is clean, primary and split evaluators read fixed data targets plus method predictions, downloads are portable, and the completed v7 run provides a nontrivial scaled behavioral benchmark for future agents. The main limitation is scope: this is a scaled COCO behavioral reproduction, not the paper's full NSD fMRI RSA result.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled behavioral COCO reproduction only; NSD fMRI brain-alignment remains out of scope.
