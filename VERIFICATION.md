# Verification Report

## Initial Assessment

The workspace was previously reported as `core_claim_plus`, but the latest audit state no longer supports that milestone. The method code and run scripts now target the corrected paper-style weighted-cosine next-glimpse objective in `checkpoints/gpn_repro_v7_paperloss`, while the existing score artifacts still come from the older `checkpoints/gpn_repro_v6_lstmcontrol` run trained with a surrogate InfoNCE-style objective. The corrected output directory does not exist yet, so the current implementation has not been run end to end.

## Issues Found

- Critical: `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json` are stale relative to the current method. They score the v6 artifacts, but the current default scripts and patched method expect a new v7 run with the official weighted-cosine loss.
- Critical: `checkpoints/gpn_repro_v7_paperloss` is absent, so the corrected implementation has not reached `method_runs`.
- Cosmetic: `validate.py --compare` emits warnings for `eval/train/evaluate.py` and `eval/test/evaluate.py` because deterministic train/test slicing uses `np.random.default_rng`. Manual inspection confirms both evaluators read `*_predictions.npz` method artifacts and do not regenerate method outputs.

## Fixes Applied

- Verified that `eval/` and `data/` do not import from `method/`, and that committed code does not reference `shared/`.
- Verified all `scripts/download.sh` URLs with `curl -I -L --max-time 15`; COCO train2017, COCO val2017, COCO annotations, and ResNet-50 weights all returned 200 responses.
- Ran `python3 validate.py --compare` and shell syntax checks successfully. These checks pass structurally but do not validate the corrected method because the v7 artifacts are not present.
- Kept `action.yaml` as a GPU submission for the corrective full ablation run rather than marking the workspace done.

## Final Judgment

The workspace is not ready for final gym use in its current state. The structure, documentation, downloads, and evaluator are mostly usable, but the scored results are not produced by the currently packaged method. The next required step is the queued corrective v7 GPU job, followed by refreshing `scoring/scores*.json` from those artifacts and reassessing the milestone.

- Milestone: none
- Ready for gym use: no
- Confidence: high
- Key limitation: corrected weighted-cosine method has not yet been run or scored.
