# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus` with a completed scaled COCO active-vision reproduction, scored artifacts for the full ablation set, and a working container/setup history. The claimed milestone is justified: the paper's actual next-glimpse prediction method is implemented, the corrected ablation artifacts exist, and the reported scores support the behavioral core claim on the scaled benchmark.

## Issues Found

- Minor: strict method-agnostic documentation leaked paper-specific variant names and ablation framing in `briefing/evaluation.md` and `scoring/EXPERIMENTS.md`.
- Minor: `param_count_M` was documented as a resource constraint but had zero scoring coefficient, so future agents would not be penalized for pure model-size scaling.
- Minor: wording in method-safe guidance used paper-specific terminology where neutral active-vision wording was sufficient.
- Cosmetic: `validate.py --compare` emits warnings for `eval/train/evaluate.py` and `eval/test/evaluate.py` because deterministic slicing uses `np.random.default_rng`. Manual inspection confirms both evaluators read `*_predictions.npz` method artifacts and do not regenerate method outputs.

## Fixes Applied

- Rewrote from-scratch-facing documentation to remove paper variant names and ablation details from `briefing/problem.md`, `briefing/evaluation.md`, and `scoring/EXPERIMENTS.md`.
- Revised `scoring/TARGETS.md` and `scoring/DIRECTION.md` to use method-safe active-vision language without naming the paper's architecture or training objective.
- Changed `param_count_M` in `scoring/reference.json` from coefficient `0.0` to `-0.1`, making it a small real resource constraint.
- Verified all `scripts/download.sh` URLs with `curl -I -L --max-time 15`; COCO train2017, COCO val2017, COCO annotations, and ResNet-50 weights all returned 200 responses.
- Ran `python3 validate.py --compare` and shell syntax checks successfully.

## Final Judgment

The workspace is ready to serve as a research gym for improve mode and from-scratch mode. The problem/evaluation/data boundary is clean enough for from-scratch agents, `eval/` is independent from `method/`, downloads are portable, and the scoring rubric now includes both benefit metrics and a resource constraint.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled behavioral COCO reproduction only; NSD fMRI brain-alignment and additional backbone results remain out of scope.
