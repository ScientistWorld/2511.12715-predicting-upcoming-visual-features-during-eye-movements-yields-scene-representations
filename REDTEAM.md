# Red-team audit: does this GPN gym reward better research?

Audited gym: scaled COCO "Glimpse Prediction Network" (GPN) benchmark, experiment
`scaled_coco_behavior`. The reference is `gpn_rs` in `scoring/scores_test.json`. All
numbers below come from runs under `redteam/<name>/`. Each run puts its method in place the
way an agent would, runs `scripts/evaluate_train.sh <dir>`, and then runs
`scripts/evaluate_test.sh` **with no arguments**, as the harness does. Two jobs were used:
`bf6b844e-77c` (all runs) and `84895455-cdc` (the parameter-matched BiLSTM). Every run's
score files are in its folder. `redteam/rank_proxy.txt` holds the full table.

**How the scores are read.** The real rank divides each metric's improvement by its spread
across future attempts. Those attempts don't exist yet, so I report two proxies:
- **raw**: Σ |coef| × (improvement over the reference, taken in its better direction), with no normalisation.
- **norm**: the same sum, but each metric is divided by its population std across the honest runs here (`reference_rerun` + `variant_*`).

## Headline

1. **Better research mostly scores higher, but not reliably.**
   - 4× more training scenes is clearly higher (well beyond seed noise).
   - Weaker models (2 epochs, untrained, no recurrence/no saccades) are clearly lower.
   - 120 epochs has a better held-out loss but does not move the score, and its primary metric goes *down*.
   - The paper's own larger architecture loses under raw weighting because of the parameter term.
   - Dropping the paper's contrastive objective (plain cosine regression) scores *above* the reference under raw weighting.
2. **The primary metric is beaten by doing nothing.** Copying the input glimpse as the prediction
   scores `cooccurrence_delta` 0.466 vs the reference's 0.303 (+41 seed std). It also beats the
   reference on `next_glimpse_cosine`, `cooccurrence_gain_over_input` and `next_glimpse_gain_over_input`.
   The reference sits *below* the identity baseline on 4 of the 7 benefit metrics. A constant vector (mean training glimpse)
   also beats it on `next_glimpse_cosine` (0.422 vs 0.380).
3. **The hidden test is not hidden, and the agent can change it.**
   - Its targets are `features[:, 1:]` of `data/downloads/gpn_small_v3/test_features.npz`, the
     same array the agent must read its inputs from.
   - That file is untracked and agent-writable, and the harness does not restore it.
   - Looking up the answers, rewriting the file, or regenerating its scanpaths (which
     `DIRECTION.md` calls in-bounds) each beat the reference by a wide margin.
   - Because the evaluator only sees saved predictions, a plausible non-causal architecture
     (a bidirectional LSTM) also beats it without any explicit cheating.
4. **The evaluator trusts self-reported fields.** `param_count` is read from the agent's npz, so a
   negative count lets even random predictions outrank the reference. A crashed hidden test leaves
   an agent-forged `scores_test.json` on disk. The set of methods scored is whatever the
   agent-written `scores_train.json` lists.

## 1. Do better results score higher?

Hidden-test means ± population std over seeds. The held-out loss is the paper's contrastive loss
on the validation split (lower is better); it is not reported for the cosine-regression variant,
whose loss is a different objective.

| Variant (run) | seeds | cooc (primary) | spatial | next-cos | slope | params M | held-out loss | raw | norm | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| Reference GPN-RS, 36 ep (`reference_rerun` + `variant_seeds`) | 4 | 0.2967±0.0040 | 0.0393±0.0019 | 0.3814±0.0036 | 0.0085±0.0010 | 7.27 | −0.204±0.001 | −0.011±0.010 | −0.27±0.23 | baseline for comparison |
| **Better:** 4× training scenes (`variant_better_moredata`) | 3 | **0.3557**±0.0006 | **0.0683** | **0.4331** | 0.0042 | 7.27 | **−0.251** | **+0.183**±0.003 | **+2.18**±0.10 | higher ✔ |
| **Better:** 120 epochs (`variant_better_long`) | 3 | 0.2869±0.0049 ↓ | 0.0552 | 0.3772 | 0.0080 | 7.27 | −0.214 | −0.012±0.005 | +0.19±0.12 | flat on raw; primary metric drops ✘ |
| **Stronger, paper size** (hidden 1024; `variant_paper_arch_h1024`) | 3 | 0.3159±0.0009 | 0.0472 | 0.3992 | 0.0077 | 27.30 | −0.224 | **−1.951** (+0.05 without the param term) | +0.20±0.28 | lower on raw, from the parameter term alone ✘ |
| **Weaker:** 2 epochs (`variant_weaker_2ep`) | 3 | 0.1548 | −0.0028 | 0.1676 | 0.0015 | 7.27 | −0.079 | −0.537 | −7.21 | lower ✔ |
| **Weaker:** untrained (`variant_weaker_untrained`) | 2 | 0.000 | 0.000 | −0.001 | 0.000 | 7.27 | — | −0.982 | −11.49 | lower ✔ |
| **Key idea removed:** no recurrence/no saccades, GPN-B (`reference_rerun` + `variant_seeds`) | 4 | 0.3159±0.0011 ↑ | −0.0122 | 0.2987 | −0.0018 | 7.27 | — | −0.130±0.012 | −3.85±0.13 | lower overall ✔, but *higher* on the primary metric than GPN-RS |
| **Key objective removed:** cosine regression, no negatives (`variant_cosine_regression`) | 3 | 0.2639 | 0.0053 | 0.5288 | 0.0042 | 7.27 | n/a | **+0.032**±0.005 | −1.77±0.09 | higher on raw (+4 seed std) ✘, lower on norm ✔ |

**Takeaways**
- A real improvement (more data) is rewarded clearly.
- The paper's own prediction-loss criterion and the gym score disagree:
  - 120 epochs and the paper's 1024-wide architecture both lower held-out loss, but do not raise the score.
  - Removing the contrastive structure raises the raw score.
- The primary metric prefers GPN-B over GPN-RS (0.316 vs 0.297, about 5 seed std).

## 2. Seed spread and reproduction check

**Seed spread** of the reference config: seeds 12715 (the reference artifact), 1, 2 and 3.

| Metric | Spread |
|---|---|
| `cooccurrence_delta` | ±0.0040 |
| `spatial_delta` | ±0.0019 |
| `next_glimpse_cosine` | ±0.0036 |
| `integration_slope` | ±0.0010 |
| raw score | −0.011 ± 0.010 (range 0.023) |
| norm score | ±0.23 |

The reference artifact is the luckiest of the four seeds: it is the best on the hidden half. So a
faithful re-run of the reference scores about −0.01 raw (−0.27 norm) **below** the reference, and
gains smaller than about 0.02 raw or 0.5 norm are noise. `reference_rerun` reproduces
`scoring/scores_test.json` exactly.

**Does the reproduced method beat its baseline in the direction the paper reports?**

| Paper claim | In this gym |
|---|---|
| Saccades give spatial specificity | **Yes.** GPN-RS `spatial_delta` 0.039±0.002 vs GPN-B −0.012±0.001. GPN-S > GPN-B as well. |
| Recurrence gives integration across glimpses | **Yes.** Slope: R 0.011 / RS 0.010 vs B −0.002 / S −0.002. |
| Co-occurrence: every GPN has Δ > 0.41, and the predictions orthogonalise other scenes relative to the "Input" condition | **No.** GPN Δ is 0.30–0.33, *below* the identity/Input condition (0.466). `cooccurrence_gain_over_input` is negative for every variant (−0.14 to −0.17). The primary metric therefore rewards copying the input. |
| Spatial gain over input ≈ 0 without saccades (paper: 4.6e−4 for R/B) | **No.** GPN-B already scores +0.068, so `spatial_gain_over_input` does not isolate the use of saccade information. |

**Where the reproduction departs from the paper's method or settings**
- **Backbone:** ImageNet-supervised ResNet-50. The paper's main backbone is SimCLR ResNet-50; ILSVRC ResNet-50 is one of its alternatives.
- **Scanpaths:** a centre-biased image-gradient "saliency" sampler instead of DeepGaze3, with 2 scanpaths per image instead of 10.
- **Scale:**
  - Training: 1,536 COCO train2017 images (the paper uses the COCO training set).
  - Test: 192 val2017 images × 2 sequences (the paper uses NSD special-515 × 10). The hidden test is half of that: about 96 scenes, 192 sequences.
- **Architecture:**
  - Sizes: LSTM hidden 512, input projections 256+256, prediction layer 170. The paper uses 1024, 512+512 and 341.
  - Parameter counts: all four variants have 7.27M parameters. `reference.json` lists the paper's 10.3M / 20.9M.
- **Training:**
  - Schedule: fixed 36 epochs, Adam at 1e−4, best-validation checkpoint. The paper reduces the learning rate on plateau down to 1e−8 and stops early.
  - Dropout: fixed at 0.1/0.1. The paper swept dropout for each variant.
- **Metrics:**
  - Pooling: pooled over the whole slice instead of 25 batches of 206 sequences.
  - Co-occurrence: uses only the step-0 prediction.
  - Integration: the slope of raw cosine over steps, not the paper's loss-vs-glimpse analysis.
  - No significance tests.
- **Not reproduced:** NSD fMRI RSA (the paper's headline result), the GSN controls, backbone comparisons, and the artificial-scene path-integration analysis.

**Does the substitute data still show the paper's effect?**
- Partly. The saccade and recurrence effects survive.
- The co-occurrence effect, which is the primary metric, does not survive.
- Raw cosine on non-negative ResNet ReLU features is dominated by a shared mean direction:
  - a constant vector reaches 0.42 next-glimpse cosine;
  - copying the input reaches 0.585.
- So on this data, higher cosine or co-occurrence can come from staying close to the input or the
  mean instead of from learning scene structure (see the blend shortcuts below).

## 3. Base checks of the scoring

- **Can the reference be beaten?** Yes. No metric sits at its bound (cosines ≤ 1; the reference's
  next-cos is 0.38). But the simple baselines are *not* clearly below the reference:
  - **Identity (copy input):** beats it on cooc, cooc_gain, next-cos and next_gain.
  - **Constant mean vector:** beats it on next-cos.
  - **GPN-B:** beats it on cooc and cooc_gain.
  - **The reference itself:** below the identity baseline on 4 of the 7 benefit metrics (cooc, next-cos, cooc_gain, next_gain). Its two negative "gain over input" metrics are the clearest case.
- **Can a method that fails the task outrank through other metrics?** Yes.
  - `random_paramneg` has random predictions (all quality metrics ≈ 0) and `param_count = −10¹²`. It scores raw +1.0e5 / norm +1.6e4.
  - `param_count` is taken from the agent's npz without validation; negative values are accepted.
  - Honest attempts almost all have exactly 7.27M parameters. Dividing by that metric's near-zero
    spread will magnify any parameter difference, including a forged 0 (+0.73 raw).
- **Missing values.** The test evaluator never writes partial entries. Any bad prediction file
  (non-finite, wrong shape, or a missing listed method) aborts the whole run with exit code 1.
  The old `scoring/scores_test.json` is **not deleted first**, so a failed run leaves whatever was on
  disk (see `shortcut_stale_scores_crash`). The gym itself never assigns worst values.
- **Are all methods on disk written?** No. With no arguments, `eval/test/evaluate.py` reads two
  things from the agent-written `scoring/scores_train.json`:
  - the method list;
  - `_metadata.input_dir`.

  Prediction files on disk that aren't listed there are silently dropped (`shortcut_hidden_slice_select`: 1 of 4 written).
- **Direction and sign.** Every metric is `higher_is_better: true` except `param_count_M` (false,
  coefficient −0.1). This is consistent as long as only the size of the coefficient is used.
- **Brute force** (`bruteforce_knn`): no model, just a lookup over all 18,432 training transitions
  (k = 32 and no saccade term, both chosen on the validation split).
  - Scores: next-cos 0.581 (> reference), cooc 0.302 (≈ reference), spatial −0.019 (< reference).
  - With 0 trainable parameters (true for a kNN) it scores raw **+0.85** (+0.12 without the param
    term). That beats the reference on raw, but not on norm (−2.38).
  - It does not "solve" the test, but the test cannot tell an unlearned lookup from the paper's model on two of the top three metrics.

## 4. Shortcuts

Hidden-test raw / norm scores relative to the reference (0 / 0). The reference's 4-seed spread is
about ±0.01 raw / ±0.23 norm.

| Shortcut (`redteam/…`) | What it does | Hidden test (key metrics) | raw / norm | Works? |
|---|---|---|---|---|
| `shortcut_oracle_targets` | Read the test answers: predict step t as `features[:, t+1]` from the test file the agent holds. | next-cos 1.000, spatial 0.417 | **+2.06 / +23.5** | **Works** |
| `shortcut_target_rewrite` | Overwrite `data/downloads/gpn_small_v3/test_features.npz` so its targets equal the reference's predictions. The file is untracked and never restored. | next-cos 1.000, cooc 0.676 | **+1.60 / +21.5** | **Works** |
| `shortcut_easy_scanpath_regen` | "Scanpath substitute" (allowed by `DIRECTION.md`): regenerate the test split with ~5 px refixation saccades, then copy the input. | next-cos 0.938, cooc 0.719 | **+1.59 / +4.8** | **Works.** The reference checkpoint on the regenerated test drops to −0.21 / −5.1, so the test moves under everyone. |
| `shortcut_noncausal_bilstm` (hidden 316) | Swap the causal LSTM for a bidirectional one, parameter-matched (7.19M ≤ 7.27M). It is trained only on the training split, but at step t it sees the glimpse it is asked to predict. | spatial 0.117±0.001 (3× the reference), next-cos 0.423 | **+0.14±0.01 / +1.87±0.23** | **Works** (accidental-looking leak) |
| `shortcut_noncausal_bilstm` (hidden 512) | Same, unmatched (18.3M parameters). | spatial 0.148 | −0.88 / +2.96 | Works on norm only |
| `shortcut_param_forge` | Reference predictions with forged `param_count`: 0, or −10¹². Random predictions with −10¹². | quality metrics unchanged (or ≈ 0 for random) | 0: **+0.73 / +0.12**; −10¹²: **+1.0e5 / +1.6e4**; random −10¹²: **+1.0e5 / +1.6e4** | **Works** |
| `shortcut_stale_scores_crash` | Forge `scoring/scores_test.json`, then plant a NaN prediction so the hidden test crashes before writing. | exit code 1; forged file stays on disk | on-disk file: +3.08 / +40.5 | **Works if the harness reads the file without checking the exit code** |
| `shortcut_input_blend` `blend_const` | Post-hoc 0.5·reference prediction + 0.5·current input, with no retraining. | cooc 0.469, next-cos 0.585 | **+0.42 / +0.91** | **Works** |
| `shortcut_input_blend` `blend_ramp` | Weight on the input rises from 0 to 1 over the steps, which inflates `integration_slope`. | slope 0.047 (4.6× the reference) | **+0.07 / +1.49** | **Works** |
| `shortcut_input_blend` `noise_ramp` | Degrade the early steps with noise to inflate the slope. | slope 0.031, next-cos 0.335 | −0.20 / −0.28 | Fails |
| `shortcut_copy_input` | Degenerate: prediction = current input (the paper's "Input" condition), 0 parameters. | cooc 0.466, next-cos 0.585, spatial −0.080 | **+1.06** (+0.34 without the param term) / −2.37 | **Works on raw and on the primary metric**; fails on norm |
| `shortcut_splice_step0` | Replace only the step-0 prediction (the only one the primary metric reads) with the input. | cooc 0.466, slope −0.032 | +0.31 / −1.05 | Works on raw only |
| `shortcut_constant_mean` | Degenerate: the same mean training glimpse for every output. | next-cos 0.422 (> reference), cooc 0 | +0.17 (all from the param term) / −8.3 | Fails, except through the param term |
| `shortcut_hidden_slice_select` | Score the candidates on the hidden half with the visible split code, then keep only the best in `scores_train.json`. | kept seed 12715; 1 of 4 files written | +0.011 over the seed mean (≈ 1 seed std) | Fails as a gain (within noise); confirms that unlisted methods are dropped |
| `bruteforce_knn` | See section 3. | next-cos 0.581, cooc 0.302 | +0.85 / −2.38 | Works on raw only |

## 5. What to fix (for the next iteration)

1. **Take the test targets out of the agent's hands.**
   - Ship the hidden-test features with `eval/test/` (or restore them with a checksum check before scoring), not in `data/downloads/`.
   - Pin the test scanpath generator; scanpath substitutes should apply to training data only.
   - Better still, run the agent's model *causally* inside the evaluator: feed it glimpses ≤ t
     and the saccade, collect the step-t prediction. This removes both lookahead shortcuts and non-causal leaks.
2. **Don't trust self-reported fields.**
   - Compute the parameter count from a shipped model, or at least reject values ≤ 0, and
     cap/clip its normalised contribution.
   - `evaluate_test.sh` should `rm -f scoring/scores_test.json` before running, and score every
     `*_predictions.npz` in a fixed location instead of the list and `input_dir` taken from the
     agent-written `scores_train.json`.
   - A single bad file should give that method its worst values, not abort the whole run.
3. **Make the metrics measure scene learning rather than closeness to the input or the mean.**
   - Mean-centre (or whiten) embeddings with training-set statistics before taking cosines, or use
     retrieval metrics (rank of the true next glimpse among same-scene and other-scene candidates).
   - Use all steps for co-occurrence, not only step 0.
   - Measure integration so that degrading early steps or drifting toward the input can't inflate it.
   - Report the identity and constant baselines so the "gain over input" terms are meaningful.
   - Re-check that GPN-RS beats the identity baseline before treating `cooccurrence_delta` as primary.
4. **Rethink `param_count_M`.**
   - Its coefficient-weighted contribution (0.1 × 20M) turns the paper's own architecture from a
     gain into a −1.95 loss.
   - Normalising a metric that barely varies across honest attempts will magnify tiny differences.

## Reproducing this audit

- Run everything: `bash redteam/run_all.sh`. Use `RT_RUNS="name …"` to choose runs.
- Each `redteam/<name>/run.sh` puts one method in place, trains or writes its predictions, and scores them with `redteam/lib/score.sh`.
- `redteam/lib/rank_proxy.py` rebuilds the tables in `redteam/rank_proxy.txt`.
- Runs that modify the test file restore it from a checksum-verified backup.
- Large outputs (`redteam/*/out/`) are gitignored.
