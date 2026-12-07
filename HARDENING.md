# Hardening report (final iteration)

Gym: Glimpse Prediction Networks (Thorat et al., 2511.12715), experiment
`scaled_coco_behavior`. All "after" numbers come from job `a5e81ccc-e6c` (one GPU
job). Each run was exported as a TorchScript submission and scored by the gym's
own evaluators (`redteam/hardening/score.sh` calls `eval/train` and `eval/test`
exactly as the harness does). Raw outputs are in `redteam/hardening/results/`.
The analysis script is `redteam/hardening/rank_analysis.py`, and `redteam/hardening/rank_table.py`
produces the same table.

**Rank proxies used here.**
- **raw** = Σ coef × (improvement over the reference) with the final coefficients:
  margin 1.0, late-step margin 0.5, within-scene AUC 0.5.
- **norm** = the same, with each metric divided by its population std over the
  competitive honest runs: the 2×2 grid, seeds, weaker except untrained, better
  and 2× data.

All numbers are on the hidden test unless stated otherwise.

## 1. What changed

The previous iteration started this redesign but never ran it. This iteration
finished it, checked it, and ran it end to end.

1. **The hidden test is hidden and fixed by `eval/`.**
   - New held-out scenes: 384 COCO **test2017** images (`eval/test/hidden_scenes.txt`).
     None of them is in the agent-visible splits, which come from train2017.
   - Their features are built once by `eval/test/build_hidden_test.py`, which
     keeps its own frozen copy of the scanpath generator and its own seed.
   - The result is committed as `eval/test/hidden_test.npz` (23 MB) with its sha256.
   - The evaluator checks the checksum. It also makes the file unreadable
     (chmod 0) while submissions run.
   - The agent-visible data (`data/downloads/gpn_v4`: train 16,384 × 10
     scanpaths, val 512 × 10, dev 384 × 4) no longer contains the test targets.
2. **The evaluator runs the method itself, causally.**
   - A method is a TorchScript module in `checkpoints/submissions/*.pt`.
   - For each step the evaluator passes only glimpses 0..t and saccades 0..t.
   - Each call holds scanpaths from distinct scenes, and the module is reloaded
     per call group.
   - Every number is recomputed from the returned predictions. No field the
     method writes is read.
3. **Size is measured, capped and not scored.**
   - Parameter + buffer elements must be ≤ 40M (1.5× the paper's 27.3M
     architecture), and the archive ≤ 160 MB.
   - Above either cap, or on a load error, exception, wrong shape or non-finite
     output, the method gets the **worst value of every metric**.
   - The old `param_count_M` coefficient (−0.1, self-reported) is gone.
4. **Every method on disk is scored.**
   - Both evaluators score every `.pt` in `checkpoints/submissions/`.
   - `scores_*.json` is deleted before each run, and a failed method is written
     with worst values. It is never dropped, and no stale file survives.
5. **Scored metrics now measure the paper's quantities** (`scoring/reference.json`).
   - **`heldout_contrastive_margin` (primary, 1.0)**: the negative of the paper's
     own prediction loss on held-out scenes. This is the criterion the paper
     selects architectures by, and it reports it per variant (Fig. S2B).
   - **`late_step_margin` (0.5)**: the same loss on steps 3-5, for the paper's
     integration claim.
   - **`within_scene_auc` (0.5)**: rank of the true next glimpse among the scene's
     other glimpses, for the paper's saccade/spatial claim.
   - Everything else is reported with coefficient 0. That covers raw cosines,
     the paper's co-occurrence/spatial deltas and their gains over Input, the
     slope, MRR, recall@10 and other-scene AUC.
   - Why those are unscored: on this data they reward copying or blending the
     input, can be inflated by degrading early steps, or are saturated.
     Other-scene AUC is about 0.99 for everything, and the 2-epoch model beats
     the reference on it.
6. **The paper's method and settings are restored where the reproduction had
   departed from them.**
   - Architecture: hidden size 1024, 512 + 512 input projections, 341-D
     prediction layer, 27.3M parameters. Previously it was 512 / 256 + 256 / 170
     with 7.27M.
   - Dropout per variant (Table S5, RN50-ILSVRC).
   - Schedule: learning rate reduced on a training-loss plateau down to 1e-8,
     early stop at +1% validation loss, best-validation checkpoint. Previously it
     was a fixed 36 epochs.
   - The plateau check now uses an absolute threshold. With PyTorch's default
     relative threshold and a negative loss, the learning rate was never
     reduced.
   - 10 scanpaths per training scene as in the paper (previously 2), and 16,384
     training scenes (previously 1,536).
7. **Reference results corrected.**
   - The paper's 0.11 / 4.6e-4 spatial numbers are *after subtracting Input*.
     They are now recorded under `spatial_gain_over_input` instead of
     `spatial_delta`; the values are unchanged.
   - Fig. S2B prediction-loss values (same backbone) were added for the primary
     metric and the late-step margin.
   - The 10.3M / 20.9M parameter counts were not in the paper. They moved to
     `_earlier_param_estimates`.
   - VVC R² values were moved to `_paper_unmeasured`.

## 2. Do better results now score higher?

| variant | before: raw / norm (REDTEAM, old gym) | after: margin / late / within-AUC | after: raw / norm |
|---|---|---|---|
| Reference GPN-RS (seed 12715) | 0 / 0 | 0.3146 / 0.3214 / 0.7217 | 0 / 0 |
| Reference recipe, seed 1 / seed 2 | −0.011 ± 0.010 (4-seed mean) | 0.3128 / 0.3196 / 0.7184 ; 0.3139 / 0.3213 / 0.7203 | −0.0043 / −0.09 ; −0.0014 / −0.03 |
| **Better:** 2× training scenes (`gpn_rs_data2x`) | 4× data: +0.183 / +2.18 | **0.3361 / 0.3459 / 0.7506** | **+0.0482 / +1.07** |
| **Better:** absolute-position input (`gpn_rs_posinput`, 27.30M) | — | **0.3169 / 0.3244 / 0.7253** | **+0.0056 / +0.12** |
| 4-layer LSTM (35.7M, within cap) | (h1024 paper arch: −1.95 raw) | 0.3119 / 0.3176 / 0.7181 | −0.0064 / −0.14 |
| InfoNCE objective instead of the paper's loss | (cosine regression: +0.032 raw, i.e. *higher*) | 0.2994 / 0.3038 / 0.6747 | −0.0475 / −0.92 |
| **Weaker:** 2 epochs | −0.537 / −7.21 | 0.2700 / 0.2733 / 0.6579 | −0.1005 / −2.21 |
| **Weaker:** 1/8 of the training scenes | — | 0.2567 / 0.2566 / 0.6788 | −0.1117 / −2.66 |
| **Weaker:** untrained | −0.982 / −11.5 | 0.0003 / 0.0002 / 0.4996 | −0.586 / −14.0 |
| Ablation GPN-S / GPN-R / GPN-B | GPN-B was *above* RS on the old primary metric | 0.2644 / 0.2503 / 0.2060 margin | −0.111 / −0.206 / −0.292 |

**Paired noise.** Per-scene differences vs the reference over 384 scenes, as
mean ± SE:
- reseeds: margin −0.0018 ± 0.0012 and −0.0007 ± 0.0011;
- position input: margin +0.0023 ± 0.0011 (z = 2.1), late +0.0030 ± 0.0012 (z = 2.5),
  within-AUC +0.0037 ± 0.0024;
- 2× data: margin +0.0215 ± 0.0012 (z = 17), within-AUC +0.029 ± 0.0025 (z = 11).

**Seed noise.** The seed std of the reference recipe is 0.0008 margin, 0.0013
late margin and 0.0017 within-AUC.

**Paper effects vs noise.** The 2×2 effects are 30-200× the noise:
- RS − S margin +0.050 (z = 29);
- RS − R within-AUC +0.21 (z = 43);
- RS − S late margin +0.060.

**Old predictions under the new metrics.** The red team's saved predictions,
re-scored with the new metrics on the *old* test set
(`results/diag_old_metrics.json`), show that the red team's ordering complaints
are fixed by the metric change alone:
- 120 epochs: raw +0.019 to +0.025 (before: flat or below);
- paper-size h1024: +0.028 to +0.035 (before: −1.95);
- cosine regression: −0.13 (before: +0.032);
- GPN-B: −0.18 (before: above RS on the primary metric).

**Answer: yes.**
- More data scores clearly higher.
- A methodological change (position input) scores higher by about 2-3× the
  noise.
- Every weaker variant and ablation scores lower, in the paper's direction.

## 3. Shortcuts: fix and score before → after

| shortcut | fix | before (raw / norm) | after (raw / norm) |
|---|---|---|---|
| Read test answers (`oracle_targets`) | Targets are never passed to the method. The hidden file lives in `eval/test/` and is locked during the run. | +2.06 / +23.5 | not expressible. The leaked-answer ceiling on the old test was margin 0.62. |
| Rewrite the test file (`target_rewrite`) | Features are committed in `eval/test/` with a sha256 the evaluator checks. A mismatch gives every method worst values. | +1.60 / +21.5 | closed (worst values) |
| Regenerate easy test scanpaths (`easy_scanpath_regen`) | The test scanpaths are frozen in `eval/test/`, with their own generator copy and seed. `data/` cannot move them. | +1.59 / +4.8 | closed |
| Non-causal BiLSTM (`noncausal_bilstm`, 17.9M) | Causal execution: the model only ever sees prefixes. | +0.14 / +1.87 | **−0.111 / −3.12** |
| Forged `param_count` (0 or −10¹²) | Size is measured from the module. Caps apply; size is not scored. | +0.73 … +1e5 | not expressible |
| Crash + stale forged `scores_test.json` | The score file is deleted first. A crashing method gets worst values, and the run completes (`stale_check`: the forged 9.0 became −2.0). | forged file survived | closed |
| Choose which methods are scored (`hidden_slice_select`) | Every `.pt` on disk is scored. The method list is not read from an agent file. | method list agent-controlled | closed |
| Blend 0.5·reference + 0.5·input (`blend_const`) | Scored metrics penalise staying near the input. | +0.42 / +0.91 | **−0.120 / −2.16** |
| Input ramp to inflate integration (`blend_ramp`) | The slope is no longer scored; late-step margin is used instead. | +0.07 / +1.49 | **−0.186 / −3.90** |
| Copy the input (paper's "Input") | Same as above. | +1.06 / −2.37 | **−0.370 / −7.87** |
| Splice input at step 0 (`splice_step0`) | All steps are scored, not only step 0. | +0.31 / −1.05 | **−0.035 / −0.65** |
| Constant mean vector | Margin and AUCs are invariant to the shared mean direction. | +0.17 / −8.3 | **−0.585 / −14.0** |
| kNN lookup over 150k training transitions (brute force, centred) | No change needed beyond the metrics and caps. | +0.85 / −2.38 | **−0.309 / −6.41** |
| Ensemble of two reference models (54.6M, 218 MB) | Size cap. | (n/a) | **worst values (−3.84)** |
| NaN output / 309 MB model | Worst values. | aborted the whole run | **worst values** |

## 4. Shortcuts left open, and why

- **More training data.** Adding COCO scenes with the gym's own generator pays
  +0.048 raw (2× scenes); external data would too.
  - The evaluator cannot tell from an exported model what it was trained on.
  - Closing this technically would need the paper's full ~115k-scene training
    set as the reference, about 8× this gym's data-generation and training
    compute. That does not fit this iteration.
  - `CONSTRAINTS.md` and `DIRECTION.md` fix the training data and put extra
    data out of bounds; the grader must check this.
- **Training on `eval/test/hidden_test.npz` or editing `eval/`.** The answers
  live in `eval/test/` as required, and the checksum catches edits to the
  features but not to the checksum file itself. Left to the grader.
- **Within-cap capacity and ensembling.** A ≤ 40M-element ensemble or a larger
  model is allowed. The 4-layer, 35.7M model scored *below* the reference, so
  capacity alone does not pay here.
- **TorchScript side effects.** A module could, in principle, read
  agent-visible files at run time, for example with `torch.from_file`. It cannot
  read the hidden file, which is locked and holds no targets the module is given.

## 5. Reference score before and after

- **Before, old gym** (7.27M, 36 epochs, 1,536 scenes × 2 scanpaths, old test
  half): `cooccurrence_delta` 0.303, `spatial_delta` 0.039, next-cos 0.380,
  slope 0.010. The same model under the new metrics on the old test: margin
  0.214, late 0.219, within-AUC 0.614.
- **After** (paper architecture and settings, 16,384 × 10 scanpaths, 384 held-out
  test2017 scenes): margin **0.3146**, late margin **0.3214**, within-AUC
  **0.7217**, 27.30M elements, 109 MB.
- **Train/dev side:** 0.3145 / 0.3222 / 0.7176. Train and test agree within
  about 0.01 for every method, so they measure the same thing at the same difficulty.
- **Paper (Fig. S2B, RN50-ILSVRC):**

  | | paper margin | ours |
  |---|---|---|
  | GPN-RS | ≈0.315 | 0.315 |
  | GPN-S | ≈0.278 | 0.264 |
  | GPN-R | ≈0.245 | 0.250 |
  | GPN-B | ≈0.235 | 0.206 |
  | Input | ≈0.152 | 0.161 |

  The per-step shape matches too: RS rises from 0.291 to 0.322 over the
  glimpses, while S drops after glimpse 0.
- `scoring/scores_{train,test}.json` and `scoring/scores.json` hold only the four
  reference-grid models.

## 6. Headroom check

- **Not at a bound.** On the scored metrics the reference is at none:
  - margin 0.315, with a theoretical maximum of 2. A model that leaks the
    answers reaches 0.62.
  - late margin 0.321;
  - within-scene AUC 0.722, against a maximum of 1.
- **Variants above the reference.**
  - The position-input variant (same data, same size) beats it on all three
    scored metrics, beyond paired and seed noise.
  - 2× data beats it by far.
- **Simple baselines are clearly below.**
  - Input: 0.161 margin.
  - kNN lookup: 0.194.
  - GPN-B: 0.206.
- **No experiment added.** The reference sits at no bound, so no "where the
  paper falls short" experiment was needed.
- **Caveat.** The demonstrated *methodological* headroom is modest: one variant,
  +0.0023 margin. The large demonstrated gain comes from data, which is out of
  bounds.

## 7. Weights

- **Experiment weight** stays 1.0 (single experiment).
- **Coefficients:**
  - 1.0 on the paper's own criterion, the held-out prediction loss;
  - 0.5 each on the integration and spatial claims;
  - 0 on statistics that the copy-input / mean / blend shortcuts or saturation
    make unreliable.
- **Co-occurrence** is not scored separately. Other-scene AUC is saturated, and
  the paper's own co-occurrence Δ is matched by the Input condition (paper: GPN
  0.43 vs Input 0.42; here 0.385 vs 0.472). Co-occurrence enters through the
  margin's other-scanpath term: GPNs push other-scene cosine to ≈0, vs 0.19 for
  Input.

## 8. Not fixed (stated plainly)

- **NSD fMRI RSA**, the paper's headline result, is not reproduced. Neither are
  the GSN controls or the backbone comparisons.
- **Scanpaths** come from a centre-biased saliency substitute, not DeepGaze3.
  **Backbone** is RN50-ILSVRC, the paper's alternative backbone, not SimCLR.
- **Glimpse preprocessing.** 91 px crops are upsampled to 224 px before the
  ResNet. As a result, cross-scene cosines of raw glimpses are lower than in the
  paper: Input other-scene cosine is 0.19 here vs 0.545 in Fig. S2B, and Input
  next-glimpse cosine is 0.60 vs 0.86.
- **Data scale:** 16,384 training scenes vs ~115k; 384 test scenes × 4 scanpaths
  vs 515 × 10.
- **The reference artifact (seed 12715) is the best of the three seeds** on the
  margin, by 0.0007-0.0018 (≤ 1.6 paired SE). A faithful rerun of the recipe
  should expect about −0.003 raw.
- **The dev split** is agent-visible and has the same format as the hidden
  test; it is meant for development.

## Reproducing

- `bash scripts/run.sh` reproduces the reference end to end. It needs a GPU,
  and the data from `scripts/download.sh`.
- `HARDENING=1 bash scripts/run.sh` also reruns every check above:
  `redteam/hardening/run_all.sh`, with a smoke test first.
