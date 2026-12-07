# Method

The paper proposes Glimpse Prediction Networks (GPNs), implemented in
`method/gpn_model.py` and trained by `method/train_gpn.py`.

## Architecture

The paper's architecture, 27.3M parameters:
1. Glimpse embedding → dropout → Linear(2048→512) → LayerNorm → ReLU.
2. Saccade vector → Linear(2→512) → LayerNorm → ReLU.
3. Concatenate the two → 3-layer LSTM (hidden 1024) → LayerNorm.
4. Linear(1024→341) → LayerNorm → ReLU → Linear(341→2048) → LayerNorm
   = predicted next-glimpse embedding.

## The 2×2 design

| variant | recurrence | saccade input |
|---|---|---|
| `gpn_rs` (proposed) | yes | yes |
| `gpn_r` | yes | zeroed |
| `gpn_s` | no | yes |
| `gpn_b` (baseline) | no | zeroed |

"No recurrence" runs the same LSTM on every glimpse from a zero state.

## Objective

The contrastive next-glimpse loss:
- maximise the cosine to the true next-glimpse embedding;
- minimise the mean cosine to the other glimpses of the same sequence and the
  mean cosine to glimpses of the other sequences in the batch;
- weight the two negative terms equally;
- drop negatives with cosine > 0.999 to the positive (refixations).

## Training (paper settings)

- Adam at 1e-4, batch 256 sequences.
- Reduce the learning rate ×0.1 on a plateau of the training loss, until 1e-8.
- Stop early if the validation loss rises more than 1% above its minimum.
- Keep the best-validation checkpoint; epoch cap 80.
- Dropout per variant (Table S5, RN50-ILSVRC): B (0.1, 0.1), S (0.1, 0.1),
  R (0.25, 0.25), RS (0.1, 0.1).

The trained model is exported with TorchScript to
`checkpoints/submissions/<variant>.pt`.

## Data

- 16,384 COCO train2017 scenes × 10 scanpaths × 7 fixations.
- 91 px glimpses embedded with the ImageNet ResNet-50 (avgpool). The paper's
  RN50-ILSVRC variant; its main backbone is SimCLR.
- Scanpaths come from a centre-biased local-saliency model with inhibition of
  return, a portable stand-in for DeepGaze3.

The paper's headline NSD fMRI RSA analysis is not reproduced. This gym measures
the paper's behavioural claims: co-occurrence, saccade-conditioned spatial
arrangement, and integration across glimpses.
