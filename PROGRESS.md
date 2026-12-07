# Progress

## Current Status

`core_claim_plus` on the behavioural claims of the paper, final hardened gym (see `HARDENING.md`).

- **Method:** the paper's GPN architecture and training procedure (3-layer LSTM, hidden 1024, 27.3M parameters; contrastive next-glimpse loss; plateau LR schedule with early stopping) for the full 2x2 recurrence x saccade grid.
- **Data:** 16,384 COCO train2017 scenes x 10 saliency-model scanpaths, ImageNet ResNet-50 glimpse embeddings.
- **Hidden test:** 384 COCO test2017 scenes in `eval/test/`; the evaluator runs each exported TorchScript model causally.

## Results (hidden test)

| variant | margin (primary) | late margin | within-scene AUC |
|---|---|---|---|
| GPN-RS | 0.3146 | 0.3214 | 0.7217 |
| GPN-S | 0.2644 | 0.2609 | 0.6597 |
| GPN-R | 0.2503 | 0.2513 | 0.5075 |
| GPN-B | 0.2060 | 0.2043 | 0.4725 |
| Input | 0.1613 | 0.1571 | 0.4532 |

The paper's Fig. S2B (same backbone) gives margins of about 0.315 / 0.278 / 0.245 / 0.235 / 0.152.

## What Remains

- **NSD fMRI RSA**, the paper's headline result.
- **GSN controls.**
- **The paper's other backbones:** SimCLR and DINOv2.
- **DeepGaze3 scanpaths.**
- **The paper's full ~115k-scene training set.**
