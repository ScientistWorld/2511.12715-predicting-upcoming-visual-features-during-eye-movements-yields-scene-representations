# Evaluation
# Evaluation Protocol

The reusable evaluator reads `*_predictions.npz` files containing predicted next-glimpse embeddings, target sequence embeddings, image indices, and parameter counts. It does not import from `method/`.

Metrics:

- `cooccurrence_delta`: mean cosine similarity to same-scene target glimpses minus other-scene target glimpses.
- `spatial_delta`: cosine similarity to the actual next glimpse minus other same-scene future glimpses.
- `next_glimpse_cosine`: mean cosine similarity between each prediction and its true next-glimpse target.
- `integration_slope`: linear slope of next-glimpse cosine over fixation steps, used as an integration proxy.
- `param_count_M`: trainable parameter count in millions, a constraint metric so improvements cannot come only from unbounded scale.

The core benchmark uses a scaled COCO setting with the same sequence structure as the paper: 256 px center-cropped scenes, 91 px glimpses, 7 fixations, ResNet-50 avgpool glimpse embeddings, and contrastive next-glimpse prediction.
How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
