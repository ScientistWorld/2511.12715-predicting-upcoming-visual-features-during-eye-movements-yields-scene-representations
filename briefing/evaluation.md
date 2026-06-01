# Evaluation Protocol

The reusable evaluator reads `*_predictions.npz` files containing predicted next-glimpse embeddings, target sequence embeddings, image indices, and parameter counts. It does not import from `method/`.

Metrics:

- `cooccurrence_delta`: mean cosine similarity to same-scene target glimpses minus other-scene target glimpses.
- `spatial_delta`: cosine similarity to the actual next glimpse minus other same-scene future glimpses.
- `next_glimpse_cosine`: mean cosine similarity between each prediction and its true next-glimpse target.
- `integration_slope`: linear slope of next-glimpse cosine over fixation steps, used as an integration proxy.
- `param_count_M`: trainable parameter count in millions, a constraint metric so improvements cannot come only from unbounded scale.

The core benchmark uses a scaled COCO setting with the same sequence structure as the paper: 256 px center-cropped scenes, 91 px glimpses, 7 fixations, and ResNet-50 avgpool glimpse embeddings.

## Baselines and Targets

The reference file records the paper's reported behavioral effect sizes where available, plus the reproduced scaled benchmark target structure. Future methods should run `scripts/evaluate.sh <artifact_dir>` and compare against the current `gpn_b`, `gpn_s`, `gpn_r`, and `gpn_rs` scores in `scoring/scores.json`.
