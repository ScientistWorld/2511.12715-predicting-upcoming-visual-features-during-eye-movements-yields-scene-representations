# Evaluation Targets

## Primary

Maximize `cooccurrence_delta` and `cooccurrence_gain_over_input` on `scaled_coco_behavior`, showing that next-glimpse predictions capture which scene parts co-occur beyond trivial current-glimpse copying.

## Secondary Benefits

Improve `spatial_delta`, `spatial_gain_over_input`, `next_glimpse_cosine`, `next_glimpse_gain_over_input`, and `integration_slope`. These measure whether predictions point to the actual next fixation, benefit from spatial transition information, and improve over a fixation sequence.

## Constraints

Keep `param_count_M` reported and bounded. Improvements should come from better active-vision prediction methodology, not from much larger models or changed evaluation data.
