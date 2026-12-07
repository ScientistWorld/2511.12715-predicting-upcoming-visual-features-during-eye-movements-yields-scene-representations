# Problem Definition

The task is to learn scene structure from active visual experience.

**Inputs.**
- A natural scene, 256 × 256 px, is explored by a scanpath of 7 fixations.
  Every scanpath starts at the image centre; later fixations follow a
  centre-biased, saliency-driven eye-movement model.
- Each fixation reveals a 91 px glimpse, represented by a frozen pretrained
  vision backbone embedding (ImageNet ResNet-50 avgpool, 2048-D).
- After each glimpse, the method also receives the saccade vector to the next
  fixation (displacement, in units of image width).

**Task.** After glimpse t, predict the embedding of glimpse t+1. The prediction
may use only glimpses 0..t and the saccades so far, including the upcoming one.

**What a good prediction does.** It should reflect the scene's structure rather
than the current glimpse. It should:
- be specific to the scene, ignoring what all glimpses have in common;
- point to the content at the location the eyes are about to land on, rather
  than elsewhere in the same scene;
- improve as more of the scene has been seen.

## Research Question

Can a model learn the co-occurrence, spatial arrangement and integration of
scene parts from sequential local views alone, using the temporal and
sensorimotor regularities of active vision, without labels?

## Why It Matters

Scene understanding depends on relations among parts, not only on isolated
object appearance. In the paper, representations learned this way align with
human visual cortex responses to natural scenes better than label- or
caption-trained controls. This benchmark measures the behavioural side of that
claim: does the predictor know what goes with what, and where?

## Success Criteria

On held-out scenes, success means three things:
- a high contrastive prediction margin: the prediction is closer to the true
  next glimpse than to other glimpses of the scanpath and of other scenes;
- a high margin late in the scanpath;
- correct spatial retrieval of the next glimpse among the scene's other glimpses.

All of this within a fixed model-size budget and on fixed training data.
