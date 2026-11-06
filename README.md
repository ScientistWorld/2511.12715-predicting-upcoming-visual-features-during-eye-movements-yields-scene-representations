# Predicting upcoming visual features during eye movements yields scene representations aligned with human visual cortex

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2511.12715"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2511.12715-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2511.12715](https://arxiv.org/abs/2511.12715) |
|:---|:---|
| **Domain** | Computational neuroscience / self-supervised computer vision |
| **TL;DR** | Active next-glimpse feature prediction can learn scene structure from fixation sequences and produce representations that match behavioral structure-learning claims. |

## Summary

This paper argues that predicting upcoming visual features during eye movements is a self-supervised route to scene representations aligned with human visual cortex. The implemented reproduction trains Glimpse Prediction Networks on COCO glimpse sequences and evaluates whether next-glimpse predictions learn co-occurrence, saccade-conditioned spatial specificity, and recurrent integration.

## Problem

Can a model learn useful scene representations from sequential local views alone, using the temporal and spatial regularities that arise during active visual exploration?

## Key results of the paper

- The reproduced GPN-RS variant improves over the no-recurrence/no-saccade control on next-glimpse cosine, spatial specificity, and temporal integration in the scaled COCO benchmark.
- The full 2 by 2 ablation grid is implemented: `gpn_b`, `gpn_s`, `gpn_r`, and `gpn_rs`.
- The current milestone is `core_claim_plus`; higher milestones would require adding NSD fMRI RSA or additional backbone comparisons.

## Run it

```bash
pip install sciworld
sw research 2511.12715 --mode innovate --agent claude-code
sw evaluate 2511.12715
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

