# Paper's Method
# Method

The paper proposes Glimpse Prediction Networks (GPNs). A GPN receives the current glimpse embedding, an optional two-dimensional relative saccade vector, and an optional recurrent hidden state. The glimpse embedding and saccade vector are projected to equal-width feature spaces, concatenated, and passed through a three-layer LSTM. The LSTM output is normalized and projected to the embedding dimension to predict the next glimpse.

Training uses a contrastive next-glimpse objective. The prediction at each time step is the positive pair for the actual next glimpse embedding. Other glimpse embeddings from the same batch serve as negatives, excluding near-identical refixations. The paper studies a 2 by 2 design: recurrence on/off and saccade input on/off. The main proposed variant is recurrent and saccade-conditioned (`gpn_rs`), while `gpn_b` is the no-recurrence/no-saccade control.

The full paper evaluates both behavioral structure learning and representational alignment to Natural Scenes Dataset fMRI responses. This reproduction focuses first on the behavioral core claim because the public code's raw DeepGaze/NSD-ready HDF5 data is not directly bundled with the paper repository.
How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
