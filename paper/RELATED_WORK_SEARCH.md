# Prior work on predicting the acoustic effects of actions

Search note, 26 December 2026. Targeted review for the English manuscript. This is a working bibliography, not a systematic review or evidence of priority.

## Closest speech experiment

[Shitov et al. (2023), Deep Reinforcement Learning for Articulatory Synthesis in a Vowel-to-Vowel Imitation Task, Sensors, Fig. 5](https://www.mdpi.com/1424-8220/23/7/3437). The acoustic branch predicts a 16-dimensional embedding from the current acoustic embedding, the 23-dimensional VocalTractLab state and the action increments. The learned forward model trains a policy for vowel imitation. This is a direct precedent for predicting the next acoustic embedding under an articulatory action. The key distinction is access to the initial tract configuration.

## Comparisons by experimental question

| Question | Primary source | Relevant method and boundary |
|---|---|---|
| Can an audio state and an action predict another audio state? | [Wang, Fang & LeCun, Music-JEPA, §4.3, preprint (2026)](https://arxiv.org/html/2607.22000v1#S4.SS3) | Conditions piano sound prediction on instrument controls. Perturbs the initial state, action and target to measure sensitivity. The controls describe an instrument and the encoder is trained for this task. |
| Can operators learned separately compose? | [Serval, When Do Composition Errors Change Decisions?, preprint (2026)](https://arxiv.org/abs/2611.38023) | Composes learned transformations on frozen visual representations. Compares training on initial and transformed states and tests the consequences of order errors. Our independent coordinate shifts commute, so different orders with the same endpoint cannot count as distinct choices. |
| Does the predictor use its conditioning signal? | [Nguyen et al., Arti-JEPA, Appendix E, Table 20, preprint (2026)](https://arxiv.org/html/2609.09757v1#A5) | Predicts future vocal tract MRI embeddings from initial frames and audio. Shuffling audio barely changes the error. This motivates input substitutions even when predictions look accurate. Audio is the condition here and MRI is the target. |
| What does latent retrieval measure? | [Kipf, van der Pol & Welling, Contrastive Learning of Structured World Models, ICLR (2020)](https://arxiv.org/pdf/1911.12247#page=6) | Ranks candidate states by distance to a predicted representation after actions. Our complementary test compares both steps to a repeat-derived distance tolerance. |
| How can a speech controller predict sensory feedback? | [Parrell et al., FACTS, PLOS Computational Biology (2019)](https://doi.org/10.1371/journal.pcbi.1007321) | Predicts tract state and sensory feedback from an internal state estimate and motor commands. Feedback corrects the estimate. Our second step receives no new observation. |
| Can forward and inverse mappings develop together? | [Georges et al., Repeat after me (2022)](https://arxiv.org/abs/2204.02269) and [Decode, Move and Speak! (2024), experiment 2](https://aclanthology.org/2024.cl-4.5/) | Learns articulatory and acoustic mappings through vocal imitation with a synthesizer. Especially relevant to a subsequent study of representation learning. |

## Proposed positioning for Related Work

Prior work has predicted acoustic embeddings from vocal tract state, acoustic observations and motor commands (Shitov et al., 2023). We ask how far the current acoustic embedding alone can serve as the state when the command is given. We withhold a pair of articulatory controls during training and feed the first predicted embedding into the second transition. We evaluate candidate ranking alongside a separate requirement that both predicted states fall within a tolerance estimated from repeated synthesis.

This combination was not identified in the papers reviewed here. The evidence supports a specific evaluation protocol. It does not establish that no speech world model exists or that the encoder alone causes the observed errors.

## Proposed control for the next run

Hold the target embedding, examples, optimization budget and tests fixed. Compare initial inputs (1) sound and command, (2) tract coordinates and command, (3) sound, tract coordinates and command. A separate diagnostic can provide the true intermediate coordinates. Keep this condition distinct from autonomous prediction. Compare continuous endpoint errors as well as thresholded success, since the current strict score is near zero. Improvement with coordinates would show that the tested predictor benefits from extra state information. It would leave open whether the same information is recoverable from sound with another readout.

## Search coverage

Searched for speech motor forward models, vocal imitation with VocalTractLab, action-conditioned audio prediction, latent retrieval, and composition of learned operators on frozen representations. Followed primary articles and preprints to identify inputs, targets and controls. The 2026 preprints should be checked for revised versions before submission. The search did not exhaust the literature on regularization by algebraic identities.
