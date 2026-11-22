## ADDED Requirements

### Requirement: Frozen speech encoders on the JD2 voicing panel

The comparison SHALL use the same hash-verified JD2 waveforms and donor/target split as the MFCC voicing test, and record model revisions, frame alignment, and mean donor shifts before held evaluation.

#### Scenario: Direction and repeat controls on held bases

- **WHEN** the frozen donor shift is evaluated on a different place of articulation
- **THEN** the report includes identity and reversed-sign controls, both transfer directions, within-place reference, target repeat MSE, and the unchanged leading vowel, for each registered layer
- **AND** uncertainty resamples entire articulatory bases with their matched repeats
