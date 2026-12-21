## ADDED Requirements

### Requirement: Relative commands
The mechanical JD2 study SHALL specify actions as numeric displacements relative to the current controls, checked for admissibility and independent of phoneme identity.

#### Scenario: Sequential inference
- **WHEN** a two-step trajectory is predicted from audio
- **THEN** the operator sees the current estimated acoustic state and the next displacement, without a phone label, destination, trajectory identifier or true intermediate state
- **AND** the record reports unseen magnitudes, separation of all nodes, substitutions and transfer of the action effect.
