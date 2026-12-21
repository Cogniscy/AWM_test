## ADDED Requirements

### Requirement: Replacement of the transition operator

The representation transfer run SHALL freeze adapted features before training a fresh operator on independent blocks. Physical probes SHALL be excluded from all prediction inputs.

#### Scenario: Assess transfer
- **WHEN** transfer of training constraints into a representation is evaluated
- **THEN** comparisons pair the same architecture with and without constraints under independently initialized rule-free heads, with predictions sealed before evaluation targets.
