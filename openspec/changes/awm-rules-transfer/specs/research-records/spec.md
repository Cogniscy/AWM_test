## ADDED Requirements

### Requirement: Independent JD2 rule evaluation

The transfer evaluation SHALL freeze predictions for every route, operator and input before rendering evaluation targets. It SHALL distinguish endpoint error from agreement of action orders.

#### Scenario: Assess longer compositions
- **WHEN** a fixed endpoint is reached by different numbers of movements
- **THEN** the report compares the same physical blocks and states which intermediate geometries were admissible.
