## ADDED Requirements

### Requirement: Ambiguity of complete command paths
The JD2 path study SHALL test whether both the initial observation and the entire action sequence matter, including after each nonterminal prefix.

#### Scenario: Assess a branching graph
- **WHEN** endpoint prediction is used to infer state dependence
- **THEN** the record reports acoustic separation relative to the tolerance, a shared operator across starts, start and action controls, and the number of uninformative or merging paths.
- **AND** reverse orderings that end at the same target are never counted as independent distinct outcomes.
