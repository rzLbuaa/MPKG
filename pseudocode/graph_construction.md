# Graph Construction Pseudocode

```text
Input:
  Course artifacts R
  Private instructional documents P
  Concept ontology C
  Error templates E_template
  Learner traces T

Output:
  Typed weighted graph G = (V, E)

Procedure:
  1. Normalize artifacts by modality.
     - text: segment into 180--260 token spans with overlap
     - code: segment by function or 25--80 LOC block
     - slides: segment page-wise
     - video/audio: segment transcript and key-frame windows

  2. Create candidate evidence units.
     For each unit u:
       assign modality tag, source type, timestamp if available, and provenance metadata

  3. Extract candidate concepts and relations.
     For each unit u:
       compute semantic representation z_u
       match u to ontology concepts by lexical, semantic, and metadata signals
       retain concept assignment if score exceeds threshold or top-k rule

  4. Construct nodes.
       add Concept nodes from ontology C
       add Resource nodes from public course artifacts R
       add PrivateDocument nodes from P
       add Task nodes from assignments and question records
       add ErrorPattern nodes from compiler/runtime/error templates
       add LearnerState nodes from bounded trace summaries

  5. Construct typed edges.
       add prerequisite-of edges from curriculum order and expert rules
       add explains/demonstrates edges from resource-to-concept assignments
       add grounded-in edges from concept-to-private document links
       add depends-on edges from task-to-concept mappings
       add error-related-to and repair-suggests edges from debugging records
       add aligned-with edges for cross-modal evidence pairs

  6. Assign edge weights.
       combine structural evidence, semantic score, behavioural support, and pedagogical role
       normalize weights into [0, 1]

  7. Materialize graph and vector index.
       store typed graph in graph database
       store evidence embeddings in vector index
```
