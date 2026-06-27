# Incremental Update Pseudocode

```text
Input:
  Existing graph G_t
  New course artifacts delta_R
  New private documents delta_P
  New learner events delta_T
  Instructor corrections delta_F

Output:
  Updated graph G_{t+1}

Procedure:
  1. Process new evidence units from delta_R and delta_P.
       segment, encode, assign concept candidates, and insert or merge nodes

  2. Update local relation neighborhoods.
       induce or recalibrate edges adjacent to changed concepts, documents, tasks, and errors

  3. Refresh learner-state summaries.
       update bounded recent-history features only from past events
       exclude future assessment labels

  4. Reweight affected edges.
       recalibrate concept-resource, concept-error, and repair-suggests relations

  5. Drift control.
       if local drift exceeds threshold:
         rebuild affected neighborhood
       else:
         preserve global graph and update local components only
```
