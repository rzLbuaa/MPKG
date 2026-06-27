# Learner-Aware Retrieval and Evidence-Subgraph Induction

```text
Input:
  Query q
  Learner state summary s_u
  Typed course graph G
  Vector index I
  Evidence budget B = 8
  Connector path budget C = 4

Output:
  Evidence subgraph Z_star

Procedure:
  1. Semantic pre-retrieval.
       D0 = top-K0 evidence units from I by cosine similarity to q

  2. Anchor concept selection.
       map D0 and q to top-Ka concept anchors A(q)
       use query similarity, graph context, and learner-state match

  3. Local graph expansion.
       expand h-hop neighborhood around anchors A(q)
       collect candidate evidence nodes and short connector paths

  4. Candidate scoring.
       For each candidate z:
         score(z) = alpha * Sim(q, z)
                  + beta  * Topo(z, G)
                  + gamma * Learn(z, s_u)
                  + eta   * Ground(z)
       default weights:
         alpha = 0.35
         beta  = 0.25
         gamma = 0.25
         eta   = 0.15

  5. Diversity and budget control.
       rank candidates by score
       merge duplicates by provenance id
       retain at most B evidence units
       retain at most C connector paths

  6. Evidence-subgraph induction.
       induce Z_star from selected evidence nodes and connector paths
       preserve prerequisite, grounding, alignment, and repair-oriented relations
```
