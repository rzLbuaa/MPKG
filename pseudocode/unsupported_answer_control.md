# Unsupported-Answer Control

```text
Input:
  Query q
  Candidate response y_hat
  Evidence subgraph Z_star
  Task policy P_task

Output:
  Controlled response y

Procedure:
  1. Decompose y_hat into atomic claims.
       Claims include concept definitions, causal statements, debugging suggestions,
       repair hints, and source-specific assertions.

  2. For each claim c:
       find supporting evidence unit or connector path in Z_star
       if support exists:
         retain c
       else if insufficient-evidence fallback is allowed:
         replace c with bounded insufficient-evidence statement
       else:
         remove c

  3. Apply task policy.
       if task is debugging and solution release is not permitted:
         suppress complete corrected source code
         retain symptom, likely conceptual cause, minimal hint, and evidence-linked explanation

  4. Return controlled response y.
```
