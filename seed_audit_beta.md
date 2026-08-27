# beta-arm seed audit (from v2 results.csv, verified 2026-08-27)

Claim under review: main.tex sec:reversed —
  "On TwoRoom and PushT (expert data, good coverage) the effect is null
   *after seed averaging*"
and abstract/F1 — "~15x collapse on PushT" for +beta.

| env     | arm      | n | seeds |
|---------|----------|---|-------|
| pusht   | beta-10  | 6 | 1,2,3,4,5,42 |
| reacher | beta-10  | 4 | 1,2,3,42 |
| pusht   | beta-3   | 3 | 1,2,42 |
| pusht   | beta-20  | 2 | 1,42 |
| tworoom | beta-10  | 1 | 42 |
| tworoom | beta-3/-50/3 | 1 | 42 |
| cube    | ALL 6 beta arms | 1 | 42 |
| pusht   | beta10, beta50   | 1 | 42 |
| reacher | beta3/10/50/-3/-50 | 1 | 42 |

FINDINGS
1. "after seed averaging" is TRUE for PushT beta-10 (n=6) but FALSE for TwoRoom
   (n=1). The sentence as written implies both were seed-averaged.
2. cube has NO multi-seed beta cell at all (6/6 arms n=1).
3. The +beta side (the "~15x collapse" / dose-response monotonicity) rests almost
   entirely on n=1 cells: pusht beta10 n=1, beta50 n=1.
4. Earlier note: tworoom has NO 'beta0' row. Its beta=0 reference is fixed30
   (seeds 1,2,3 = 92/86/92). Do NOT use 63.3 as tworoom beta=0 — that is cube's.

ACTION
- Running now: tworoom beta=-10 and beta=0 (=fixed30 protocol, n_steps=30) seeds 1-4
  -> makes the TwoRoom expert-data null an n=5 vs n=5 paired claim.
- Still n=1 after this round: cube (blocked, needs ogbench/cube_single_expert and
  qz2 has no external network), and the whole +beta side.
- Until then sec:reversed must not say "after seed averaging" for TwoRoom, and the
  +beta dose-response should disclose n=1 at the extreme doses.
