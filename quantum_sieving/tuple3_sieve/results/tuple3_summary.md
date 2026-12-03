# 2-sieve vs 3-tuple sieve: measured calls (log2 slope per dimension)

| sieve | list size N | success | classical calls | quantum (Grover) | quantum (nested AA) |
|---|---|---|---|---|---|
| 2-sieve | 3.2·2^0.2075d | 100% | 2^0.459d | 2^0.354d | 2^0.354d |
| 3-sieve | 3.2·2^0.1887d | 100% | 2^0.489d | 2^0.402d | 2^0.391d |

Asymptotic references: classical 2-sieve 0.2925 (BDGL16) / AllPairs 0.415; classical 3-sieve 0.3383 (CL23);
quantum 3-sieve 0.3098 (CL23) -> 0.2846 (Engelberts et al. 2025). Small d is dominated by lower-order terms.
Per-run data: tuple3_vs_pair_runs.csv
