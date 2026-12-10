# ProtBench distributions

## Figure S1: acceptable-set size

| Bin | Core | Extension | Total |
|---|---|---|---|
| 1 | 16 | 0 | 16 |
| 2-5 | 26 | 3 | 29 |
| 6-20 | 23 | 4 | 27 |
| 21-100 | 25 | 1 | 26 |
| >100 | 18 | 2 | 20 |

## Figure S2: query length (words)

| Bin | Core | Extension | Total |
|---|---|---|---|
| 10-19 | 0 | 1 | 1 |
| 20-29 | 1 | 3 | 4 |
| 30-39 | 15 | 4 | 19 |
| 40-49 | 32 | 2 | 34 |
| 50-59 | 45 | 0 | 45 |
| 60-69 | 8 | 0 | 8 |
| 70-79 | 5 | 0 | 5 |
| 80-90 | 2 | 0 | 2 |

## Figure S3: seed chain length (residues)

| Bin | Core | Extension | Total |
|---|---|---|---|
| <50 | 6 | 1 | 7 |
| 50-99 | 34 | 1 | 35 |
| 100-149 | 28 | 6 | 34 |
| 150-199 | 23 | 1 | 24 |
| 200-249 | 13 | 1 | 14 |
| 250+ | 4 | 0 | 4 |

## Benchmark statistics

| Statistic | Value |
|---|---|
| Queries | 118 |
| Distinct anchor protein sets | 117 |
| Distinct source organisms | 47 |
| Most frequent organism | Homo sapiens (36) |
| Queries with |G(q)| <= 5 | 45 (38%) |
| Queries with |G(q)| >= 100 | 20 (17%) |
| Partner constraint: tolerated / required / excluded | 96 (81%) / 11 / 11 |
| State constraint (a state excluded) | 10 (8%) |
| Domain scoping | 26 (22%) |
| Query words: min / max / mean | 19 / 80 / 49 |
| Query words, mean: core / extension | 51 / 31 |
| Seed chain length: min / max / median | 20 / 462 / 124 |
| Seed chains under 220 residues | 113 |

Table S3 written to tableS3_queries.tex (108 core + 10 extension queries).
