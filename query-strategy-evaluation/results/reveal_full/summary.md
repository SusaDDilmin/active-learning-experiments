# ReVeal graph build: summary

Made by `datasets/reveal/graph_test.py`. Joern with our rewritten `graph-for-funcs.sc`.

## Result

- Functions: **22032**
- Graphs built: **21425** (97.2%)
- No graph (missing or empty): **607** (2.8%)
- Files where Joern found more than one method: 581 (the biggest method is used)
- **Usable** (graph built and at most 500 nodes): **20361** (92.4%) - vulnerable 1528, clean 18833

## Time and memory

| Step | Seconds |
|---|---|
| joern-parse (all batches) | 243 |
| graph script (all batches) | 211 |
| Total of the Joern steps | 453 (7.6 min) |

- Batches: 45 of up to 500 functions
- Peak memory of one Joern process (largest over all runs): **1758 MB**
- Time per function: **0.021 s**

| Batch | Functions | joern-parse | s | graph script | s |
|---|---|---|---|---|---|
| 0 | 500 | ok | 4 | ok | 4 |
| 1 | 500 | ok | 5 | ok | 5 |
| 2 | 500 | ok | 5 | ok | 5 |
| 3 | 500 | ok | 6 | ok | 5 |
| 4 | 500 | ok | 5 | ok | 4 |
| 5 | 500 | ok | 6 | ok | 5 |
| 6 | 500 | ok | 6 | ok | 5 |
| 7 | 500 | ok | 6 | ok | 5 |
| 8 | 500 | ok | 5 | ok | 5 |
| 9 | 500 | ok | 5 | ok | 5 |
| 10 | 500 | ok | 7 | ok | 5 |
| 11 | 500 | ok | 5 | ok | 5 |
| 12 | 500 | ok | 5 | ok | 5 |
| 13 | 500 | ok | 6 | ok | 5 |
| 14 | 500 | ok | 5 | ok | 5 |
| 15 | 500 | ok | 5 | ok | 5 |
| 16 | 500 | ok | 5 | ok | 5 |
| 17 | 500 | ok | 5 | ok | 5 |
| 18 | 500 | ok | 5 | ok | 5 |
| 19 | 500 | ok | 5 | ok | 4 |
| 20 | 500 | ok | 5 | ok | 5 |
| 21 | 500 | ok | 5 | ok | 5 |
| 22 | 500 | ok | 6 | ok | 5 |
| 23 | 500 | ok | 6 | ok | 5 |
| 24 | 500 | ok | 5 | ok | 5 |
| 25 | 500 | ok | 6 | ok | 5 |
| 26 | 500 | ok | 5 | ok | 5 |
| 27 | 500 | ok | 5 | ok | 5 |
| 28 | 500 | ok | 6 | ok | 5 |
| 29 | 500 | ok | 6 | ok | 5 |
| 30 | 500 | ok | 5 | ok | 5 |
| 31 | 500 | ok | 5 | ok | 5 |
| 32 | 500 | ok | 5 | ok | 5 |
| 33 | 500 | ok | 7 | ok | 5 |
| 34 | 500 | ok | 5 | ok | 5 |
| 35 | 500 | ok | 7 | ok | 5 |
| 36 | 500 | ok | 5 | ok | 5 |
| 37 | 500 | ok | 6 | ok | 5 |
| 38 | 500 | ok | 6 | ok | 5 |
| 39 | 500 | ok | 7 | ok | 5 |
| 40 | 500 | ok | 5 | ok | 5 |
| 41 | 500 | ok | 6 | ok | 5 |
| 42 | 500 | ok | 5 | ok | 5 |
| 43 | 500 | ok | 5 | ok | 5 |
| 44 | 32 | ok | 2 | ok | 4 |

## Graph size (nodes that have code and a line number)

| Measure | Value |
|---|---|
| Median | 57 |
| 90th percentile | 310 |
| Largest | 17926 |
| More than 500 nodes (excluded) | 1064 (5.0% of the graphs) |
| Median edges per graph | 190 |

| Label | Functions | Graphs built | Usable | Excluded as too big | Median nodes | Largest |
|---|---|---|---|---|---|---|
| vulnerable | 1889 | 1851 | 1528 | 323 | 154 | 17926 |
| clean | 20143 | 19574 | 18833 | 741 | 53.0 | 17915 |

| Project | Functions | Graphs built | Usable |
|---|---|---|---|
| chrome | 4326 | 3989 | 3787 |
| debian | 17706 | 17436 | 16574 |

## Functions without a graph

607 in total; the full list is in `per_function.csv` (status `no_graph`). First 30:

| idx | label | chars | methods found |
|---|---|---|---|
| 2 | 0 | 1905 | 0 |
| 4 | 0 | 813 | 0 |
| 23 | 0 | 890 | 0 |
| 35 | 0 | 470 | 0 |
| 150 | 0 | 873 | 0 |
| 219 | 0 | 329 | 0 |
| 283 | 0 | 274 | 0 |
| 322 | 0 | 2525 | 0 |
| 349 | 0 | 501 | 0 |
| 397 | 0 | 348 | 0 |
| 420 | 0 | 1043 | 0 |
| 432 | 0 | 536 | 0 |
| 436 | 0 | 171 | 0 |
| 459 | 0 | 1966 | 0 |
| 490 | 0 | 129 | 0 |
| 531 | 0 | 817 | 0 |
| 584 | 0 | 364 | 0 |
| 635 | 0 | 940 | 0 |
| 696 | 0 | 491 | 0 |
| 850 | 0 | 725 | 0 |
| 922 | 0 | 668 | 0 |
| 979 | 0 | 412 | 0 |
| 983 | 0 | 1291 | 0 |
| 1004 | 0 | 1482 | 0 |
| 1015 | 0 | 826 | 0 |
| 1021 | 0 | 4133 | 0 |
| 1041 | 1 | 218 | 0 |
| 1098 | 0 | 399 | 0 |
| 1124 | 1 | 388 | 0 |
| 1152 | 0 | 876 | 0 |

