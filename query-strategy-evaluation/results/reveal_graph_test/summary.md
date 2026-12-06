# ReVeal graph test: summary

Made by `datasets/reveal/graph_test.py`. Joern with our rewritten `graph-for-funcs.sc`.

## Result

- Functions in the sample: **300**
- Graphs built: **273** (91.0%)
- No graph (missing or empty): **27** (9.0%)
- Files where Joern found more than one method: 5 (the biggest method is used)

## Time and memory

| Step | Status | Seconds | Peak memory (MB, cumulative max) |
|---|---|---|---|
| 1. joern-parse | ok | 4.0 | 940 |
| 2. graph script | ok | 4.0 | 1113 |
| Total | | 8.0 | |

- Time per function (includes Joern start-up, so this is a rough upper bound): **0.03 s**
- Rough estimate for 22734 functions: **10 min**
- Rough estimate for 18169 functions: **8 min**

## Graph size (nodes that have code and a line number)

| Measure | Value |
|---|---|
| Median | 97 |
| 90th percentile | 535 |
| Largest | 3464 |
| More than 500 nodes | 33 (12.1% of the graphs) |
| Median edges per graph | 346 |

| Label | Graphs | Median nodes | Largest |
|---|---|---|---|
| vulnerable | 139 | 151 | 3464 |
| clean | 134 | 56.0 | 734 |

## Functions without a graph

| idx | label | chars | methods found |
|---|---|---|---|
| 2 | 0 | 279 | 0 |
| 14 | 1 | 2982 | 0 |
| 18 | 0 | 294 | 0 |
| 19 | 0 | 276 | 0 |
| 23 | 0 | 297 | 0 |
| 26 | 0 | 665 | 0 |
| 62 | 0 | 470 | 0 |
| 67 | 1 | 509 | 0 |
| 70 | 0 | 312 | 0 |
| 72 | 1 | 467 | 0 |
| 82 | 0 | 324 | 0 |
| 100 | 0 | 342 | 0 |
| 110 | 1 | 700 | 0 |
| 121 | 1 | 1500 | 0 |
| 142 | 1 | 3411 | 0 |
| 148 | 0 | 8941 | 0 |
| 149 | 0 | 318 | 0 |
| 150 | 0 | 314 | 0 |
| 154 | 0 | 285 | 0 |
| 198 | 0 | 2354 | 0 |
| 204 | 1 | 1668 | 0 |
| 240 | 0 | 285 | 0 |
| 255 | 1 | 3783 | 0 |
| 267 | 1 | 3542 | 0 |
| 274 | 0 | 327 | 0 |
| 286 | 1 | 2400 | 0 |
| 297 | 1 | 390 | 0 |

