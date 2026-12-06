# ReVeal graph test: summary

Made by `datasets/reveal/graph_test.py`. Joern with our rewritten `graph-for-funcs.sc`.

## Result

- Functions in the sample: **300**
- Graphs built: **298** (99.3%)
- No graph (missing or empty): **2** (0.7%)
- Files where Joern found more than one method: 5 (the biggest method is used)
- **Usable** (graph built and at most 500 nodes): **264** (88.0%) - vulnerable 121, clean 143

## Time and memory

| Step | Status | Seconds | Peak memory (MB, cumulative max) |
|---|---|---|---|
| 1. joern-parse | ok | 4.2 | 1193 |
| 2. graph script | ok | 4.1 | 1379 |
| Total | | 8.3 | |

- Time per function (includes Joern start-up, so this is a rough upper bound): **0.03 s**
- Rough estimate for 22734 functions: **10 min**
- Rough estimate for 18169 functions: **8 min**

## Graph size (nodes that have code and a line number)

| Measure | Value |
|---|---|
| Median | 95 |
| 90th percentile | 533 |
| Largest | 3464 |
| More than 500 nodes (excluded) | 34 (11.4% of the graphs) |
| Median edges per graph | 333 |

| Label | Graphs | Median nodes | Largest |
|---|---|---|---|
| vulnerable | 149 | 154 | 3464 |
| clean | 149 | 50 | 955 |

## Functions without a graph

| idx | label | chars | methods found |
|---|---|---|---|
| 150 | 0 | 314 | 0 |
| 204 | 1 | 1668 | 0 |

