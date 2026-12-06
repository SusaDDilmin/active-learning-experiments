# ReVeal full graph build: notes

Run on 2026-12-06 on the department server. Joern v2.0.329, our `graph-for-funcs.sc`.
Input: 22,032 functions (after dropping 702 rows whose text has both labels). The macros `_U_` and
`TSRMLS_*` were removed from 1,893 of them. Numbers are in `summary.md`; one row per function is in
`per_function.csv`.

## Result in one line

21,425 graphs (97.2%). After the 500-node rule, **20,361 functions are usable**: 1,528 vulnerable and
18,833 clean (7.5% vulnerable).

## What this means

- The whole build took 7.6 minutes in 45 batches of 500. No batch failed. The biggest Joern process used 1.8 GB.
- The 500-node rule removes 323 of 1,851 vulnerable graphs (17.5%) but only 741 of 19,574 clean graphs (3.8%).
  The usable data is therefore a little less vulnerable (7.5%) than the cleaned data (8.6%).
- Median graph size: vulnerable 154 nodes, clean 53 nodes. Graph size can be a shortcut for a model.
- 607 functions have no graph (38 vulnerable, 569 clean). The causes were not checked one by one.
  In the 300-function test, the remaining failures were C++ code in `.c` files.
- The graphs (`graphs.json`, 1.8 GB) stay on the server and are not in git. The CPG files were deleted after each batch.
