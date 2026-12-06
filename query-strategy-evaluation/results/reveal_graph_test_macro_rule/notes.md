# ReVeal graph test with the macro rule and the 500-node rule: notes

Same 300 functions as `../reveal_graph_test/` (same seed, 150 vulnerable and 150 clean). Run on
2026-12-06 on the department server. Two rules were applied (decided 2026-12-06):

1. The macros `_U_` and `TSRMLS_*` are removed from the code text before Joern parses it
   (27 of the 300 functions were changed).
2. A function is **usable** if its graph has at most 500 nodes (nodes with code and a line
   number). Larger graphs are excluded, as in the paper.

## Result

| | Without the macro rule (`../reveal_graph_test/`) | With the macro rule (this run) |
|---|---|---|
| Graphs built | 273 of 300 (91.0%) | **298 of 300 (99.3%)** |
| Usable (at most 500 nodes) | not counted | **264 of 300 (88.0%)** |

The 2 functions without a graph (sample numbers 150 and 204) are C++ code. They are dropped.

## What the 500-node rule does to the classes

| | In the sample | Graph built | Usable (at most 500 nodes) | Excluded as too big |
|---|---|---|---|---|
| Vulnerable | 150 | 149 | 121 | 28 (19% of the graphs) |
| Clean | 150 | 149 | 143 | 6 (4% of the graphs) |

Vulnerable functions are bigger, so the 500-node rule removes about five times more of them.
The share of vulnerable functions among the usable ones falls from 50% to 46% in this balanced
sample. In the full data (about 8.6% vulnerable after the cleaning) the share would fall too.
This is a rough view from 150 functions per class. The full run gives the real numbers.
The rule also keeps the data to small functions, which is a limit to write in the documentation.
