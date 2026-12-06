# ReVeal graph test: notes

Run on 2026-12-06 on the department server. Joern v2.0.329 and our rewritten
`graph-for-funcs.sc`. Sample: 300 functions (150 vulnerable, 150 clean, seed 42), taken after
dropping the function texts that have both labels. Numbers are in `summary.md`; one row per
function is in `per_function.csv`.

## Result in one line

273 of 300 functions (91.0%) got a graph. The whole run took about 8 seconds.

## Why 27 functions got no graph

The failures are not random. Joern's C parser does not know some macros and C++ syntax.

| Cause | Failed files | Notes |
|---|---|---|
| `_U_` (Wireshark macro for an unused parameter, as in `tvbuff_t * tvb _U_`) | 24 of 27 | All 24 sample functions that contain `_U_` failed. None of the 273 working functions has it. |
| `TSRMLS_DC` (PHP macro) | 1 | |
| C++ code in a `.c` file (references `&`, templates) | 2 | One of these also has `TSRMLS` or other C++ syntax; see the test below. |

## Test: remove the macros before parsing

Only the 27 failing files were tried again, in a scratch folder, with `_U_` and `TSRMLS_*` removed
from the text (`sed`). Result: **25 of 27 got a graph.** The 2 that still fail (sample numbers 150
and 204) are C++ code. So with this cleaning rule, 298 of 300 functions (99.3%) work.

This rule is not part of our pipeline yet. Dropping the macros changes the code text a little, so
it must be decided and written down before the real run.

## Other findings

- 5 files had more than one method. The script uses the biggest one.
- 33 of 273 graphs (12.1%) have more than 500 nodes. The paper excludes functions over 500 nodes.
- Vulnerable functions give bigger graphs: median 151 nodes, against 56 for clean ones.
  A model could use graph size as a shortcut. Keep this in mind for the Active Learning results.
- The time per function and the estimate for the full data (about 10 minutes for 22,734 functions)
  include Joern's start-up time, so they are rough.
