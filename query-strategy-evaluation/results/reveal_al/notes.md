# ReVeal first comparison: Random, Entropy, Margin

Run on 2026-12-07 on the department server (start 00:42, end about 02:26; the first 6 runs took about 12 to 15 minutes each).
Config: `config_used.toml` (20 rounds of 200, start set 200 with 50 vulnerable forced, 70/10/20 split, 3 seeds).
Runs: Random and Entropy with seeds 0, 1, 2; Margin with seed 0 only. One csv per run (scores per round) and one
`*_queries.csv` per run (which functions were chosen in which round, with their labels).
The numbers below were made with a helper script (not saved in the repository yet; the proper
aggregation script is a later step of the plan).

## Result (test set, 3 seeds, mean and spread over the seeds)

| Strategy | Seeds | AULC (mean PR-AUC over the 21 scores) | PR-AUC at 4,200 labelled | F1 at 4,200 labelled | Vulnerable in the labelled set at the end |
|---|---|---|---|---|---|
| Random | 3 | 0.236 ± 0.010 | 0.270 ± 0.008 | 0.335 ± 0.028 | 347 |
| Entropy | 3 | 0.268 ± 0.016 | 0.347 ± 0.025 | 0.367 ± 0.024 | 721 |
| Margin | 1 | 0.244 | 0.310 | 0.325 | 716 |

PR-AUC by round (mean over seeds):

| Round | Labelled | Random | Entropy |
|---|---|---|---|
| 0 | 200 | 0.166 | 0.170 |
| 4 | 1,000 | 0.178 | 0.206 |
| 8 | 1,800 | 0.247 | 0.234 |
| 12 | 2,600 | 0.241 | 0.309 |
| 16 | 3,400 | 0.278 | 0.353 |
| 20 | 4,200 | 0.270 | 0.347 |

For comparison, one training on the whole pool (14,252 labelled) gave PR-AUC 0.375 (seed 0, an earlier check).

## What can be said

- **Entropy is better than Random in all 3 seeds** at the end (PR-AUC 0.318 / 0.380 / 0.344 against 0.262 / 0.281 / 0.267). The advantage starts after about 2,000 labelled functions. Before that the curves are close.
- **Entropy fills the labelled set with vulnerable functions:** about 15% of its picks are vulnerable (seed 0), Random picks 7.7%, which is the base rate. At the end Entropy has 721 vulnerable functions in the labelled set and Random has 347. This is probably the main reason for the better score.
- With only 3 seeds, no statistical test was made. The result is consistent, but it is a small sample.

## Margin is not the same as Entropy in practice

For a binary label, Margin and Entropy rank the functions identically (tested on fixed probabilities). But the two runs of seed 0 chose
**different functions in all 20 rounds** (for example 121 of 200 the same in round 1, 21 of 200 in round 5).
Cause (most likely, not proven): the runs are **not exactly repeatable on the GPU**. Round 0 has the same split, the same start set and the same
starting weights in every run of seed 0, but its PR-AUC was 0.199 (Entropy), 0.176 (Margin) and 0.189 (Random). The small differences change
the probabilities, so the picks differ, and the differences grow over the rounds.
So the Margin run is in effect a second sample of Entropy for seed 0. Their scores are close (AULC 0.246 and 0.244, final PR-AUC 0.318 and 0.310), which is
what we expect when two strategies are the same. A difference of about 0.01 to 0.02 in PR-AUC is therefore noise.

## Limits

- Noise from the GPU (see above), 3 seeds, one dataset.
- The start set has more vulnerable functions (about 60 to 65 of 200) than a random start would.
- The validation set is fixed and fully labelled, which a real project would not have.
