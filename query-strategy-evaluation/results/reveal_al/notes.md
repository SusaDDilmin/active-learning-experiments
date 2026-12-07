# ReVeal comparison on 6 strategies (first run: Random, Entropy, Margin; second run: Core-Set, BALD, BADGE)

The first run is described in the first part of this file. The second run (Core-Set, BALD, BADGE) is at the end, with a table of all six.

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

---

# Second run: Core-Set, BALD, BADGE (and all six together)

Run on 2026-12-07 on the department server (tmux `al_reveal2`, 02:47 to 04:46; 9 runs, 10 to 17 minutes of training each).
Same config as the first run (20 rounds of 200, start set 200 with 50 vulnerable forced, 70/10/20 split, 3 seeds; seed 0, 1, 2 give the same
split and start set as in the first run). One csv per run and one `*_queries.csv` per run, as before.
The numbers were made with a helper script (not saved in the repository; the aggregation script is a later step of the plan).

## All six strategies (test set, mean over 3 seeds; Margin has 1 seed)

| Strategy | AULC (mean PR-AUC of 21 scores) | PR-AUC at 4,200 labelled | F1 at 4,200 | ROC-AUC at 4,200 | Vulnerable in the labelled set at the end | Vulnerable share of the picks |
|---|---|---|---|---|---|---|
| Random | 0.236 ± 0.010 | 0.270 ± 0.008 | 0.335 | 0.767 | 347 | 7.1% |
| Entropy | 0.268 ± 0.016 | 0.347 ± 0.025 | 0.367 | 0.766 | 721 | 16.5% |
| Margin (1 seed) | 0.244 | 0.310 | 0.325 | 0.739 | 716 | 16.3% |
| Core-Set | 0.216 ± 0.011 | 0.279 ± 0.030 | 0.297 | 0.755 | 342 | 7.0% |
| **BALD** | **0.285 ± 0.009** | **0.388 ± 0.011** | 0.365 | 0.783 | 719 | 16.4% |
| BADGE | 0.262 ± 0.006 | 0.352 ± 0.008 | 0.364 | 0.786 | 623 | 14.0% |

(± is the spread over the seeds, population standard deviation of 3 values.) Selection time is small for all (0.4 s per round for Entropy and BALD, 0.8 s Core-Set, 1.1 s BADGE); training takes almost all the time.

PR-AUC by round (mean over 3 seeds):

| Round | Labelled | Random | Entropy | Core-Set | BALD | BADGE |
|---|---|---|---|---|---|---|
| 0 | 200 | 0.166 | 0.170 | 0.141 | 0.163 | 0.169 |
| 2 | 600 | 0.177 | 0.136 | 0.169 | 0.121 | 0.188 |
| 4 | 1,000 | 0.178 | 0.206 | 0.155 | 0.215 | 0.201 |
| 6 | 1,400 | 0.229 | 0.210 | 0.196 | 0.255 | 0.224 |
| 8 | 1,800 | 0.247 | 0.234 | 0.214 | 0.280 | 0.264 |
| 10 | 2,200 | 0.257 | 0.287 | 0.217 | 0.323 | 0.281 |
| 12 | 2,600 | 0.241 | 0.309 | 0.200 | 0.344 | 0.292 |
| 14 | 3,000 | 0.259 | 0.326 | 0.244 | 0.339 | 0.302 |
| 16 | 3,400 | 0.278 | 0.353 | 0.269 | 0.337 | 0.291 |
| 18 | 3,800 | 0.263 | 0.354 | 0.266 | 0.367 | 0.273 |
| 20 | 4,200 | 0.270 | 0.347 | 0.279 | 0.388 | 0.352 |

Per seed, final PR-AUC (seed 0 / 1 / 2): Random 0.262 / 0.281 / 0.267; Entropy 0.318 / 0.380 / 0.344; Core-Set 0.305 / 0.237 / 0.297; BALD 0.381 / 0.378 / 0.404; BADGE 0.343 / 0.353 / 0.361.
Per seed, AULC: Random 0.250 / 0.225 / 0.234; Entropy 0.246 / 0.285 / 0.273; Core-Set 0.211 / 0.206 / 0.232; BALD 0.272 / 0.290 / 0.293; BADGE 0.262 / 0.256 / 0.270.

## What can be said

- **BALD has the highest AULC and final PR-AUC.** Its AULC is higher than Entropy's in all 3 seeds. Its final PR-AUC is higher in 2 of 3 seeds (seed 1: 0.378 against 0.380, equal within the noise). The gap to Entropy (AULC +0.017, final +0.04) is about one to two times the spread over the seeds, so it is suggestive, not proven.
- **BADGE is close to Entropy** (AULC 0.262 against 0.268; final 0.352 against 0.347), with the smallest spread over the seeds. It finds fewer vulnerable functions (623 against 721) and has the best ROC-AUC (0.786, with BALD 0.783).
- **Core-Set does not help on this data.** Its AULC (0.216) is below Random (0.236), and its picks are 7.0% vulnerable, the same as Random: it adds no extra vulnerable functions. Its final score is as low as Random's (0.279 against 0.270), with one weak seed (0.237).
- **The strategies that choose uncertain functions (Entropy, BALD) are worse than Random at the start** (round 2: 0.136 and 0.121 against 0.177) and pass it at about 1,000 to 1,400 labelled functions. With few labels the model's uncertainty is not reliable. This is a known effect ("cold start"); here it is based on 3 seeds and noisy curves.
- **The vulnerable count follows the picture:** Entropy, Margin and BALD pick about 16% vulnerable functions (Random 7%), BADGE 14%, Core-Set 7%.
- **Entropy has a high PR-AUC but a ROC-AUC (0.766) no better than Random (0.767)**, while BALD and BADGE have 0.783 and 0.786. This is an observation, not explained yet.
- **BALD is not a copy of Entropy.** In round 1 (same start set and starting weights) BALD and Entropy chose the same function in only 5%, 14% and 4% of the 200 picks (seed 0, 1, 2). For comparison, Margin and Entropy (the same ranking in theory) agreed in 60% of the picks in round 1 (seed 0). So 60% is about the best agreement that GPU noise allows, and BALD's picks are clearly different. This does not support the worry in the plan that BALD may behave much like Entropy. (One seed pair for the 60%.)

## Limits

- 3 seeds, one dataset. No statistical test. Because of the GPU noise (about 0.01 to 0.015 PR-AUC between identical runs), small gaps (for example Entropy against BADGE) cannot be ranked.
- Margin has only 1 seed.
- The start set has more vulnerable functions (about 63 of 200) than a random start.
- The final score of BALD (0.388) is above the one check of a model trained on the whole pool (0.375, seed 0, an earlier check). This is within the noise, but it shows that 4,200 well-chosen labels already reach what 14,252 labels give.

---

# Third run: Uncertainty Herding

Run on 2026-12-07 on the department server (tmux `al_uherding`, started 05:24, 3 seeds, about 20 minutes per seed), with the code of commit `6373bea`.
Same config as the earlier runs. Uncertainty Herding settings: tau candidates 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8; ECE with 10 bins on the validation set;
sigma = the 10th percentile of the nearest-neighbour distances among the labelled functions; g not scaled.
Files: `uherding_seed<k>.csv` (with the extra columns `uh_tau`, `uh_ece`, `uh_sigma`, `uh_mean_similarity`) and `uherding_seed<k>_queries.csv`.
The first attempt (the paper's sigma rule and the first tau list; stopped after seed 0) is kept on the server only, in `results/uh_first_attempt/`.
Numbers made with `scripts/aggregate.py`.

| Strategy | AULC | PR-AUC at 4,200 | F1 | ROC-AUC | Vulnerable at the end | Vulnerable share of picks |
|---|---|---|---|---|---|---|
| Random | 0.236 ± 0.010 | 0.270 ± 0.008 | 0.335 | 0.767 | 347 | 7.1% |
| Entropy | 0.268 ± 0.016 | 0.347 ± 0.025 | 0.367 | 0.766 | 721 | 16.5% |
| Core-Set | 0.216 ± 0.011 | 0.279 ± 0.030 | 0.297 | 0.755 | 342 | 7.0% |
| BALD | 0.285 ± 0.009 | 0.388 ± 0.011 | 0.365 | 0.783 | 719 | 16.4% |
| BADGE | 0.262 ± 0.006 | 0.352 ± 0.008 | 0.364 | 0.786 | 623 | 14.0% |
| **Uncertainty Herding** | 0.256 ± 0.012 | 0.320 ± 0.021 | 0.323 | 0.767 | 566 | 12.6% |

Per seed (0 / 1 / 2): AULC 0.271 / 0.241 / 0.256; final PR-AUC 0.342 / 0.326 / 0.293.
Selection time: 1.8 s per round (the similarity matrix and the greedy choice).

## What can be said

- **Uncertainty Herding is in the middle.** AULC is above Random in all 3 seeds (0.271 / 0.241 / 0.256 against 0.250 / 0.225 / 0.234). It is below BALD in all 3 seeds and below Entropy on average (higher only in seed 0). It is close to BADGE (0.256 against 0.262), within the noise.
- **Its final PR-AUC (0.320) is the lowest of the uncertainty-based strategies** (Entropy 0.347, BADGE 0.352, BALD 0.388) but above Random (0.270). Its picks are 12.6% vulnerable: between Random (7%) and Entropy (16%).
- **Round 8 (1,800 labelled): the highest mean PR-AUC of all strategies (0.288).** The lead is small and the curves are noisy. It is below Random at round 2 (0.143 against 0.177), the same cold start as Entropy and BALD.
- **The kernel after the two fixes.** sigma 1.04 / 0.99 / 1.03 in round 0 and 0.64 / 0.68 / 0.67 near the end. Mean similarity of two pool functions: 0.014 to 0.018 in round 0 and about 0.002 at the end (first attempt: 0.0001 to 0.0003 in every round). So the kernel is about 10 times wider, but still narrow: most pairs of pool functions are not similar. tau was between 0.1 and 1.5 (mostly 0.5 to 1.0; tau rises with the number of labelled functions). Not tested: whether a wider sigma (a larger percentile) or another g would help.

## Limits

- 3 seeds, one dataset, GPU noise 0.01 to 0.015 PR-AUC. The ranking against BADGE and Entropy is not certain.
- Only one setting was tried (sigma percentile 10, tau list above). This is not a final verdict on the method.
- sigma was measured on random labelled sets when it was chosen (0.97 at 200 and 0.32 at 4,200 labelled). In the real run it was larger at the end (about 0.65), because the strategy picks different functions from random.

---

# Fourth run: AutoAL and the AutoAL control

Run on 2026-12-07 on the department server (tmux `al_autoal`, started 06:52, `autoal` and `autoal_equal`, seeds 0, 1, 2; the server was reached again at 11:01 and the run had finished with no errors), code of commit `d5c7383`.
`autoal` = AutoAL with our four candidates (Entropy, BALD, Core-Set, BADGE), FitNet, SearchNet (lr 1e-4, 50 epochs, lambda 10), votes of the top 10% on the pretend pool.
`autoal_equal` = the control: the same, but SearchNet is not trained (every weight 0.5, an equal mix).
Extra columns in the csv files: `autoal_w_<candidate>`, `autoal_v_<candidate>`, `autoal_sn_loss_start`, `autoal_sn_loss_end`, `autoal_overlap`, `autoal_fit_val_pr_auc`.

| Strategy | AULC | PR-AUC at 4,200 | F1 | ROC-AUC | Vulnerable at the end | Vulnerable share of picks |
|---|---|---|---|---|---|---|
| Random | 0.236 ± 0.010 | 0.270 ± 0.008 | 0.335 | 0.767 | 347 | 7.1% |
| Entropy | 0.268 ± 0.016 | 0.347 ± 0.025 | 0.367 | 0.766 | 721 | 16.5% |
| Core-Set | 0.216 ± 0.011 | 0.279 ± 0.030 | 0.297 | 0.755 | 342 | 7.0% |
| BALD | 0.285 ± 0.009 | 0.388 ± 0.011 | 0.365 | 0.783 | 719 | 16.4% |
| BADGE | 0.262 ± 0.006 | 0.352 ± 0.008 | 0.364 | 0.786 | 623 | 14.0% |
| Uncertainty Herding | 0.256 ± 0.012 | 0.320 ± 0.021 | 0.323 | 0.767 | 566 | 12.6% |
| **AutoAL** | **0.294 ± 0.011** | 0.374 ± 0.040 | 0.376 | 0.780 | 724 | 16.5% |
| AutoAL control (untrained SearchNet) | 0.277 ± 0.025 | 0.378 ± 0.049 | 0.385 | 0.773 | 701 | 16.0% |

Per seed (0 / 1 / 2): AutoAL AULC 0.286 / 0.286 / 0.310, final PR-AUC 0.405 / 0.318 / 0.400. Control AULC 0.245 / 0.284 / 0.304, final PR-AUC 0.323 / 0.369 / 0.442.
Time: selection about 32 s per round for AutoAL and 21 s for the control (BALD 0.4 s); training about 51 s per round (BALD 48 s). One run: about 29 minutes (BALD about 17).

## What can be said

- **AutoAL has the highest AULC of all strategies (0.294).** It is above BALD (0.285) in 2 of 3 seeds. The gap (0.009) is smaller than the spread over the seeds (0.011), so we cannot say that AutoAL beats BALD.
- **Its final PR-AUC (0.374) is below BALD (0.388) and has the largest spread (seed 1: 0.318; seeds 0 and 2: about 0.40).** It is above Entropy (0.347), BADGE (0.352) and Uncertainty Herding (0.320).
- **The control is about as good (AULC 0.277, final 0.378).** AutoAL is above the control in AULC in all 3 seeds, but by less than 0.01 in two of them, and the final PR-AUC is mixed (0.405 / 0.318 / 0.400 against 0.323 / 0.369 / 0.442). So we cannot show that the learning of SearchNet helps. The mix of the four candidates is about as good as its best candidate (BALD), not clearly better.
- **SearchNet moved the weights very little.** The mean weights of the chosen functions stayed between 0.48 and 0.53 in every round (Entropy 0.51, BALD 0.50, Core-Set 0.49, BADGE 0.50). The SearchNet loss fell in 87% of the rounds, but only by a tiny amount (mean -0.113 at the start and at the end). The overlap of its top 10% with the 10% of highest FitNet loss was 0.02 to 0.08 (control 0.03 to 0.05): no better than the equal mix.
- **The small differences still change the picks.** A function with more votes always wins. Among functions with the same number of votes, the small weight differences decide (the control chooses among them at random). In rounds 5 to 12, 77% of the AutoAL picks were voted for by Entropy (control 54%) and 13% by Core-Set (control 23%). So AutoAL leans a little towards Entropy and BALD and away from Core-Set, which fits our results that Core-Set does not help. (The tie-breaking explanation is our reading, not tested.)
- **FitNet is a weak helper:** validation PR-AUC about 0.17 in rounds 0 to 4, 0.25 in rounds 5 to 12 and 0.29 in rounds 13 to 19. Its losses are noisy, which limits what SearchNet can learn.
- **Cold start:** at round 2 (600 labelled) AutoAL has 0.167 (BALD 0.121, Entropy 0.136, Random 0.177).
- **AutoAL picks 16.5% vulnerable functions,** the same as Entropy and BALD.
- **Cost:** AutoAL needs about 1.7 times the time of BALD per run, and the selection is slow (about 32 s per round).

## Limits

- 3 seeds, one dataset, GPU noise 0.01 to 0.015 PR-AUC. The gaps between AutoAL, the control and BALD are inside the noise.
- AutoAL is "AutoAL over our four strategies" with our own SearchNet design, not the 7 candidates and the released code of the paper.
- lambda and the learning rate were set in a short test on seed 0 with diagnostics of SearchNet only (no test scores were used).

