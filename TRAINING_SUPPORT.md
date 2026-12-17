# Did the policy ever train at the request we tested?

[Compare the curves](https://alexcarterhq.github.io/quac-rl/alternatives.html) · [Study design](ALTERNATIVES.md) · [Per-run measurements](results/followup/support/requests.csv) · [What PI disclosed](FOLLOWUP_EVIDENCE.md)

**The shared-target policy looked strongest on Pendulum at 0.9, but the largest request it saw in training was 0.660.** A rising performance curve can come from extrapolating the policy beyond every example it saw. This is a reason to check training requests and weights directly when evaluating QuAC.

## What does a score of 0.9 mean?

Take a single logged action chunk in a fixed arm context. Simulate what happens if the reference policy takes over after that chunk. Compare the chunk with other actions drawn from that same policy in that same context. Three scores are plausible.

1. **Rank among actions** compares the chunk’s mean return to each alternative’s mean return. It asks what fraction of competing actions have lower expected value.
2. **Rank among outcomes** compares that same mean to all individual outcomes from the alternatives. It asks what fraction of realized outcomes are worse than the chunk’s average.
3. **Win probability** compares every sampled outcome for the chunk to every reference outcome and averages the wins.

All three scores give half credit for ties. The first two differ in whether each competing action’s outcomes are averaged before comparison. Even a perfectly fitted distribution over outcomes does not, in general, give a distribution over expected action values. Which one the label generator uses is still unknown.

### How often do the labels agree?

For the same 640 held-out arm contexts we scored the logged action independently of every trained network. The first run used 64 competing actions and 64 continuations per action. The second kept the logged actions and contexts but used fresh draws of 128 competitors and 256 continuations per action. All actions share the exogenous randomness of the continuation policy within a context. The win calculation uses the product of the two empirical distributions. The 640 contexts are sampled from trajectories and need not be independent.

| Draws | Rank among actions ≥ 0.9 | Rank among outcomes ≥ 0.9 | Both | Win probability ≥ 0.9 |
|---|---:|---:|---:|---:|
| [64 × 64](results/followup/support/formulas.csv) | 44 | 31 | 3 | 2 |
| [128 × 256](results/followup/support/refined.csv) | 47 | 35 | 5 | 2 |

The refined estimates differ by **0.187 on average in absolute value** between the first two rules. Splitting the 256 continuations into halves changes the individual scores by 0.028 and 0.026 on average. This measures sensitivity to continuation draws while keeping the competitors fixed.

Counting all ties as wins increases overlap to 136 of 184 and 175 selected actions. Counting none as wins lowers it to one of 22 and 34. Even allowing all possible tie conventions, 21 actions pass the first rule strictly and fail the second even with full credit, while 24 do the reverse. These 45 disagreements occur across all five seeds. The finite reference pool, stochastic continuation, timeouts and common draws still limit generalization.

### What the networks actually estimate

Below is mean absolute error on the original 64 × 64 sample. Each row uses deterministic midpoints for ties and the final online critic. For training, the actual EMA critic and its tie convention were preserved. Each column is a different target, so comparing entries down a column holds the question fixed.

| Fitted score | Rank among actions | Rank among outcomes | Win probability |
|---|---:|---:|---:|
| Original cutoff | .1131 | .2254 | .1620 |
| Smooth best-of-k | .1130 | .2245 | .1602 |
| Full returns | .1975 | .0698 | .1474 |
| Shared target | .1957 | .0651 | .1462 |
| Probability of winning | .1380 | .1438 | .0358 |

The shared-target model estimates its outcome-based score substantially better than its action-based score. Likewise, a good win-probability estimator has little reason to produce scores near 0.9 here. The choice of target matters even before discussing optimization.

## Every training update

I replayed five rules on two tasks and five seeds each, logging the score, actual request and multiplier on the actor loss at each training draw. All 50 runs reproduced the input hashes, original loss logs and every saved parameter and buffer exactly on the study machine. These are replays of existing runs. They add no independent seeds. The 150,000 updates contain 38.4 million draws with replacement, including the unconditional stream. Each row aggregates 3.84 million draws. High means q ≥ 0.9.

| Task | Rule | Maximum q | High requests | Updates with positive high weight | High weight share | Effective weighted count |
|---|---|---:|---:|---:|---:|---:|
| Arm | Original cutoff | 0.99895 | 4,534 | 3,395 | 0.2337% | 4,531.1 |
| Arm | Shared target | 0.98955 | 1,413 | 1,318 | 0.0674% | 1,412.4 |
| Arm | Full returns | 0.97778 | 833 | 796 | 0.0401% | 832.6 |
| Arm | Win probability | 0.93388 | 14 | 14 | 0.0007% | 14.0 |
| Arm | Smooth best-of-k | 0.99000 | 262,480 | 15,000 | 3.2960% | 19,099.3 |
| Pendulum | Original cutoff | 0.99827 | 33,833 | 8,976 | 1.2912% | 33,815.4 |
| Pendulum | Shared target | 0.65966 | 0 | 0 | 0.0000% | 0.0 |
| Pendulum | Full returns | 0.55558 | 0 | 0 | 0.0000% | 0.0 |
| Pendulum | Win probability | 0.54614 | 0 | 0 | 0.0000% | 0.0 |
| Pendulum | Smooth best-of-k | 0.99000 | 261,251 | 15,000 | 10.2143% | 52,660.3 |

The sampled arm logs for win probability contained zero scores at or above 0.9. The full replay found **14 high requests in 3.84 million draws**. Sparse logging can miss rare events. On Pendulum, the full replay confirmed zero such requests for all three models that raised warnings.

Weight share is the sum of high-request loss multipliers divided by the sum over all requests. The last column is the squared sum of high-request weights divided by the sum of their squares, a measure of weight concentration. It does not count independent samples or measure gradient magnitudes. The policy and critic change during training. A high maximum alone offers no guarantee of local support at a given state.

### What I would implement next

[PI’s technical report, §3.4](https://www.pi.website/download/pi1.pdf#page=6) describes comparing the quality of one action with other actions in the same situation. That language favors a distribution across actions as the reference. It gives weaker support to a distribution over individual outcomes. The paper leaves the exact score, tie handling and actor loss open.

For a reconstruction I would keep the **rank among expected action values** and an explicit unconditional stream. I would compare the corrected cutoff objective with smooth best-of-k weighting on that same critic. For the latter, we draw q independently and apply the weight k r^(k−1), where r is the estimated rank and k = 1/(1−q). At q = 0.9 this corresponds to the best of ten under ideal continuous ranks. That mapping is our own hypothesis. A weighted actor need not assign the measured quantile directly to its action, so this is an imperfect match to a literal label interpretation.

For behavioral testing I would prioritize the smooth variant. It improved arm throughput and independently measured rank in every seed across the four main requests. It also received meaningful training weight at high requests on both tasks. The original cutoff still achieved a better mean Pendulum return at 0.9. I would keep the shared-target model as a test of a different critic, with the extrapolation caveat above. Neither simulation identifies PI’s actual loss or predicts performance on robots.

## Reproduction

Install the study package and extract both [checkpoint archives](ALTERNATIVES.md#reproduction). Use the main branch containing this supplement. The commands below run at the repository root. The replay fails if the output CSV already exists or if a model differs from its archived weights. Exact equality may require the [original platform and versions](README.md#reproduce-the-study).

```bash
D=results/followup/support
python "$D/replay.py" --base published/runs --follow published/followup --out published/check-requests.csv
python "$D/formulas.py" --base published/runs --follow published/followup --rank-table results/followup/ranks.csv --out published/check-formulas.csv
python "$D/refine.py" --out published/check-refined.csv
for name in requests formulas refined
do
  cmp "$D/$name.csv" "published/check-$name.csv" || exit 1
done
python "$D/report.py"
```

The [report script](results/followup/support/report.py) checks the three training windows against every total and regenerates the website summary. The windows and thresholds in the raw table overlap. Select first = 1, last = 3000 and threshold = 0.9 for the main table.
