# Which QuAC assumptions survived?

[Compare the curves](https://alexcarterhq.github.io/quac-rl/alternatives.html) · [Evidence and video measurements](FOLLOWUP_EVIDENCE.md) · [Per-seed data](results/followup) · [New checkpoints](https://github.com/alexcarterhq/quac-rl/releases/tag/v0.2.0)

**A high score at one request is weak evidence of fidelity.** The original reconstruction reached every arm target at both 0.6 and 0.9. Yet as the request went up, both throughput and the independently measured action rank fell. In contrast, four alternatives increased both measures at every step of the 0, 0.3, 0.6, 0.9 sweep in all five arm seeds. The alternatives disagree about what the critic predicts and how the actor is trained.

The [full training replay](TRAINING_SUPPORT.md) goes beyond the sampled logs below. The shared-target Pendulum model never trained above 0.660. Its strong performance at 0.9 therefore cannot validate that percentile interpretation.

## What I would use

For a **continuous threshold interpretation**, keep an explicit unconditional stream, draw a threshold and correct its sampling density. I would use the original distribution over expected action values as the primary comparator. The [label overlap analysis](TRAINING_SUPPORT.md#how-often-do-the-labels-agree) shows how much the interpretation changes if we substitute a full distribution of outcomes. Test that substitution with `shared`, subject to the [Pendulum support warning](#does-this-transfer-to-pendulum). It uses the same categorical TD target for both heads, keeps the reference continuation, recovers a smooth response on this arm and makes no optimistic backup assumption. The large caveat is that the percentile of a mean among realized returns need not measure where that action ranks among other actions. The command-line default remains unchanged to reproduce the original study.

For **smooth improvement without a hard cutoff**, prioritize `power` for the next behavioral comparison. It also passes the two arm ordering checks. It has weaker provenance and the mapping from q to selection pressure is invented here. The public evidence cannot decide between these families. These recommendations concern the next reproduction test, not deployment.

For **goal handling**, preserve the active instruction or image goal, history and time scale in the critic. Carry a parent goal through completion of an unrelated subgoal. Compare alternative terminal masks only with verified goal boundaries. The separate [plot audit](FOLLOWUP_EVIDENCE.md#2-same-recording-different-goals) supports goal dependence but cannot recover the training mask.

## Main checks

The study adds 65 arm and 75 Pendulum checkpoints. For each task and seed, offline input hashes, test seeds, evaluation noise and training budgets match the original study. The arm is a synthetic kinematic two-link system. Pendulum is Gymnasium's unmodified control environment. Both are state based. No PI weights or training data, image encoder or real hardware are involved.

### What q selects in the simulator

For each of 128 new logged contexts per seed we drew 64 alternatives from the known behavior mixture. We tried one generated candidate per policy and request with matched noise. Each first action chunk was followed by 64 simulations of the reference behavior. The guide recomputes from the changed state, with common exogenous controller choices and noise across candidates. We rank the **mean** time-cost returns with half credit for ties. The policy under evaluation controls only the initial chunk. Each request uses the same starting contexts. Neither the trained Q nor the guide's action distance grades it.

| Rule | Rank at 0 | At 0.3 | At 0.6 | At 0.9 | Arm hits/min at 0.9 | Seeds with increasing throughput |
|---|---:|---:|---:|---:|---:|---:|
| Original cutoff | .467 | .597 | .672 | .632 | 72.52 | 0/5 |
| Independent rejection | .468 | .590 | .667 | .632 | 72.06 | 0/5 |
| More upper-tail training | .468 | .592 | .678 | .665 | 75.33 | 2/5 |
| Batch calibration | .472 | .593 | .673 | .663 | 74.64 | 5/5 |
| Direct rank with null flag | .461 | .355 | .575 | .701 | 77.82 | 0/5 |
| Full returns | .470 | .511 | .559 | .605 | 57.93 | 5/5 |
| Shared TD target | .472 | .510 | .554 | .598 | 55.29 | 5/5 |
| Smooth best-of-k | .464 | .535 | .605 | .654 | 72.66 | 5/5 |
| Probability of winning | .457 | .527 | .629 | .706 | 77.07 | 5/5 |
| Shuffled scores | .471 | .471 | .471 | .469 | 17.21 | 0/5 |

- The original 0.6 to 0.9 rank change was −0.0393 (paired 95% t interval −0.0490 to −0.0296). The shared-target change was +0.0440 (+0.0385 to +0.0495). For the smooth alternative it was +0.0491 (+0.0379 to +0.0603).
- The logged action's mean rank was .485. A separately trained clone scored .469. Exact ties occur, especially at the timeout. The original 0.9 candidate's mean strict and inclusive bounds were .516 and .749. Its inclusive bound was below .9 in 59.7% of contexts. An instruction is not an achieved percentile.
- Comparing the **logged** action to its simulated midrank gives mean absolute error .113 with the original fitted CDF. Scoring 64 known behavior draws with the model’s Q gives .082. Substituting samples from a separate learned clone gives .139. Knowing the behavior generator is privileged. The known-sampler estimate also uses the same candidate pool as the simulator reference, so this advantage is not a clean estimator comparison. At training time none of the methods call this oracle.
- The original fitted CDF and the shared TD target trade off different properties. The latter's logged rank error is .196, although its cloning distribution is closer in the kernel diagnostic. A global rank histogram is insufficient. Batch calibration put 10.2% of logged scores above .9, with rank error .121 and only one seed increasing in measured rank at every step.
- The win-probability construction is especially deceptive. Across 13 logged minibatches per seed it recorded **zero of 16,640 scores** at or above .9 on the arm. This does not count all training batches. Its high-request behavior may depend on extrapolation. Its probability of winning is not a uniform rank.

[All rank diagnostics](results/followup/ranks.csv) include the absolute difference between estimates using the first and last 32 continuations, mean penalized time cost, upper and lower tie bounds, and a within-state squared kernel distance. The distance uses the unbiased two-sample MMD estimator on 16 policy and 16 reference chunks per context with a Gaussian kernel of bandwidth 0.5 in normalized action space. A finite-sample estimate can be negative. For calibration we use the final online heads with deterministic tie midpoints. Training uses EMA heads and its specified tie rule. The batch calibration diagnostic ranks a held-out batch of 128.

### Why a separate cloning code matters

The direct-label model trained to imitate at zero and to reproduce very poor actions at tiny positive ranks, using almost indistinguishable embeddings. Its zero-request success was 5.43%. Giving zero a separate feature recovered **48.52%**. But success at 0.3 fell to **0.12%**, and arm rank fell from .461 at 0 to .196 at .01. The model succeeded at 0.9 and reached 77.82 hits/min. A simple rank-as-label mapping solves a different problem from an increasingly selective lower bound. The separate flag fixes only part of the discrepancy. The observed shape is in tension with the [published shirt sweep](https://x.com/aditya_oberai/status/2133371735357706497), across different tasks.

### What the sampler alone can change

The [finite control](quac/identification.py) gives 10,000 equally likely actions known rewards equal to their midpoint ranks. The [101-cutoff grid](https://openreview.net/attachment?id=Pp8Kb4hejU&name=pdf#page=13) has endpoints .0001 and .9999. For a rank that passes K cutoffs, selecting one uniformly gives each label mass 1/K. At the lowest grid point the conditional mean is .1881, instead of .5. Multiplying by K gives .50005, equal to independently accepting all scores above .0001. One action has no eligible grid label. A separate unconditional code gives exactly .5. If the same code also receives the lowest conditional label, 25% unconditional sampling gives .4581. This is a test of the selection rule on an ideal grid. It does not reproduce the qGDP training system. [Exact calculations](results/followup/known_ranks.csv)

A separate [two-action test](results/followup/stochastic.csv) gives the risky action 1 with probability .4 and 0 otherwise, while the safe action always gives .5. The behavior chooses each half the time. The three score rules for the risky action are .25 among expected values, .30 for its mean against returns and .45 for its probability of beating a reference outcome including half ties. This gap exists with zero prediction error.

## Tested formulations

All changes are relative to the original [equations](METHODS.md). The default critic projects the mean bootstrap into Q and projects the current target Q mean into V. By default 25% of examples are kept unconditional. On other examples q = u r with uniform u, rank r and weight 2r. Sampling streams are still drawn for controls. All alternative implementations are in [core.py](quac/core.py) and [benchmark.py](quac/benchmark.py).

| CLI name | Change |
|---|---|
| `returns` | Categorical projection of reward plus discounted next V distribution for Q. V imitates the full target Q distribution. |
| `shared` | Q and V each fit that same shifted next-V distribution. V has no action input. Its marginal over actions can agree with the preceding target at a fixed point while finite updates differ. |
| `win` | Keep the returns backup. Replace the CDF of the mean by the probability that a return drawn from Q beats an independent draw from V, plus half ties. Compare directly with `returns`. |
| `optimistic` | Replace the mean continuation with the next V distribution's 90th percentile. This is a stress test of the reference policy assumption. |
| `pit` | Compute the original CDF first, then replace its output by the minibatch midrank. |
| `reject` | Draw q independently of r. Weight by twice the acceptance indicator. Conditional expectation matches the original corrected cutoff objective. |
| `signed` | Retain both sides of an independent threshold at unit weight. Rejected examples have a distinct feature. The accepted training mass is also smaller than in `reject`. |
| `marked` | Direct conditioning on r, with a separate feature for unconditional examples. The earlier `exact` version lacks that distinction. |
| `decile` | A binary positive flag above fitted .9 with weight 10, compared to the earlier `binary` cutoff .5 with weight 2. Fitted scores need not actually retain 10% or 50%. This differs from RECAP’s two-sided data and task-specific thresholds. |
| `logtail` | Set L = −log(1−r), q = 1−exp(−uL), weight L, avoiding the r = 1 singularity by one machine epsilon. |
| `power` | Draw q uniformly up to .99, set k = 1/(1−q) and weight by k times r raised to k−1. For integer k and continuous calibrated ranks, this distills the best of k independent draws. |
| `bins`, `drop`, `slow` | Independently change support size from 51 to 201 on the arm, cloning probability from .25 to .30, or target rate from .02 to .005. Pendulum already has 201 points. More bins also change head size and initialization. |

For `logtail` the proposal density below rank r is 1/[(1−q)L]. Weighting by L makes the density proportional to the same eligible behavior at any fixed q. For ideal uniform ranks the **weighted** conditional mass above q = .9 becomes 10% versus 1% for the original. The measured improvement in arm throughput there was 2.81 hits/min (paired interval 1.90 to 3.73), although the ranking reversal persisted. This is our own alternative sampler.

### Inference can change the apparent winner

The [inference controls](results/followup/guidance.csv) use the same weights, noise and resets. Guidance extrapolates from the unconditional velocity toward the requested velocity with coefficient β at every Euler step. The two-pass implementation costs extra inference compute outside the reported simulated time.

| Arm throughput at q = .9 | 8 steps | 10 steps | 8 steps, β = 1.5 | β = 2 | β = 2.5 |
|---|---:|---:|---:|---:|---:|
| Original | 72.52 | 72.17 | 77.35 | 77.79 | 76.99 |
| More upper-tail training | 75.33 | 75.01 | 79.72 | 80.08 | 79.34 |
| Keep rejected actions | 68.27 | 67.76 | 78.01 | 80.45 | 81.39 |
| Direct rank with null flag | 77.82 | 77.46 | 81.84 | 82.07 | 81.37 |
| Full returns | 57.93 | 57.34 | 68.69 | 73.69 | 76.36 |
| Smooth best-of-k | 72.66 | 72.24 | 78.47 | 80.06 | 80.21 |

[RECAP Appendix A-E](https://arxiv.org/html/2511.14759v2#A1.SS5) motivates this range. I found no confirmation of guidance at π1 inference. The fixed eight-step, β = 1 protocol remains the main comparison.

## Does this transfer to Pendulum?

Gymnasium Pendulum-v1 uses the same 64 initial states per seed across variants and no shaped evaluation rewards. Higher return is better. The table gives means across five paired seeds. The last column is the change from q = 0 to .9 on the **same** checkpoint, with a descriptive paired 95% t interval. The full [metrics file](results/followup/metrics.csv) includes every variant, including the binary controls and q = .99 stress test.

| Rule | q = 0 | .3 | .6 | .9 | Paired gain and interval |
|---|---:|---:|---:|---:|---:|
| Original | −309.37 | −288.91 | −278.37 | −267.69 | +41.68 [14.71, 68.65] |
| More upper-tail training | −301.72 | −283.80 | −270.77 | −263.12 | +38.59 [20.47, 56.71] |
| Smooth best-of-k | −314.80 | −301.82 | −295.33 | −287.18 | +27.62 [7.43, 47.80] |
| Full returns | −308.56 | −301.59 | −292.78 | −282.89 | +25.67 [13.60, 37.74] |
| Shared TD target | −297.90 | −274.16 | −255.85 | −244.49 | +53.41 [39.46, 67.36] |
| Probability of winning | −308.87 | −303.23 | −293.94 | −284.30 | +24.57 [14.01, 35.13] |
| Direct rank with null flag | −338.42 | −538.35 | −336.15 | −257.69 | +80.73 [24.09, 137.36] |
| Slower target update | −336.00 | −353.29 | −357.88 | −353.36 | −17.36 [−42.21, 7.50] |

**Training support changes the reading.** On Pendulum the full-return, shared-target and win-probability variants each have zero scores reaching .9 in the sampled 16,640 examples. Their actor requests are bounded by those scores. These results can reflect extrapolation, even though shared-target performance looks strong. For `power`, the request is drawn independently and support must also account for the weight. The [logged fractions](results/followup/runs.jsonl) and [derived counts](results/followup/metrics.csv) describe scores before sampling. They cannot tell us how many policy updates used a high request. Do not sum repeated counts across the five evaluation conditions.

**Selection rule and limitations.** Treat the published endpoint semantics, a reasonable cloning distribution and a rising response as separate criteria. If both arm checks must rise on every seed, the survivors are `returns`, `shared`, `win` and `power`. Of these, only `power` also avoids the zero observed high-score warning on both tasks. It raises expected ranks smoothly and remains a useful competing model. It draws the request independently and weights training examples by their rank. That conflicts with a literal reading of some author descriptions. None of these tests recovers PI’s code. They establish which interpretations produce which behaviors in these two simulations.

The sweep and the filter above are exploratory, chosen after inspecting earlier results. The comparison uses five seeds, reuses the original simulated datasets, and does not adjust intervals for multiple comparisons. The simulator supplies a strong controller in the data. The rank audit is post hoc, finite and affected by tied outcomes. The intervention curves in a different task are not target measurements for this experiment. Definitive discrimination requires paired PI scores, sampled conditions and weights for identical contexts with multiple candidate chunks, plus example V/Q targets around terminal and interrupted goals.

## Reproduction

Start with [the pinned study environment](README.md#reproduce-the-study). All commands run at the repository root. The two releases contain the original 75 and follow-up 140 inference checkpoints. Extract them into the same parent. The root directories inside the ZIPs are different.

The SHA-256 digest of `quac-cpu-v0.2.0.zip` is `1ae60935511d15d1c62eceb954649d6fb4b7cce51c56496dc7cae48d5005fce2`.

```bash
curl -fL -o quac-cpu-v0.1.0.zip https://github.com/alexcarterhq/quac-rl/releases/download/v0.1.0/quac-cpu-v0.1.0.zip
curl -fL -o quac-cpu-v0.2.0.zip https://github.com/alexcarterhq/quac-rl/releases/download/v0.2.0/quac-cpu-v0.2.0.zip
python -m zipfile -e quac-cpu-v0.1.0.zip published
python -m zipfile -e quac-cpu-v0.2.0.zip published
python -m unittest discover -s tests -v
python -m quac.replay --directory published/followup --followup
python -m quac.identification --out results/followup
python -m quac.guidance --base published/runs --follow published/followup --out results/followup/guidance.csv
python -m quac.policy_audit --base published/runs --follow published/followup --out results/followup/ranks.csv
python -m quac.summarize --base published/runs --follow published/followup
```

To regenerate checkpoints from scratch use fresh output directories. For one pair instead, use the last command independently. The optimization protocol stays at 3,000 updates, batch size 256, seeds 0–4 and one Torch CPU thread per worker.

```bash
python -m quac.suite --directory runs --workers 2
python -m quac.alternatives --directory followup --workers 2
python -m quac.benchmark --directory demo-followup --task time --variants quac shared power --seeds 0
```

There are 655 new run/request evaluations and 180,800 episode records. The guidance check uses another 510 settings, including duplicate anchor evaluations, on the original starts. Its 120 unguided eight-step checks must agree with the main tables. No totals imply independent real-world trials. The archived training runs store inference weights, metadata and rollouts. [Original study](METHODS.md) · [Implementation details](quac/alternatives.py)
