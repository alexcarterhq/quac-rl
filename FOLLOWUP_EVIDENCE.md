# New evidence about the QuAC reconstruction

17 December 2026 · [Method tests](ALTERNATIVES.md) · [Original evidence](SOURCES.md) · [Quantitative records](results/followup/chart)

PI identifies the conditioning endpoints, joint value learning and distributional TD in [π1 §3.4](https://www.pi.website/download/pi1.pdf#page=6). [Kevin Black](https://x.com/kvablack/status/2133374822013092350) names QuAC. [Aditya Oberai](https://x.com/aditya_oberai/status/2133371731809280254) identifies history-conditioned time-to-completion prediction with instructions or image goals. Those sources constrain behavior more tightly than they constrain the estimator. I found no public PI implementation, label-generation formula, loss weights or gold-standard sample of per-action labels.

## 1. Three different performance comparisons

[Oberai’s five-task comparison](https://x.com/aditya_oberai/status/2133371729728974961) is easy to overlook because the plot is embedded in a video. These are the numbers printed above the bars. Counting each preview and video as one source prevents double counting.

| Task | BC per hour | RL per hour | Displayed n per bar | Ratio |
|---|---:|---:|---:|---:|
| Shirt folding | 79.6 | 130.7 | 72 | 1.64× |
| Pack controller | 23.9 | 61.2 | 20 | 2.56× |
| Office drawer | 34.0 | 39.4 | 15 | 1.16× |
| Object manipulation | 33.8 | 41.8 | 124 | 1.24× |
| Mobile sink | 43.4 | 48.6 | 20 | 1.12× |

The y axes differ. Checking bar tops against each panel’s labeled ticks recovers the printed values within 0.23 successes per hour. The bars and whiskers are stationary at frames 0, 180, 360, 540 and 719 of the 30 fps video. The first two panels have non-overlapping whiskers. Their meaning, pairing, exact BC protocol, RL quantile and exposure times are unspecified. No significance claim or pooled rate follows. [Coordinates](results/followup/chart/coordinates.csv) · [Tick centers](results/followup/chart/ticks.csv)

The [separate shirt-folding sweep](https://x.com/aditya_oberai/status/2133371735357706497) goes from about 50 to 109 successes per hour at 0 versus 0.9. [Figure 17](https://www.pi.website/download/pi1.pdf#page=18) has yet another comparison, from 44.8 with conditioning disabled at inference to 49.9 on the full short suite. Matching a single ratio in a different environment cannot select the algorithm.

## 2. Same recording, different goals

In [Oberai’s table-clearing display](https://x.com/aditya_oberai/status/2133371727514304953), one timeline has a whole task, four intermediate blocks and sixteen fine blocks. At corresponding positions the orange time-to-completion trace changes with the active instruction. Its vertical range also changes. Time is **displayed** in seconds. Internal normalization, discount and support are unknown.

I used the first frame’s strip edges and compared the change in the median vertical position of the strongest orange trace in two nine-column windows, 12 to 4 pixels before and 3 to 11 pixels after each boundary. Positive y points downward toward longer time estimates. The three shared boundaries are excluded from the first three comparison columns. Two controls use the midpoints of neighboring blocks.

| View and zero-based frame | Longer at fine-only boundary | At left midpoint | At right midpoint | At shared boundary |
|---|---:|---:|---:|---:|
| Overall, 0 | 2/12 | 1/12 | 2/12 | 1/3 |
| Intermediate, 439 | 4/12 | 1/12 | 0/12 | 3/3 |
| Fine, 878 | 12/12 | 1/12 | 1/12 | 3/3 |

Eight of the twelve changes reverse direction from the intermediate to fine display. Six still reverse by more than five pixels in both directions when shifting each edge independently by up to two pixels. Monotone rescaling of one fixed trace would preserve these directions. A second [example from Black](https://x.com/kvablack/status/2133374825028899314) has increases at 10/10 boundaries, though only six have all 18 measured columns. Color changes are not verified action labels or terminal flags.

**A countercheck.** I fitted a separate intercept and nonnegative slope to each predicted countdown in each view. One fine block at a time was excluded from fitting. The error below is the average of the 16 held-out mean absolute errors, in vertical pixels. Each predictor knows the visible boundaries. The measurement omits eight columns near each edge. Compare errors within a row.

| Display | Time to episode end | Time to coarse edge | Time to fine edge | Fraction of coarse block left | Fraction of fine block left |
|---|---:|---:|---:|---:|---:|
| Overall | **22.63** | 110.08 | 108.38 | 101.00 | 107.81 |
| Intermediate | **80.06** | 103.21 | 96.93 | 84.90 | 95.04 |
| Fine | 52.96 | 43.81 | **31.23** | 46.42 | 42.14 |

This favors a **goal-dependent critic**. A simple rule of always counting down to the next visible block also fails in the middle view. These are descriptive tests of an edited display. They do not give the training labels, reveal which plotted quantity is V or Q, or establish the frame rate of the original rollout. [Optional goal-window adapter](quac/windows.py) · [Integration limits](INTEGRATION.md#goal-windows-and-alternative-codes)

The saved numerical traces use full-frame columns 132 through 1631. The table plot search covers rows 1204–1739, Black’s plot 1036–1662. In OpenCV HSV units the orange mask has hue 10–38, value at least 120, saturation at least 110 and within 8 of a column’s maximum masked saturation. The median surviving y is used. The [measurement table](results/followup/chart/trace.csv) marks missing samples with an empty y field. Recompute the controls and clock fits from the numerical extract with the following commands.

```bash
python results/followup/chart/controls.py
python results/followup/clock_models.py
```

## 3. Which formulas have actual precedents?

| Source | What it supports | What it cannot establish |
|---|---|---|
| [RECAP §IV-A](https://arxiv.org/html/2511.14759v2#S4.SS1) and [Appendix A-F](https://arxiv.org/html/2511.14759v2#A1.SS6) | Behavior reference, 201 value bins, indicator dropout of 30%, task-specific thresholds. For T-shirts and shorts about 10% positive. The appendix says roughly 30% positive in pretraining, while the main text describes a 30th percentile. | A task-level fraction in a binary predecessor does not fix a conditional quantile in π1. Its empirical-return labels differ from π1’s TD training. |
| [π1 reference 101, §4.2](https://openreview.net/pdf?id=QDrG0ALevs#page=6) and [reference 102, §4](https://arxiv.org/html/2505.23458v1#S4) | The first uses a distinct presence indicator and 10% dropout. The second uses positive, negative and unconditional examples in a guidance approach. | π1 cites this line of research without adopting those label rules explicitly. |
| [qGDP §4, Eqs. 12–13](https://openreview.net/attachment?id=Pp8Kb4hejU&name=pdf#page=4) and [Table 5](https://openreview.net/attachment?id=Pp8Kb4hejU&name=pdf#page=13) | An unusually close independent precedent. It tests one rank interval versus choosing an exceeded quantile, with grids of 11 and 101 points. The discrete selection law motivates our exact finite test. | This separate ICLR submission uses IQL, a quantile network and diffusion. I found no evidence PI used or cited it. Only indexed excerpts were available for it and reference 101. |
| [π1 reference 106, §IV-A](https://arxiv.org/html/2605.00416v1#S4.SS1) | A state distribution over action values can supply a high bootstrap. | A bootstrap quantile changes the continuation being evaluated. It is independent of the requested policy quantile. |
| [Zhou’s profile](https://zhouzypaul.github.io/) and [Advantage Guidance Fig. 10](https://arxiv.org/html/2610.19783v1#A1.SS2) | The RECAP project lead subsequently studied alternatives at the same state. Compare state-specific and marginal calibration, including sampled actions. | No attribution of Advantage Guidance to π1 follows from the connection. |
| [Oberai’s profile](https://aober.ai/), [RQL](https://github.com/aoberai/rql/blob/229c956efb4494c2b9bb0bbddbd67b761c93f1cc/agents/rql.py#L252-L270), [TRL](https://github.com/aoberai/trl/blob/adfec6f2493146bca268f08feaf571765534cc03/agents/trl.py#L409-L418), [OpenPI](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L213-L230) | A target tracking coefficient of 0.005 in two related projects and ten default integration steps in RQL and OpenPI motivate sensitivity tests. | The projects share infrastructure and use different objectives. Timing of target updates can differ. |
| [Generative Value Classifier §4.3](https://arxiv.org/html/2610.22497v1) and [best-of-n order statistics](https://arxiv.org/pdf/2401.01879#page=3) | Distilling the maximum of several draws gives a smooth alternative to an explicit cutoff. | Mapping the requested q to the sample count is our hypothesis. |

## 4. How broad was the public search?

A local bibliography and repository inventory spanning 26 starting CSVs yielded 73,828 explicit URL occurrences and 69,156 distinct strings. Of these, 52,183 commit targets and 15,685 branch targets were mapped to recorded messages or subject lines using repository and revision identifiers. They overlap in 50,109 distinct Git object IDs across the combined set. A deeper text search covered 4,999 listed commits in 21 selected repositories, including 15,216 distinct smaller text blobs and 12 unique additional large notebooks. Other history was screened at metadata level. OpenPI quantile normalization and p90 latency statistics are unrelated to QuAC.

The remaining 1,288 document, repository and media links include page fragments and aliases. Some could only be checked by abstract, title, repository summary or media header. 47 LinkedIn pages and 17 media links were unavailable. The search does not support a claim of complete source-code review. The public release includes the technical evidence and aggregate coverage, omitting the personal profile inventory.
