# QuAC evidence ledger

[Follow-up evidence](FOLLOWUP_EVIDENCE.md) adds five printed BC/RL comparisons, measurements at goal boundaries, and additional precedents for how labels might be assigned.

**Evidence checked 17 December 2026.** The citations below identify public claims, related methods and choices made in this repository. This is independent research. Neither the implementation nor these runs came from Physical Intelligence (PI).

## What PI has actually disclosed

| Question | Evidence | Consequence |
|---|---|---|
| What is QuAC? | [Kevin Black’s announcement](https://x.com/kvablack/status/2133374822013092350) and [follow-up](https://x.com/kvablack/status/2133374825028899314) | Black names the offline pretraining method. Judgments are specific to the action and the policy’s multimodal context. A generic progress score misses this distinction. |
| What is the architecture? | [π1 technical report, Figure 3 and §§3–3.4](https://www.pi.website/download/pi1.pdf#page=4) | Separate value and generation experts read a shared backbone cache. Advantages are computed during training. The policy sees a continuous condition. Figure 3 shows a p90 example alongside other metadata. It does not specify the setting used for every evaluation. |
| What is estimated? | [π1 §3.4](https://www.pi.website/download/pi1.pdf#page=6) | A reference-policy V and Q are learned alongside the policy using distributional temporal differences. Q is required to score actions. PI describes q = 0 as behavior cloning and q approaching 1 as increasingly selective behavior. The reference distribution and label formula are unspecified. |
| What about time and goals? | [Aditya Oberai’s thread](https://x.com/aditya_oberai/status/2133371727514304953), [TD details](https://x.com/aditya_oberai/status/2133371731809280254), [quality labels](https://x.com/aditya_oberai/status/2133371733390602700) | History-conditioned value prediction learns time to completion. Sources include robots, UMI and human data. Goals can be instructions or images. No units, task normalization, censoring rule, goal relabeling algorithm or source proportions are given. |
| Was the critic developed separately? | [Alexander Swerdlow](https://x.com/alexjswerdlow/status/2133374957833072908), [Oberai’s reply](https://x.com/aditya_oberai/status/2133375637637509480) and [Swerdlow’s CV](https://aswerdlow.com/Alexander-Swerdlow-CV.pdf#page=1) | Public credit connects prior distributional Q work at PI to this line of research. It cannot identify a specific loss, head size or bootstrap rule. The separate [Generative Value Classifier](https://arxiv.org/abs/2610.22497) paper is not evidence that π1 uses that classifier. |
| How much does it help? | [π1 Figure 17, §5.5](https://www.pi.website/download/pi1.pdf#page=18) and [launch ablations](https://www.pi.website/blog/pi1#pi1-ablations) | Full π1 achieved 49.9 successes/hour and 83.4% progress on the shorter suite. Setting q to zero at inference gave 44.8 and 79.2%. The differences are 5.1 successes/hour and 4.2 percentage points. The critic was present during training in both cases. The longer suite does not provide this ablation. |
| How broad is this claim? | [Black on evaluation scope](https://x.com/kvablack/status/2133337389351444551), [Oberai on future online RL](https://x.com/aditya_oberai/status/2133371736888611118), [Black’s closing post](https://x.com/kvablack/status/2133374827075600894) | The authors distinguish pretraining from challenge-task post-training and from future online work. This repository performs no online updates. |

### Shirt folding is a separate experiment

[Oberai’s plot and commentary](https://x.com/aditya_oberai/status/2133371735357706497) and [Black’s chart](https://x.com/kvablack/status/2133374822013092350) show the same curve. Treat it as one observation. The reported ratio is about **2.2×** and reflects both faster and more successful folding.

| q | Estimated folds/hour | Marker center in pixels (x, y) |
|---:|---:|---:|
| 0 | 50 | 194.5, 384.5 |
| 0.3 | 86 | 305.5, 293.5 |
| 0.6 | 97 | 416.5, 265.0 |
| 0.9 | 109 | 527.5, 235.0 |

Digitization of the 590 × 665 chart uses its top-left origin and the tick line centers for 0 and 160. Compute approximately 160 × (512.5 − y) / (512.5 − 105), then round. These are chart readings. Trial counts, dispersion, the exact trained models and subject-level measurements cannot be recovered from the plot. The short-suite comparison above uses different tasks.

### Which parts still require assumptions?

- The action comparison population, return support, estimator for the quantile or advantage, handling of ties, sampling density, threshold or label semantics, unconditional frequency and any guidance at inference.
- Temporal aggregation across action chunks, reward details for unsuccessful and interrupted demonstrations, treatment of human video without robot actions, task scaling, discount and bootstrapping.
- Whether the value distributions represent action scores, returns or both. Which gradients travel from the value expert. Target networks, update ratios, replay proportions and training schedules.
- Cache layout, expert sizes, optimization hyperparameters, actual training and evaluation data, released critic weights and a precise reference test. The [PI GitHub organization](https://github.com/Physical-Intelligence) and [OpenPI](https://github.com/Physical-Intelligence/openpi) did not yield a verified public QuAC implementation during this search.

## Sources used to make choices

| Reference | Used here | Limit |
|---|---|---|
| [RECAP §§V-B–D, Appendix A](https://arxiv.org/html/2511.14759v1) | Time costs, failure penalty and a way to recover an unconditional policy via dropout. | Our binary control uses a positive stream above the median and an unconditional stream. RECAP uses binary indicators and a distinct training recipe. |
| [Quantile Filtered Imitation Learning, §§3.1–3.2](https://arxiv.org/pdf/2112.00950#page=3) | Distinction between a distribution across actions of expected Q and a distribution of realized returns. A threshold policy provides a candidate interpretation of q. | A conceptual comparison. PI did not say it implemented QFIL. |
| [Learning while Deploying, §IV-A and Appendix A.1](https://arxiv.org/html/2605.00416v1) | Learn a distribution over action-value means with a categorical head and two-hot projection. | We bootstrap from a mean for the reference policy. LWD also studies optimistic quantile bootstraps. The bootstrap quantile and the policy request are different controls. |
| [A Distributional Perspective on RL](https://arxiv.org/abs/1707.06887) | Categorical projection of a shifted distribution in the returns ablation. | Our primary critic projects a scalar TD target. The choice between these two meanings of distributional TD is unresolved. |
| [π0 Appendix A](https://arxiv.org/html/2410.24164v1) and [OpenPI flow loss](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L190-L204) | Action flow time convention. | The shared backbone, denoiser and observation shapes in this project are much smaller. |
| [Knowledge Insulation](https://www.pi.website/research/knowledge_insulation) | Discrete action supervision trains state features. The continuous action expert reads detached features. | Our value gradient is also insulated. We use simple discrete bins and make no claim about π1’s tokenizer. |
| [Advantage Guidance](https://arxiv.org/html/2610.19783v1) | Alternative continuous conditioning based on a guided flow. | We found no confirmation that π1 uses a residual over a BC flow or imagined actions. |
| [Gymnasium Pendulum-v1](https://gymnasium.farama.org/environments/classic_control/pendulum/) and [time limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) | Unmodified environment, action bounds, raw evaluation reward, bootstrapping through time-limit truncation. | A generalization check on another control problem, unrelated to PI’s robot evaluations. |

See [METHODS.md](METHODS.md) for equations and alternative explanations, [INTEGRATION.md](INTEGRATION.md) for a multimodal adapter, and [results](results) for the measured simulations.
