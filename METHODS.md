# Reconstructing quantile advantage conditioning

[Follow-up experiments](ALTERNATIVES.md) test the sampler, critic and alternative condition encodings, including a Monte Carlo check independent of the learned critic.

This is a falsifiable implementation of the public interface. PI’s [technical report, §3.4](https://www.pi.website/download/pi1.pdf#page=6) specifies joint reference-policy V and Q learning, a distributional TD loss, continuous advantage conditioning and the intended endpoints. [Oberai](https://x.com/aditya_oberai/status/2133371731809280254) identifies history and time to completion. The equations below are **our choices**. See the [evidence ledger](SOURCES.md) for alternatives and open questions.

## 1. What does a request for q mean?

Let h be the observed history and goal, a be an action chunk and β be the distribution that generated the offline data. We estimate a chunk’s expected return Q under continuation by β. For a fixed h, ranking Q(h,a) is equivalent to ranking A(h,a) = Q(h,a) − V(h), since the subtracted term is common to every candidate.

Draw a comparison action b from β at the same h. Define a randomized rank with an independent tie fraction U uniform on [0,1].

$$
r(h,a) = P_b[Q(h,b) < Q(h,a)] + U P_b[Q(h,b) = Q(h,a)].
$$

With an exact comparison distribution this spreads tied scores over their probability mass. In a state with 40% inferior actions and 60% equally good actions, the best group spans ranks 0.4 to 1. A fixed midrank would put every good action at 0.7. All q above 0.7 would then lack training examples at this state.

**Threshold hypothesis.** The desired conditional policy for 0 ≤ q < 1 is

$$
\pi_q(a\mid h) = \frac{\beta(a\mid h) P(r(h,a)\ge q\mid h,a)}{P(r\ge q\mid h)}.
$$

Zero accepts all behavior. With calibrated continuous ranks, a request of 0.9 keeps the best tenth of reference mass. In the ideal case, the expected Q of this tail cannot decrease as q increases. Approximation, actions outside the data, poor coverage and changes in the visited states can spoil this ordering. A conditional flow is free to extrapolate. At exactly 1 the continuous tail has zero mass. Although the neural network can be evaluated there, use q below 1 for the continuous policy. Binary mode uses 1 as a separate positive flag.

The precise conditional distribution is unknown. A model trained on exact rank with a special unconditional label is another interpretation. Without that special case, exact rank near zero selects the worst actions. Our exploratory `exact` variant keeps the unconditional stream.

## 2. A sampler with the required density

For each replay example, reserve probability 0.25 for q = 0 with weight 1. Otherwise sample u uniformly and set q = ur and w = 2r. A chunk of rank r belongs to all acceptance sets with q ≤ r. Drawing only from that interval has density 1/r. For an arbitrary policy loss L, at a fixed replay example,

$$
E_{u}[2r L(ur)] = 2\int_0^r L(q)\,dq.
$$

Consequently the joint loss at a fixed positive request is proportional to an unweighted average over eligible examples. The factor 2 balances the expected conditional loss when ranks are uniform. It does not change the optimal distribution separately for each q. For rank zero the conditional term has zero weight. The unconditional stream gives zero a distinct atom with an unbiased BC target.

Omitting r makes a low-ranked example matter more than a high-ranked one at the same q. This distinction is tested in [test_core.py](tests/test_core.py). The zero request shares parameters with other requests in the neural approximation. Its BC **target** does not ensure numerical equality to a separately trained BC model.

**Upper-tail coverage.** For ideal uniform ranks and the 25% unconditional mixture, the probability of actually drawing q ≥ x is 0.75(1 − x + x log x). At x = 0.9 this is only 0.388%. Even a high raw rank need not create a high request. The `tail90` column counts raw ranks ≥ 0.9 in four late training batches, before the conditional sampler. It is not the fraction of requests in that tail.

## 3. Reference values on logged transitions

The replay table contains a context h, planned action chunk a, discounted chunk reward R, discount d and next context h′. For k executed controls, R is the sum of discounted rewards within the chunk. Set d = 0 at a genuine terminal and otherwise γ raised to k. A time-limit truncation of a continuing process can bootstrap if the genuine last observation is available.

The two categorical heads share support z. Let m(p) be its expectation under probabilities p. A bar denotes an exponential moving average network. The default `action` critic trains by cross-entropy against two-hot projections Π onto adjacent support atoms.

$$
y_Q = \Pi\big(R + d\,m(\bar V(h'))\big), \qquad
y_V = \Pi\big(m(\bar Q(h,a))\big).
$$

Both targets are detached. Terminal targets collapse to the immediate reward. With adequate coverage, averaging the V targets over logged actions estimates the distribution of action-value means at h, and its first moment estimates value under the replay behavior. This design draws on [LWD §IV-A](https://arxiv.org/html/2605.00416v1) but uses the mean bootstrap. It does not optimize a maximal or optimistic backup. The Q head sees categorical one-step TD labels. It does **not** propagate a full multi-step return law in this variant.

For the `returns` comparison we project the full shifted distribution R + d·z with probabilities from the target next V, and fit V to the distribution output by the target current Q. That mixture includes randomness from future transitions and behavior. It generally differs from the distribution of expected action scores. Both heads remain categorical. [QFIL §3.1](https://arxiv.org/pdf/2112.00950#page=3) explains why the distinction matters.

**Implementation.** Estimate r by locating the current EMA Q mean in the current EMA V distribution. At support atom j, use the mass below j plus U times its mass. Linearly interpolate between neighboring CDF values for off-grid scores. Randomization is exact for calibrated on-grid mass. Interpolation is an approximation. Targets outside the support are clipped. Inspect your task’s return range before reusing the defaults.

For a controlled diagnostic, [diagnostics.py](quac/diagnostics.py) samples 128 comparison actions at each of 256 held-out contexts per training seed. It evaluates the learned Q on all of them and compares the empirical midrank to the fitted V midrank. This isolates the V approximation conditional on Q. It cannot prove the critic learned the true action ordering. The simulator’s behavior sampler is used only in this audit and offline data generation.

## 4. Training and inference

The small reference [agent](quac/core.py) concatenates standardized observations with a learned feature projection. The value heads see this common state without q. Only Q also sees the action. A token classifier uses q and the state to predict 11 bins per action component. Its supervised gradient learns the feature projection. The flow and value heads read detached state features. This is a compact analogue of [knowledge insulation](https://www.pi.website/research/knowledge_insulation). A separate [prefix adapter](INTEGRATION.md) reads projected keys and values and supports masking for integration with a larger model.

The conditioning features are q, q² and sin(πq). With noise ε sampled from a standard Gaussian, sample t = 0.001 + 0.999u^(2/3) for uniform u. This is the OpenPI noise convention with a Beta(1.5,1) draw. Predict velocity ε − a from x = (1 − t)a + tε, t, the condition and the state. Train with the following mean loss.

$$
L = L_{Q,\mathrm{CE}} + L_{V,\mathrm{CE}} +
E\left[w\left(L_{\mathrm{flow,MSE}}+L_{\mathrm{tokens,CE}}\right)\right].
$$

The four losses are optimized in one update. EMA parameters move 2% toward the online parameters after each step. At inference, integrate eight equal Euler steps from t = 1 toward 0 by subtracting velocity divided by eight. Clamp the final normalized action to [−1,1]. Neither value head is called. This is a state-based control model. There is no π1 language backbone, video loss or multimodal training corpus in the measured runs.

## 5. Comparison protocol

- Each run uses 3,000 updates, batches of 256, hidden width 96, AdamW with learning rate 0.0007, default betas and weight decay 0.01. CPU, float32, one PyTorch thread per worker. The optimizer, normalization statistics and random streams restart for each model. Training and evaluation data use disjoint random seeds.
- Training seeds 0 through 4 use data seeds 10000–10004, evaluation seeds 20000–20004 and flow noise seeds 30000–30004. Replay, initial conditions, minibatch draws and test noise are paired within tasks. Checkpoints are taken at the final step. Each continuous checkpoint is swept at 0, 0.3, 0.6, 0.9 and 0.99. The first four requests match the author chart. The 0.99 sweep tests an extreme regime.
- An exploratory pilot used seed 101 and 1,250 steps. It is excluded from the study. The initial 70-run comparison is supplemented by five exact-rank runs after seeing the other results. The guide and rank calibration are post hoc diagnostics.
- For each metric we report the arithmetic mean of five seed-level means or rates. Differences use per-seed pairing and descriptive pointwise 95% Student t intervals with four degrees of freedom. There is no multiple-testing adjustment. A zero-width interval at a ceiling cannot certify population performance. The individual rollout records are repeated evaluations under matched conditions.

### Two-link reaching

The [kinematic simulator](quac/reach.py) uses bounded joint velocity and no contacts. A hit occurs within 5.5 cm of a reachable target. Each action chunk plans two 100 ms controls before any feedback. Episodes end at the first hit or 24 steps. The replay mixture chooses a goal-directed controller 50%, reverse motion 25% and random commands 25% at each chunk, with independent Gaussian noise of standard deviation 0.09 and clipping. This is a synthetic problem with a useful expert already present. It is designed to make selection effects measurable.

Each seed has 4,000 offline episodes and 512 evaluation starts per condition. The model sees three consecutive observations at chunk boundaries, left-padded at reset. Each includes angles, goal, Cartesian displacement, analytic target-angle displacement, distance and time remaining. The time-cost task uses an undiscounted cost of one per elapsed step and an extra horizon on timeout, divided by 48 and negated. A hit at step k therefore has return −k/48 from reset. A timeout has return −1. Support is [−1,0] with 51 atoms. This is one time-to-completion surrogate.

The `noik` control removes the two analytic inverse-kinematics features from every policy and critic observation. The controller generating replay still has those features. The `sparse` control keeps the observations and pays one at the first hit with discount 0.97 and support [0,1]. These are variants of the same simulator. Throughput equals 600 times hits divided by total steps, charging failures the full horizon. It excludes reset and inference overhead. It has no direct physical comparison to shirt folding.

### Pendulum-v1

[Pendulum](quac/pendulum.py) uses unmodified Gymnasium dynamics, normalized torque commands, 200 offline episodes and 64 paired evaluation starts per seed. Replay chooses an energy-based controller, a PD controller or uniform random torque with probabilities 0.5, 0.2 and 0.3, adding normalized Gaussian noise of standard deviation 0.08. Input is the environment’s three state components. Each step is one chunk. The target uses native rewards, discount 0.97 and 201 atoms on [−550,0]. The continuing task bootstraps across time-limit truncation. Evaluation reports undiscounted return over 200 steps and fraction of observations within 0.2 radians of upright with absolute angular speed at most 1 radian/second.

### Controls and their interpretations

| Variant | Difference from default |
|---|---|
| `bc` | A fresh clone with q always zero and unit policy weights. Value heads still train for computational matching. Their outputs cannot affect actor updates. |
| `shuffle` | Shuffle rank assignments within each minibatch, breaking the link between the logged action and its rank. |
| `binary` | Keep the unconditional stream. Positive requests use only estimated ranks above one half, weighted by 2. No negative prompt. |
| `naive` | Remove the 2r importance correction. |
| `mid` | Use the deterministic midpoint for ties. |
| `returns` | Use full categorical return propagation as described above. |
| `exact` | Exploratory. Keep the unconditional stream, use exact estimated rank elsewhere and unit weights. With a continuous condition and finite networks, nearby low-rank samples can interfere with the BC endpoint. |
