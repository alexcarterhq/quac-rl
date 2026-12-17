# QuAC · Quantile advantage conditioning

[Interactive experiment](https://alexcarterhq.github.io/quac-rl/) · [Equations](METHODS.md) · [Source audit](SOURCES.md) · [VLA adapter](INTEGRATION.md) · [Checkpoints and rollouts](https://github.com/alexcarterhq/quac-rl/releases/tag/v0.1.0)

**Can an offline policy extract better behavior from mixed demonstrations?** On a simulated two-link arm, changing one request from q = 0 to q = 0.9 increased throughput from 20.17 to 72.52 hits per simulated minute. A binary control did even better at 74.98. On Gymnasium Pendulum-v1, the higher request improved mean return by 41.68.

This is an **independent PyTorch reconstruction** of the method [Kevin Black called QuAC](https://x.com/kvablack/status/2133374822013092350) in [Physical Intelligence’s π1](https://www.pi.website/download/pi1.pdf#page=6). PI disclosed the inputs, intended endpoints and joint value learning. It has not publicly specified the exact rank estimator, label sampler or TD targets in the materials we could verify. This repository implements explicit hypotheses and controls. All measurements below come from small, state-based simulations. No PI weights, robot demonstrations or physical hardware were used.

## Follow-up · Testing the alternatives

**The original policy’s arm throughput and independently measured action rank both fell between q = 0.6 and 0.9.** Four alternative formulations improved both measures at every step of the 0, 0.3, 0.6, 0.9 sweep on all five arm seeds. They give different answers about the underlying algorithm. The new study adds 140 checkpoints, simulated continuations, sampling controls and a separate analysis of the authors’ videos. The original results below remain reproducible.

[Compare the learning rules](https://alexcarterhq.github.io/quac-rl/alternatives.html) · [Results and caveats](ALTERNATIVES.md) · [Full training replay](TRAINING_SUPPORT.md) · [New evidence](FOLLOWUP_EVIDENCE.md) · [Follow-up artifacts](https://github.com/alexcarterhq/quac-rl/releases/tag/v0.2.0)

## The idea

1. Estimate the reference policy’s V and Q with categorical heads during offline training. Both read the same state history as the policy. Only Q sees the action chunk.
2. Locate the chunk’s expected Q in a learned distribution over the reference actions’ expected values. This gives a state-relative rank r.
3. Use q = 0 on a random quarter of samples. For the rest, draw q uniformly below r and weight the policy loss by 2r. This corrects a sampling bias and lets an action train every request it satisfies. [Derivation and alternatives](METHODS.md)
4. Generate a chunk with a conditional flow. Changing q at inference requires no critic calls, search or online updates.

The experiments test this threshold interpretation. A direct rank label plus a special unconditional stream is a competing explanation. The [source audit](SOURCES.md) separates the evidence for each component from implementation choices.

## Results

Five paired training seeds per setting. Each seed has 512 reaching starts or 64 Pendulum starts. Each continuous model is evaluated at five requests with the same resets and flow noise. “Separate BC” trains a fresh actor with unconditional, unit-weight cloning throughout. Higher is better for both metrics.

| Task and metric | Separate BC | q = 0 | 0.3 | 0.6 | 0.9 | 0.99 |
|---|---:|---:|---:|---:|---:|---:|
| Reaching, hits/min | 17.53 | 20.17 | 62.65 | **74.11** | 72.52 | 71.10 |
| Reaching without IK features, hits/min | 12.99 | 17.43 | 56.50 | **67.67** | 67.48 | 66.03 |
| Reaching with sparse rewards, hits/min | 17.53 | 20.75 | 61.56 | **73.88** | 73.11 | 72.02 |
| Pendulum-v1, return | −313.29 | −309.37 | −288.91 | −278.37 | **−267.69** | −267.79 |

**The 0.9 comparison.** Relative to the same checkpoint at zero, the mean improvement was 52.35 hits/min on the time-cost arm (paired 95% t interval 47.12 to 57.58) and 41.68 return on Pendulum (14.71 to 68.65). The intervals describe five training seeds, with no multiplicity adjustment. The three arm rows vary one simulator. Rates charge failed episodes the full time limit and exclude reset and inference time.

**What the controls show**

| Time-cost arm | Request | Success | Hits/min |
|---|---:|---:|---:|
| Separate BC | 0 | 53.79% | 17.53 |
| QuAC reconstruction | 0 | 59.53% | 20.17 |
| Shuffled ranks | 0.9 | 53.20% | 17.21 |
| Return-distribution critic | 0.9 | 96.64% | 57.93 |
| Without rank correction | 0.9 | 99.96% | 72.08 |
| QuAC reconstruction | 0.9 | 100% | 72.52 |
| Midrank ties | 0.9 | 100% | 72.66 |
| Binary cutoff | positive | 100% | 74.98 |
| Direct fitted-rank label, exploratory | 0.9 | 100% | 79.99 |
| Noiseless controller from the data generator | — | 100% | 82.23 |

- The arm task saturates. The model recovers a useful controller already present in the data. It does not beat the noiseless guide. The binary policy beats the reconstruction at 0.9 by 2.46 hits/min across all five seeds (paired interval 1.21 to 3.71).
- The exploratory direct-label head is fast at 0.9 but falls to **5.43% success at zero**. Without the importance correction, zero reaches 12.27%. The reconstruction better preserves the unconditional behavior in these runs. It does not exactly match the separate clone.
- The learned percentile is imperfect. On held-out arm states the fitted V midrank and ranks from 128 sampled alternatives have mean absolute difference 0.121. About 3.3% versus 11.4% clear the 0.9 cutoff. This compares two estimators using the same learned Q. A request of 0.9 gives no guarantee about true optimality. [Diagnostics](results/diagnostics.json)
- PI’s [shirt-folding chart](https://x.com/aditya_oberai/status/2133371735357706497) indicates roughly 2.2× higher throughput. It is a different task and scale. Nothing here estimates real-world folding performance.

## Reproduce the study

The published runs used CPython 3.13.5, PyTorch 2.11.0, NumPy 2.4.4 and Gymnasium 1.4.0 on an Apple Silicon CPU. The implementation requires Python 3.10+ and has a small [package manifest](pyproject.toml). For the measured versions use [requirements-study.txt](requirements-study.txt) on a supported platform.

### Install and run a paired example

```bash
git clone https://github.com/alexcarterhq/quac-rl.git
cd quac-rl
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-study.txt
python -m pip install -e .
python -m unittest discover -s tests -v
python -m quac.benchmark --directory demo
```

The example trains one conditional model and a separate clone. It writes evaluation summaries, trajectories and weights under `demo/`. For a shorter smoke test add `--steps 50 --episodes 100 --tests 32`. Short runs do not reproduce the study.

### Replay the published models without training

From the repository root, download the [release archive](https://github.com/alexcarterhq/quac-rl/releases/download/v0.1.0/quac-cpu-v0.1.0.zip) and check its SHA-256 before extracting.

```bash
curl -fL -o quac-cpu-v0.1.0.zip https://github.com/alexcarterhq/quac-rl/releases/download/v0.1.0/quac-cpu-v0.1.0.zip
python -c "import hashlib, pathlib; assert hashlib.sha256(pathlib.Path('quac-cpu-v0.1.0.zip').read_bytes()).hexdigest() == '8140d4072288a87517018e11836315fb0514b2aff694d703791d4b4c992b991c'"
python -m zipfile -e quac-cpu-v0.1.0.zip published
python -m quac.replay --directory published/runs --run time-quac-0 --q 0.9
python -m quac.replay --directory published/runs --all
```

All **118,720** rollout records across 280 run/request evaluations matched after extracting and replaying the 75 checkpoints locally. This total includes repeated conditions on the same starts. Replay compares trajectories and metrics within numerical tolerances. Backend or package changes can alter trajectories, especially for long unstable rollouts. Checkpoints contain the inference model, normalization buffers and configuration. They are not training-resume snapshots.

### Retrain all models and regenerate the site data

```bash
python -m quac.suite --directory runs --workers 3
python -m quac.aggregate --directory runs --destination reproduced
python -m quac.diagnostics --directory runs --output reproduced/results/diagnostics.json
```

Reduce workers to 1 for a lower memory footprint. Use a fresh output directory. The suite trains 70 comparison models and five exploratory direct-rank models. The aggregator checks data digests, paired resets, condition coverage and recorded metrics. It writes five data files including `reproduced/docs/study.js`. To regenerate this checkout’s own page, use `--destination .` and inspect `docs/index.html`.

### Use your own data

```bash
python -m quac.fit transitions.npz policy.pt --support -1 0 --steps 3000
```

Use numeric arrays with the same leading dimension. Supply `obs` and `next_obs` shaped [N,D], normalized `actions` shaped [N,chunk,act_dim], `rewards` and `discounts` shaped [N]. Each reward is the within-chunk discounted sum. Discount is zero on termination, otherwise the discount through the chunk. Match support to your task’s cumulative return range. This command trains a state-feature policy. For a policy with a multimodal prefix, see the [PyTorch adapter and masking example](INTEGRATION.md).

```python
import torch
from quac.core import Agent

model = Agent.load("published/runs/time-quac-0.pt")
from quac.reach import generate
table = generate(seed=42, episodes=16, history=3, timing=True)
obs = torch.from_numpy(table["obs"][:4])
chunks = model.act(obs, q=0.9)  # [4, 2, 2], normalized velocities
```

## Audit files

- [Per-seed metrics](results/metrics.csv) and [all paired intervals](results/summary.json)
- [Episode records](results/episodes.csv.gz) and [settings, hashes and training logs](results/runs.jsonl)
- [Calibration and guide](results/diagnostics.json), [verification code](quac/replay.py) and [unit tests](tests)
- [Interactive replay and study tables](https://alexcarterhq.github.io/quac-rl/) and [full experimental protocol](METHODS.md)
