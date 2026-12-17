# Connect a policy's state cache to QuAC

[QuACExpert](quac/expert.py) reads an existing state prefix and supplies one
conditioning value and one training weight per logged action chunk. The
control benchmarks use the compact state encoder in [core.py](quac/core.py).
The attention interface here has synthetic tensor tests only. It contains no
PI weights and has not been evaluated on a pretrained VLA or a physical robot.

## What the adapter assumes

[π1 §3](https://www.pi.website/download/pi1.pdf#page=5) describes separate
experts reading a backbone KV cache. [§3.4](https://www.pi.website/download/pi1.pdf#page=6)
describes joint distributional V and Q training and a continuous policy
condition. This implementation chooses a single cross-attention readout,
detached keys and values, and an exponential moving average (EMA) of the
readout. Those choices are reconstruction assumptions. See also
[Knowledge Insulation](https://www.pi.website/research/knowledge_insulation)
and [Mixture-of-Transformers](https://arxiv.org/abs/2411.04996).

* Supply projected keys and values shaped `[B,L,D]`, with contiguous head
  blocks along D. For a cache shaped `[B,H,L,K]`, use
  `x.transpose(1, 2).flatten(2)`, `heads=H` and `obs_dim=H*K`. Match the
  actual KV head count. The adapter assumes compatible key and query bases.
  A rotary, grouped-query or layer-specific backbone may need its own
  position handling and projections. This single readout cannot reproduce
  full layer-by-layer expert attention.
* `Prefix.valid` is boolean `[B,L]`. True means visible. Optional `end` is
  an integer vector of exclusive sequence boundaries. Use the same task
  context, past observations and state history available to the policy.
  Exclude the assigned quantile, logged action, outcome and all future
  tokens. A mask cannot repair features that already attended to those
  tokens in the backbone. For packed episodes isolate the correct example
  in the backbone and in this mask.
* The learned V query sees state only. A second query embeds the recorded
  chunk for Q. Each attends independently over the same visible tokens.
  Both produce categorical logits over the same support. Critic gradients
  stop at the cache and recorded action. Only the readout has EMA weights.
  If the backbone changes, refresh its caches or manage a target encoder
  separately.

## Training step

Here is the reaching study's time-cost convention for a 24-step task. Each
step costs one unit. A failed timeout adds another 24 units. Division by 48
keeps a full undiscounted return in `[-1, 0]`. This is a task-specific
choice. For other tasks pass their own chunked rewards, discounts and support.

The example assumes a CPU policy. Put the expert, caches and batch on the
same device before constructing the optimizer. The caller supplies a
`policy_loss` function returning **one loss per example**, shaped `[B]`,
with the supplied quantile applied to the policy. It can combine flow
matching and discrete action losses before weighting.

```python
import torch
from quac.core import Config
from quac.expert import Prefix, QuACExpert

cfg = Config(obs_dim=512, chunk=2, act_dim=2, low=-1.0, high=0.0, atoms=51)
expert = QuACExpert(cfg, heads=8)

def make_optimizer(policy):
    return torch.optim.AdamW(
        [*policy.parameters(), *expert.online.parameters()], lr=cfg.lr
    )

def step(optimizer, policy_loss, state_kv, next_kv, action, elapsed, hit, timeout):
    # Each cache tuple holds keys, values, valid and optionally end.
    now = Prefix(*state_kv)
    later = Prefix(*next_kv)
    # elapsed counts executed steps in this chunk. hit and timeout are bool [B].
    reward = -(elapsed.float() + 24 * timeout.float()) / 48
    discount = (~(hit | timeout)).float()
    out = expert.losses(now, later, action, reward, discount)
    actor = policy_loss(now, action, out.condition)
    if actor.shape != out.weight.shape:
        raise ValueError("Reduce the action loss to [B] before weighting")
    loss = out.loss + (out.weight * actor).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    expert.update_ema()
    return loss.detach()
```

Call `make_optimizer` once. For gradient accumulation update the EMA once
per actual optimizer step. The next cache is used only for bootstrapping
positive-discount rows. A fully terminal batch can pass `next_prefix=None`
to `expert.losses`. An external time limit on a continuing task still
needs a nonzero discount and the true final observation.

At inference, supply the chosen quantile directly to the policy. No logged
action, next state or critic pass is needed. Save `expert.state_dict()`,
the config and head count to resume training. The state includes the EMA.

## Goal windows and alternative codes

A [displayed time trace](https://x.com/aditya_oberai/status/2133371727514304953)
changes when the goal changes. For a sensitivity test with real annotations,
[time_targets](quac/windows.py) constructs one undiscounted time cost per
(history, active goal, planned chunk). A chunk can end a short goal while its
parent goal keeps bootstrapping. Supply the corresponding instruction or
image to both current and next prefixes. Keep the parent goal fixed when
constructing its next prefix. The endpoint, success flag and remaining time
are supervision only. Do not put those labels in the prefix. Divide by a
fixed scale in the same units as the timestamps. Match the critic support to
the longest possible return including any failure surcharge. This rule is
optional and the benchmark did not use the author plots as training data.

If the goal ends inside a chunk, keep the original planned action input to Q.
For a policy trained on executed commands, mask supervision beyond the active
goal and normalize by the number of valid commands. A cutoff caused by an
interrupted recording is not a verified failure. Exclude it or bootstrap at
the last genuine observation when continuation is justified.

For the [alternative formulations](ALTERNATIVES.md), preserve the condition
encoding as well as the loss weight. In signed mode, a negative training
code means a rejected action at the absolute threshold. In marked mode,
zero is reserved solely for unconditional training. See
[Agent.condition](quac/core.py) for the exact three input features.
All external inference requests remain nonnegative. Batch calibration
depends on which examples share a training minibatch.
