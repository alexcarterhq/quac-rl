"""Public hypotheses for QuAC. All signals are computed from logged transitions.

Q and V are categorical. The default V estimates a distribution of expected
action values across reference actions. See METHODS.md for the distinction
between that distribution and the distribution of realized returns.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    obs_dim: int
    chunk: int
    act_dim: int
    width: int = 96
    atoms: int = 51
    low: float = 0.0
    high: float = 1.0
    ema: float = 0.02
    lr: float = 0.0007
    unconditional: float = 0.25
    mode: str = "quac"
    critic: str = "action"
    ties: str = "random"
    ranking: str = "cdf"

    def __post_init__(self):
        if min(self.obs_dim, self.act_dim, self.chunk, self.width) < 1:
            raise ValueError("Positive dimensions required")
        if self.atoms < 2 or not self.low < self.high:
            raise ValueError("Provide at least two ordered support points")
        if self.mode not in ("quac", "bc", "binary", "shuffle", "exact", "naive",
                              "signed", "marked", "decile", "logtail", "reject", "power"):
            raise ValueError("Unknown conditioning mode")
        if self.ties not in ("random", "mid"):
            raise ValueError("Unknown tie rule")
        if self.ranking not in ("cdf", "win", "pit"):
            raise ValueError("Unknown ranking rule")
        if self.critic not in ("action", "returns", "shared", "optimistic"):
            raise ValueError("Unknown critic distribution")
        if not 0 < self.ema <= 1 or not 0 < self.unconditional < 1 or self.lr <= 0:
            raise ValueError("Invalid training settings")


def project(values: Tensor, support: Tensor, mass: Tensor | None = None) -> Tensor:
    """Barycentric projection to an equally spaced support with endpoint clipping.

    values [B] gives a two-hot target. For [B,K], supply atom masses [B,K]
    for a C51 projection. Row sums and the clipped first moment are preserved.
    """
    if values.ndim == 1 and mass is None:
        values = values[:, None]
        mass = torch.ones_like(values)
    if mass is None or values.ndim != 2 or mass.shape != values.shape:
        raise ValueError("Expected scalar values or a matrix with matching mass")
    n = support.numel()
    x = ((values - support[0]) * ((n - 1) / (support[-1] - support[0]))).clamp(0, n - 1)
    idx = x.long()
    frac = x - idx
    out = mass.new_zeros(len(values), n)
    out.scatter_add_(1, idx, mass * (1 - frac))
    out.scatter_add_(1, (idx + 1).clamp_max(n - 1), mass * frac)
    return out


def percentile(scores: Tensor, population: Tensor, support: Tensor, tie=0.5) -> Tensor:
    """Smoothed state-conditional CDF for expected action values.

    Interpolate CDFs at adjacent atoms. Use uniform random tie fractions for
    discrete scores, or half their mass for a deterministic midrank.
    """
    fraction = torch.as_tensor(tie, device=scores.device, dtype=scores.dtype).reshape(-1, 1)
    cdf = population.cumsum(-1) - (1 - fraction) * population
    return (project(scores, support) * cdf).sum(-1).clamp(0, 1)


def target_distributions(rewards, discounts, next_v, current_q, support, kind):
    """Take EMA probabilities as inputs. discounts already include terminal masks."""
    if kind == "optimistic":
        # Sensitivity only. A high bootstrap is a different reference from
        # the mean of the replay continuation. Not the actor request.
        idx = (next_v.cumsum(-1) < .9).sum(-1).clamp_max(len(support) - 1)
        y = rewards + discounts * support[idx]
        return project(y, support), project(current_q @ support, support)
    if kind == "action":
        # Each logged action's projected one-step target trains the Q mean.
        # V fits the distribution of Q means under the replay action sampler.
        y = rewards + discounts * (next_v @ support)
        return project(y, support), project(current_q @ support, support)
    if kind in ("returns", "shared"):
        y = rewards[:, None] + discounts[:, None] * support
        target = project(y, support, next_v)
        return target, target if kind == "shared" else current_q
    raise ValueError(kind)


def action_rank(eq, ev, support, tie, rule):
    """Alternative readings of a distributional critic, all detached in training."""
    if rule == "win":
        # Probability that a draw from Q beats an independent reference draw.
        # This is not in general the percentile of the expected action value.
        return (eq * (ev.cumsum(-1) - .5 * ev)).sum(-1).clamp(0, 1)
    rank = percentile(eq @ support, ev, support, tie)
    if rule == "cdf":
        return rank
    if rule == "pit":
        # Marginal calibration across this minibatch, after the statewise CDF.
        # Shared scores receive the midrank of their block.
        ordered = rank.sort().values
        lo = torch.searchsorted(ordered, rank)
        hi = torch.searchsorted(ordered, rank, right=True)
        return (lo + hi).to(rank) / (2 * len(rank))
    raise ValueError(rule)


def labels(rank: Tensor, mode: str, p_zero: float, draws: Tensor) -> tuple[Tensor, Tensor]:
    """Return condition and importance weight. draws has two U[0,1) columns.

    The default samples uniformly below rank, correcting proposal density
    with 2*rank. Other modes vary the proposal, weights or semantics.
    Signed mode uses a negative training code only for rejected examples.
    """
    if mode == "bc":
        return torch.zeros_like(rank), torch.ones_like(rank)
    gate = draws[:, 0] < p_zero
    if mode in ("quac", "shuffle", "naive"):
        q = rank * draws[:, 1]
        weight = torch.ones_like(rank) if mode == "naive" else 2 * rank
    elif mode in ("signed", "reject"):
        # Sample the cutoff independently. The sign is an internal rejection
        # flag, never a negative quantile requested by a user.
        threshold = draws[:, 1]
        accepted = rank >= threshold
        if mode == "signed":
            q = torch.where(accepted, threshold, -threshold)
            weight = torch.ones_like(rank)
        else:
            q = threshold
            weight = 2 * accepted.to(rank.dtype)
    elif mode == "power":
        # Smooth order-statistic alternative. A calibrated action of rank r
        # wins a best-of-k sample with density k r^(k-1) relative to behavior.
        q = .99 * draws[:, 1]
        k = 1 / (1 - q)
        weight = k * rank.pow(k - 1)
    elif mode == "logtail":
        # Proposal density 1/((1-q)*L), L=-log(1-r). For uniform reference
        # ranks the weighted marginal is flat. Cap r only at the singularity.
        weight = -torch.log1p(-rank.clamp_max(1 - torch.finfo(rank.dtype).eps))
        q = -torch.expm1(-draws[:, 1] * weight)
    elif mode in ("binary", "decile"):
        q = (rank > (0.9 if mode == "decile" else 0.5)).to(rank.dtype)
        weight = torch.ones_like(rank)
        # A high label only trains on the upper half. Unconditional examples
        # must be a random subset of *all* actions, never just the lower half.
        weight = torch.where(q > 0, (10 if mode == "decile" else 2) * weight, torch.zeros_like(weight))
    elif mode == "marked":
        # Reserve the exact-zero code for BC, even with an atom at rank 0.
        q, weight = rank.clamp_min(torch.finfo(rank.dtype).eps), torch.ones_like(rank)
    elif mode == "exact":
        q, weight = rank, torch.ones_like(rank)
    else:
        raise ValueError(mode)
    return torch.where(gate, 0.0, q), torch.where(gate, 1.0, weight)


def mlp(d_in, width, d_out):
    return nn.Sequential(nn.Linear(d_in, width), nn.SiLU(), nn.Linear(width, width),
                         nn.SiLU(), nn.Linear(width, d_out))


class Agent(nn.Module):
    """A compact shared state encoder, value expert and action flow.

    The state prefix is independent of q and the labeled action. The V and Q
    heads read the same detached prefix as the generation expert. Only the
    auxiliary discrete-action objective trains the learned prefix encoder.
    """
    def __init__(self, config: Config):
        super().__init__()
        self.cfg = c = config
        a = c.act_dim * c.chunk
        w = c.width
        self.register_buffer("center", torch.zeros(c.obs_dim))
        self.register_buffer("scale", torch.ones(c.obs_dim))
        self.register_buffer("support", torch.linspace(c.low, c.high, c.atoms))
        self.encoder = nn.Sequential(nn.Linear(c.obs_dim, w // 2 + 1), nn.SiLU())
        z = c.obs_dim + w // 2 + 1
        self.tokens = mlp(z + 3, w, a * 11)
        self.flow = mlp(z + 3 + a + 3, w, a)
        self.v = mlp(z, w, c.atoms)
        self.q = mlp(z + a, w, c.atoms)

    def features(self, obs):
        x = (obs - self.center) / self.scale
        return torch.cat((x, self.encoder(x)), -1)

    def condition(self, q):
        # Positive requests keep exactly the baseline features. Replace only
        # the third feature for a negative example or a marked BC request.
        value = q.abs() if self.cfg.mode == "signed" else q
        feature = torch.sin(torch.pi * value)
        if self.cfg.mode == "signed":
            feature = torch.where(q < 0, -1., feature)
        if self.cfg.mode == "marked":
            feature = torch.where(q == 0, -1., feature)
        return torch.stack((value, value.square(), feature), -1)

    def velocity(self, z, cond, x, t):
        time = torch.cat((t, torch.sin(torch.pi * t), torch.cos(torch.pi * t)), -1)
        return self.flow(torch.cat((z, cond, x, time), -1))

    @torch.no_grad()
    def act(self, obs: Tensor, q: float | Tensor, steps: int = 8,
            noise: Tensor | None = None, generator=None) -> Tensor:
        """Euler integration from noise to actions. No critic call at inference."""
        b = len(obs)
        q = torch.as_tensor(q, dtype=obs.dtype, device=obs.device).expand(b)
        if steps < 1 or not ((q >= 0) & (q <= 1)).all():
            raise ValueError("Require steps >= 1 and finite q in [0,1]")
        shape = (b, self.cfg.chunk, self.cfg.act_dim)
        if noise is None:
            noise = torch.randn(shape, generator=generator, device=obs.device, dtype=obs.dtype)
        if tuple(noise.shape) != shape:
            raise ValueError("Invalid initial noise shape")
        x = noise.flatten(1)
        z, cond = self.features(obs), self.condition(q)
        for i in range(steps):
            t = obs.new_full((b, 1), 1 - i / steps)
            x = x - self.velocity(z, cond, x, t) / steps
        return x.reshape(shape).clamp(-1, 1)

    def save(self, path: str | Path):
        torch.save({"config": asdict(self.cfg), "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path: str | Path, device="cpu"):
        payload = torch.load(path, weights_only=True, map_location=device)
        net = cls(Config(**payload["config"])).to(device)
        net.load_state_dict(payload["state"])
        return net.eval()


def tensors(data, device="cpu"):
    """Validate a transition table. Actions are already chunked and normalized."""
    keys = ("obs", "actions", "rewards", "discounts", "next_obs")
    d = {k: torch.as_tensor(data[k], dtype=torch.float32, device=device) for k in keys}
    n = len(d["obs"])
    if (not n or d["obs"].ndim != 2 or d["actions"].ndim != 3 or
            len(d["actions"]) != n or d["next_obs"].shape != d["obs"].shape or
            any(d[k].shape != (n,) for k in ("rewards", "discounts"))):
        raise ValueError("Invalid transition dimensions")
    if not all(torch.isfinite(v).all() for v in d.values()):
        raise ValueError("Non-finite offline data")
    if d["actions"].abs().max() > 1.00001 or not ((d["discounts"] >= 0) &
                                                  (d["discounts"] <= 1)).all():
        raise ValueError("Normalize actions to [-1,1] and discounts to [0,1]")
    return d


def train(data, config: Config, *, seed=0, steps=3000, batch=256,
          device="cpu", callback=None):
    """Joint offline optimization. An optional callback receives scalar logs."""
    if min(batch, steps) < 1:
        raise ValueError("Invalid batch size or update count")
    d = tensors(data, device)
    c = config
    if d["obs"].shape[1] != c.obs_dim or d["actions"].shape[1:] != (c.chunk, c.act_dim):
        raise ValueError("Data and config disagree")
    torch.manual_seed(seed)
    net = Agent(c).to(device)
    net.center.copy_(d["obs"].mean(0))
    net.scale.copy_(d["obs"].std(0, unbiased=False).clamp_min(0.05))
    ema = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=c.lr)
    gen = torch.Generator(device=device).manual_seed(seed + 1)
    support = net.support
    for step in range(1, steps + 1):
        ix = torch.randint(len(d["obs"]), (batch,), device=device, generator=gen)
        obs, a = d["obs"][ix], d["actions"][ix].flatten(1)
        prefix = net.features(obs)
        z = prefix.detach()
        with torch.no_grad():
            eq = ema.q(torch.cat((ema.features(obs), a), -1)).softmax(-1)
            next_v = ema.v(ema.features(d["next_obs"][ix])).softmax(-1)
            tq, tv = target_distributions(d["rewards"][ix], d["discounts"][ix],
                                          next_v, eq, support, c.critic)
            ev = ema.v(ema.features(obs)).softmax(-1)
            tie = torch.rand(batch, device=device, generator=gen)
            rank = action_rank(eq, ev, support, tie if c.ties == "random" else 0.5, c.ranking)
            # Draw all streams even in baseline runs for paired randomness.
            permutation = torch.randperm(batch, device=device, generator=gen)
            if c.mode == "shuffle":
                rank = rank[permutation]
            draws = torch.rand((batch, 2), device=device, generator=gen)
            q, weight = labels(rank, c.mode, c.unconditional, draws)
            eps = torch.randn(a.shape, device=device, generator=gen)
            # Inverse CDF for Beta(1.5, 1), in the OpenPI noise convention.
            t = 0.001 + 0.999 * torch.rand((batch, 1), device=device, generator=gen).pow(2 / 3)
        q_loss = F.cross_entropy(net.q(torch.cat((z, a), -1)), tq)
        v_loss = F.cross_entropy(net.v(z), tv)
        cond = net.condition(q)
        velocity = net.velocity(z, cond, (1 - t) * a + t * eps, t)
        flow = (velocity - (eps - a)).square().mean(-1)
        logits = net.tokens(torch.cat((prefix, cond), -1)).reshape(batch, -1, 11)
        discrete = ((a + 1) * 5).round().long()
        tokens = F.cross_entropy(logits.transpose(1, 2), discrete, reduction="none").mean(-1)
        loss = q_loss + v_loss + (weight * (flow + tokens)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for dest, src in zip(ema.parameters(), net.parameters()):
                dest.lerp_(src, c.ema)
        if step == 1 or step == steps or step % 250 == 0:
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            if callback:
                callback(dict(step=step, loss=loss.item(), q_loss=q_loss.item(),
                              v_loss=v_loss.item(), flow_mse=flow.mean().item(),
                              tail_90=(rank >= .90).float().mean().item(),
                              rank_mean=rank.mean().item(), rank_std=rank.std(unbiased=False).item()))
    return net.eval()
