"""A small QuAC readout for an externally computed, causal state KV cache."""
from __future__ import annotations

import copy
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .core import Config, labels, mlp, action_rank, target_distributions


class Prefix(NamedTuple):
    """Projected [B,L,D] keys and values with [B,L] validity and exclusive ends."""
    keys: Tensor
    values: Tensor
    valid: Tensor
    end: Tensor | None = None

    def visible(self, width):
        k, v, mask = self.keys, self.values, self.valid
        if k.ndim != 3 or k.shape != v.shape or k.shape[-1] != width or len(k) == 0:
            raise ValueError("Expected matching [B,L,obs_dim] keys and values")
        if mask.dtype != torch.bool or mask.shape != k.shape[:2]:
            raise ValueError("valid must be boolean [B,L]")
        if self.end is not None:
            if self.end.shape != (len(k),) or self.end.dtype not in (torch.int32, torch.int64):
                raise ValueError("end must be integer [B]")
            if (self.end > k.shape[1]).any():
                raise ValueError("Prefix end exceeds sequence length")
            mask = mask & (torch.arange(k.shape[1], device=k.device) < self.end[:, None])
        if not mask.any(dim=1).all():
            raise ValueError("At least one visible token per state is required")
        return mask


class Logits(NamedTuple):
    v: Tensor
    q: Tensor | None


class Losses(NamedTuple):
    v_loss: Tensor
    q_loss: Tensor
    rank: Tensor
    condition: Tensor
    weight: Tensor

    @property
    def loss(self):
        return self.v_loss + self.q_loss


class _Readout(nn.Module):
    def __init__(self, cfg, heads):
        super().__init__()
        d = cfg.obs_dim
        if heads < 1 or d % heads:
            raise ValueError("heads must divide the cache width")
        self.cfg, self.heads = cfg, heads
        self.state_query = nn.Parameter(torch.randn(d))
        self.action_query = mlp(cfg.chunk * cfg.act_dim, cfg.width, d)
        self.v = mlp(d, cfg.width, cfg.atoms)
        self.q = mlp(2 * d, cfg.width, cfg.atoms)

    def forward(self, prefix, actions=None):
        c = self.cfg
        visible = prefix.visible(c.obs_dim)
        b = len(visible)
        queries = self.state_query.expand(b, 1, -1)
        if actions is not None:
            if actions.shape != (b, c.chunk, c.act_dim):
                raise ValueError("Expected logged actions [B,chunk,act_dim]")
            action_query = self.action_query(actions.detach().to(queries).flatten(1))
            queries = torch.cat((queries, action_query[:, None]), dim=1)

        def split(x):
            return x.reshape(b, -1, self.heads, c.obs_dim // self.heads).transpose(1, 2)

        def cache(x):
            # Sanitize masked storage too: NaN * 0 is still NaN.
            return split(x.detach().to(queries).masked_fill(~visible[..., None], 0))

        # The two queries read the same prefix independently. Neither reads
        # the other, so V cannot inspect the action-conditioned query.
        context = F.scaled_dot_product_attention(
            split(queries), cache(prefix.keys), cache(prefix.values),
            attn_mask=visible[:, None, None, :],
        ).transpose(1, 2).flatten(2)
        v = self.v(context[:, 0])
        # A direct action path also works with only one visible state token.
        q = None if actions is None else self.q(torch.cat((context[:, 1], action_query), -1))
        return Logits(v, q)


class QuACExpert(nn.Module):
    """Config.obs_dim is the flattened width of each projected KV token."""

    def __init__(self, config: Config, heads: int = 1):
        super().__init__()
        self.cfg = config
        self.online = _Readout(config, heads)
        self.ema = copy.deepcopy(self.online).requires_grad_(False)
        self.register_buffer("support", torch.linspace(config.low, config.high, config.atoms))

    def forward(self, prefix: Prefix, actions: Tensor | None = None) -> Logits:
        return self.online(prefix, actions)

    @torch.no_grad()
    def update_ema(self):
        """Call once after each completed optimizer update."""
        for target, source in zip(self.ema.parameters(), self.online.parameters()):
            target.lerp_(source, self.cfg.ema)

    def losses(self, prefix: Prefix, next_prefix: Prefix | None, actions: Tensor,
               rewards: Tensor, discounts: Tensor, *, generator=None) -> Losses:
        """Return value losses and detached per-example policy labels and weights."""
        c = self.cfg
        b = len(prefix.keys)
        if rewards.shape != (b,) or discounts.shape != (b,):
            raise ValueError("Expected per-chunk rewards and discounts [B]")
        if not torch.isfinite(rewards).all() or not ((0 <= discounts) & (discounts <= 1)).all():
            raise ValueError("Require finite rewards and discounts in [0,1]")
        device = self.support.device
        logits = self(prefix, actions)
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            current = self.ema(prefix, actions)
            ev, eq = current.v.float().softmax(-1), current.q.float().softmax(-1)
            support = self.support.float()
            # No reward, future observation, or next action is used for ranking.
            tie = torch.rand(b, generator=generator, device=device)
            rank = action_rank(eq, ev, support, tie if c.ties == "random" else 0.5, c.ranking)
            order = torch.randperm(b, generator=generator, device=device)
            if c.mode == "shuffle":
                rank = rank[order]
            draws = torch.rand((b, 2), generator=generator, device=device)
            condition, weight = labels(rank, c.mode, c.unconditional, draws)

            # A terminal row needs a unit-mass placeholder for C51 projection.
            # Its zero discount collapses every support point to the reward.
            next_v = torch.full_like(ev, 1 / c.atoms)
            live = discounts > 0
            if live.any():
                if next_prefix is None or len(next_prefix.keys) != b:
                    raise ValueError("Provide next states for nonterminal transitions")
                subset = Prefix(*(x[live] if x is not None else None for x in next_prefix))
                next_v[live] = self.ema(subset).v.float().softmax(-1)
            tq, tv = target_distributions(
                rewards.float(), discounts.float(), next_v, eq, support, c.critic
            )
        return Losses(F.cross_entropy(logits.v.float(), tv),
                      F.cross_entropy(logits.q.float(), tq), rank, condition, weight)
