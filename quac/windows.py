"""Optional offline goal-relative time costs. This does not infer or annotate goals."""
import math
from typing import NamedTuple

import torch
from torch import Tensor


class GoalTargets(NamedTuple):
    reward: Tensor
    discount: Tensor
    executed: Tensor


def time_targets(start: Tensor, planned: Tensor, end: Tensor, success: Tensor,
                 *, scale: float, failure: float = 0.) -> GoalTargets:
    """One row per active (history, goal, chunk), with verified goal endpoints.

    Use a common unit of elapsed time for start, planned duration, exclusive end,
    positive scale and nonnegative failure surcharge. Reward is negative elapsed
    time, plus a terminal surcharge for known failures. No discount before the
    selected goal terminates. Unknown or censored outcomes must not be relabeled
    as failures. This optional convention is not a disclosed PI implementation.
    """
    if start.ndim != 1 or len(start) == 0 or any(
        t.shape != start.shape or t.device != start.device for t in (planned, end, success)
    ):
        raise ValueError("Provide aligned, nonempty vectors on one device")
    if success.dtype != torch.bool:
        raise ValueError("Supply verified boolean outcomes")
    if not (math.isfinite(scale) and scale > 0 and math.isfinite(failure) and failure >= 0):
        raise ValueError("Invalid time scale or surcharge")
    if not all(torch.isfinite(t).all() for t in (start, planned, end)):
        raise ValueError("Non-finite timestamps")
    if not ((start >= 0) & (planned > 0) & (end > start)).all():
        raise ValueError("Invalid active goal or duration")
    remaining = end - start
    executed = torch.minimum(planned, remaining)
    terminal = remaining <= planned
    cost = executed.float() + (terminal & ~success).float() * failure
    return GoalTargets(-cost / scale, (~terminal).float(), executed)
