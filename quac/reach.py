"""Planar reaching with a bounded two-link velocity servo and sparse rewards.

Angles are in radians, time is in seconds, and distances are in metres. The
second angle is relative to the first link. This is a kinematic control task:
commands set joint velocities directly, without inertia or contact physics.
"""

import numpy as np


LENGTHS = (0.45, 0.35)
DT = 0.1
RADIUS = 0.055
LOW = np.array([-2.45, 0.18], dtype=np.float32)
HIGH = np.array([2.45, 2.75], dtype=np.float32)
SPEED = np.array([1.6, 2.0], dtype=np.float32)


def tip(joints):
    """Map joint angles of shape (..., 2) to Cartesian tip coordinates."""
    shoulder, elbow = np.moveaxis(np.asarray(joints), -1, 0)
    return np.stack(
        [
            LENGTHS[0] * np.cos(shoulder) + LENGTHS[1] * np.cos(shoulder + elbow),
            LENGTHS[0] * np.sin(shoulder) + LENGTHS[1] * np.sin(shoulder + elbow),
        ],
        axis=-1,
    )


def _reset(rng, count):
    # Sample reachable targets on a single elbow branch. Require nontrivial
    # Cartesian motion and cap the shortest joint travel time at 1.4 seconds.
    pairs = np.empty((count, 2, 2), dtype=np.float32)
    pending = np.arange(count)
    while len(pending):
        p = rng.uniform([-1.5, 0.5], [1.5, 2.2], (len(pending), 2, 2)).astype(np.float32)
        start, target = p[:, 0], p[:, 1]
        distance = np.linalg.norm(tip(start) - tip(target), axis=-1)
        travel = np.max(np.abs(start - target) / SPEED, axis=-1)
        valid = (distance >= 0.25) & (travel <= 1.4)
        pairs[pending[valid]] = p[valid]
        pending = pending[~valid]
    return pairs[:, 0], pairs[:, 1]


def _observe(joints, target, remaining):
    # The target joint displacement is an analytic IK feature. Target angles
    # are unique in the sampled workspace, and no quality labels are observed.
    goal = tip(target)
    delta = goal - tip(joints)
    distance = np.linalg.norm(delta, axis=1)
    return np.column_stack(
        (joints / HIGH, goal, delta, (target - joints) / HIGH, distance, remaining)
    ).astype(np.float32)


def _behavior(rng, joints, target, chunk):
    # Choose a fresh controller per chunk. Plan the entire chunk before seeing
    # any rewards so the critic cannot infer a hit from padded trailing actions.
    guide = np.clip((target - joints) / (chunk * DT * SPEED), -1, 1)
    mode = rng.random((len(joints), 1))
    random = rng.uniform(-1.0, 1.0, joints.shape)
    command = np.where(mode < 0.50, guide, np.where(mode < 0.75, -0.8 * guide, random))
    noise = rng.normal(0, 0.09, (len(joints), chunk, 2))
    return np.clip(command[:, None] + noise, -1, 1).astype(np.float32)


def _rollout(seed, episodes, horizon, chunk, gamma, policy, history=1, timing=False):
    if min(episodes, horizon, chunk, history) < 1 or not 0 <= gamma <= 1:
        raise ValueError("episodes, horizon and chunk must be positive and gamma in [0, 1]")
    rng = np.random.default_rng(seed)
    joints, target = _reset(rng, episodes)
    goal = tip(target)
    steps = np.full(episodes, horizon, dtype=np.int32)
    success = np.zeros(episodes, dtype=bool)
    obs = _observe(joints, target, np.ones(episodes))
    context = np.tile(obs, (1, history))
    collecting = policy is None
    if collecting:
        records = {key: [] for key in ("obs", "actions", "rewards", "discounts", "next_obs")}
    else:
        path = np.empty((episodes, horizon + 1, 2), dtype=np.float32)
        path[:, 0] = joints

    for t in range(0, horizon, chunk):
        active = ~success
        if collecting:
            actions = _behavior(rng, joints, target, chunk)
        else:
            # A fixed batch and number of calls keep paired random streams
            # aligned even if one policy solves some episodes much earlier.
            actions = np.asarray(policy(context), dtype=np.float32)
            if actions.shape != (episodes, chunk, 2) or not np.isfinite(actions).all():
                raise ValueError("expected finite policy actions of shape (episodes, chunk, 2)")
            actions = np.clip(actions, -1, 1)

        end = min(t + chunk, horizon)
        rewards = np.zeros(episodes, dtype=np.float32)
        for k in range(end - t):
            increment = DT * SPEED * actions[:, k]
            joints = np.clip(joints + increment * (~success)[:, None], LOW, HIGH)
            hit = ~success & (np.linalg.norm(tip(joints) - goal, axis=1) <= RADIUS)
            steps[hit] = t + k + 1
            rewards[hit] = gamma**k
            success |= hit
            if not collecting:
                path[:, t + k + 1] = joints

        next_obs = _observe(joints, target, (horizon - np.minimum(steps, end)) / horizon)
        next_context = np.concatenate((context[:, obs.shape[1]:], next_obs), axis=1)
        if collecting:
            discounts = ((~success) & (end < horizon)).astype(np.float32) * gamma ** (end - t)
            if timing:
                # -1 unit per elapsed step and one horizon of timeout cost.
                # Normalize by 2H so the entire return lies in [-1,0].
                elapsed = np.minimum(steps, end) - t
                timeout = (~success) & (end == horizon)
                rewards = -(elapsed + timeout * horizon) / (2 * horizon)
                discounts = ((~success) & (end < horizon)).astype(np.float32)
            for key, array in (
                ("obs", context), ("actions", actions), ("rewards", rewards),
                ("discounts", discounts), ("next_obs", next_context),
            ):
                records[key].append(array[active])
        obs, context = next_obs, next_context

    if collecting:
        return {key: np.concatenate(rows).astype(np.float32, copy=False)
                for key, rows in records.items()}
    return dict(success=success.astype(np.float32), steps=steps, distance=obs[:, -2],
                joints=path, goal=goal)


def generate(seed, episodes, horizon=24, chunk=2, gamma=0.97, history=1, timing=False):
    """Generate an offline transition table with no post-terminal transitions.

    With timing=True, use undiscounted negative elapsed time and a timeout
    penalty, ignoring gamma. History stacks consecutive chunk boundaries,
    repeating the initial observation at the left edge.

    Observation order is scaled angles (2), Cartesian goal (2), Cartesian
    displacement (2), scaled joint displacement (2), distance, remaining time
    fraction. Per-chunk rewards include the within-chunk discount. A discount
    of zero ends the return on first success or at the finite task horizon.
    """
    return _rollout(seed, episodes, horizon, chunk, gamma, None, history, timing)


def evaluate(policy, seed, episodes, horizon=24, chunk=2, history=1):
    """Execute policy(obs) -> [episodes, chunk, 2] and retain complete paths.

    Freeze completed episodes at their first hit. Failed episodes record the
    full horizon in steps. For stochastic policies, seed their own RNG too.
    """
    if not callable(policy):
        raise TypeError("policy must be callable")
    return _rollout(seed, episodes, horizon, chunk, 1.0, policy, history)
