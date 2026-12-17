"""Offline data and paired evaluation in Gymnasium's unmodified Pendulum-v1.

Gymnasium is optional. The policy sees only (cos θ, sin θ, angular velocity).
Normalized actions in [-1, 1] scale to torques in [-2, 2]. Returns and rewards
stay in the environment's native units. Task specification at
https://gymnasium.farama.org/environments/classic_control/pendulum/
"""

from functools import partial

import numpy as np


HORIZON = 200
TORQUE = 2.0
# At gamma=0.97 the worst-case discounted cost is bounded by
# (pi**2 + 0.1 * 8**2 + 0.001 * 2**2) / 0.03 < 550.
SUPPORT = (-550.0, 0.0)


def reset_seeds(seed, episodes):
    """Stable independent reset seeds, reusable across candidate policies."""
    return np.random.SeedSequence(seed).generate_state(episodes).tolist()


def _controllers(obs):
    cos_theta, sin_theta, omega = obs.T
    theta = np.arctan2(sin_theta, cos_theta)
    pd = np.clip((-10.0 * theta - 2.6 * omega) / TORQUE, -1, 1)
    # For angular acceleration 15 sin(theta) + 3 torque, the energy error
    # below has derivative 3 omega torque. Add energy until upright is reachable.
    error = 0.5 * omega**2 - 15.0 * (1.0 - cos_theta)
    swing = np.clip(-error * np.where(omega >= 0, 1.0, -1.0), -1, 1)
    balance = (np.abs(theta) < 0.45) & (np.abs(omega) < 2.5)
    return np.where(balance, pd, swing), pd


def guide(obs):
    """Energy swing-up with near-upright PD stabilization, for comparison."""
    return _controllers(obs)[0][:, None, None].astype(np.float32)


def _behavior(obs, rng):
    # A fresh mode each step keeps the behavior Markov in the observed state.
    swing, pd = _controllers(obs)
    mode = rng.random(len(obs))
    random = rng.uniform(-1, 1, len(obs))
    action = np.where(mode < 0.5, swing, np.where(mode < 0.7, pd, random))
    return np.clip(action + rng.normal(0, 0.08, len(obs)), -1, 1)[:, None, None]


def _run(policy, seed, episodes, horizon, chunk, gamma):
    import gymnasium as gym

    if episodes < 1 or horizon != HORIZON or chunk != 1 or not 0 <= gamma <= 1:
        raise ValueError("Pendulum requires episodes > 0, horizon=200, chunk=1, gamma in [0, 1]")
    collecting = policy is None
    if collecting:
        rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        rows = dict(obs=[], actions=[], rewards=[], discounts=[], next_obs=[])
    else:
        returns = np.zeros(episodes, dtype=np.float64)
        upright = np.zeros(episodes, dtype=np.float64)

    env = gym.vector.SyncVectorEnv(
        [partial(gym.make, "Pendulum-v1")] * episodes,
        autoreset_mode=gym.vector.AutoresetMode.DISABLED,
    )
    try:
        obs, _ = env.reset(seed=reset_seeds(seed, episodes))
        for t in range(horizon):
            raw = _behavior(obs, rng) if collecting else policy(obs)
            actions = np.asarray(raw, dtype=np.float32)
            if actions.shape != (episodes, 1, 1) or not np.isfinite(actions).all():
                raise ValueError("expected finite policy actions of shape (episodes, 1, 1)")
            actions = np.clip(actions, -1, 1)
            nxt, reward, terminated, truncated, _ = env.step(TORQUE * actions[:, 0])
            if np.any(terminated) or np.any(truncated != (t == horizon - 1)):
                raise RuntimeError("Unexpected Pendulum-v1 termination or time limit")
            if collecting:
                rows["obs"].append(obs)
                rows["actions"].append(actions)
                rows["rewards"].append(reward)
                # TimeLimit cuts off observation, not the underlying process.
                # Retain the genuine final observation for its TD bootstrap.
                rows["discounts"].append(gamma * (~terminated))
                rows["next_obs"].append(nxt)
            else:
                returns += reward
                upright += (nxt[:, 0] >= np.cos(0.2)) & (np.abs(nxt[:, 2]) <= 1.0)
            obs = nxt
    finally:
        env.close()

    if collecting:
        return {k: np.concatenate(v).astype(np.float32, copy=False) for k, v in rows.items()}
    return dict(returns=returns, upright=upright / horizon)


def generate(seed, episodes, horizon=HORIZON, chunk=1, gamma=0.97):
    """Return time-major one-step transitions with raw rewards and TD discounts.

    At each step: 50% swing-up guide, 20% PD, 30% random. Add normalized
    Gaussian noise (σ=0.08), then clip. No controller identity is in replay.
    """
    return _run(None, seed, episodes, horizon, chunk, gamma)


def evaluate(policy, seed, episodes, horizon=HORIZON, chunk=1):
    """Run 200 batched policy calls, returning undiscounted episodic returns.

    The auxiliary upright fraction uses post-step |θ| ≤ 0.2 rad and |ω| ≤ 1
    rad/s. Seed stochastic policies separately for paired random streams.
    """
    if not callable(policy):
        raise TypeError("policy must be callable")
    return _run(policy, seed, episodes, horizon, chunk, 1.0)
