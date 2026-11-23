"""Explicit world-target observations in the native vector layout."""
import numpy as np


def with_goal_target(observations, target):
    """Copy vectors and replace fields 18:22 with an explicit world-space goal.

    Native observations can target an authored waypoint before the final goal.
    This opt-in adapter preserves the final-goal contract of a policy trained
    without waypoints. Targets are metre coordinates, shape (3,) or (N,3).
    No physics, reward, policy weights, actions or RNG are changed. All other
    vector/mechanics/avatar/range fields are copied unchanged. This does not
    infer a moving or dormant goal; callers supply the applicable target.
    """
    obs = np.asarray(observations)
    goal = np.asarray(target, dtype=np.float32)
    if obs.dtype != np.float32 or obs.ndim != 2 or obs.shape[1] < 64 or not len(obs):
        raise ValueError("Use a nonempty float32 native vector batch with at least 64 fields")
    if goal.shape == (3,):
        goal = np.broadcast_to(goal, (len(obs), 3))
    if goal.shape != (len(obs), 3) or not np.isfinite(goal).all() or not np.isfinite(obs).all():
        raise ValueError("Use finite observations and world targets of shape (3,) or (N,3)")
    up = obs[:, 6:9]
    if not np.allclose(np.linalg.norm(up, axis=1), 1.0, atol=1e-5, rtol=1e-4):
        raise ValueError("Native local-up vectors must have unit length")
    # Match src/sim.rs::tangent: projected world +X, or +Z near the X pole.
    reference = np.zeros((len(obs), 3), dtype=np.float32)
    use_x = np.abs(up[:, 0]) < 0.95
    reference[use_x, 0] = 1
    reference[~use_x, 2] = 1
    right = reference - up * (reference * up).sum(axis=1)[:, None]
    right /= np.linalg.norm(right, axis=1)[:, None]
    forward = np.cross(right, up)
    forward /= np.linalg.norm(forward, axis=1)[:, None]
    delta = goal - obs[:, :3] * 50
    distance = np.linalg.norm(delta, axis=1)
    if not np.isfinite(distance).all():
        raise ValueError("World-target distance exceeds the finite native range")
    result = obs.copy()
    result[:, 18] = (delta * right).sum(axis=1) / 50
    result[:, 19] = (delta * up).sum(axis=1) / 50
    result[:, 20] = (delta * forward).sum(axis=1) / 50
    result[:, 21] = distance / 100
    return result
