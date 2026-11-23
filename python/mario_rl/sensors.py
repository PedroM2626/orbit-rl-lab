"""Geometry range sensor directions in the current local gravity/facing frame."""

import numpy as np

HEADINGS = np.arange(8) * np.pi / 4
DEFAULT_DIRECTIONS = np.array(
    [[np.sin(a), 0, np.cos(a)] for a in HEADINGS]
    + [[0, -1, 0], [0, -1, 1], [-1, -1, 0], [1, -1, 0]],
    dtype=np.float32,
)
DEFAULT_DIRECTIONS.setflags(write=False)


def body_rays(observations, directions=None):
    """Construct world `(N,K,6)` rays from native normalized vector observations."""
    obs = np.asarray(observations, dtype=np.float32)
    directions = (
        DEFAULT_DIRECTIONS
        if directions is None
        else np.asarray(directions, dtype=np.float32)
    )
    if obs.ndim != 2 or obs.shape[1] < 12 or not np.isfinite(obs[:, :12]).all():
        raise ValueError("Use finite native vector observations")
    if (
        directions.ndim != 2
        or directions.shape[1] != 3
        or not 1 <= len(directions) <= 1024
        or not np.isfinite(directions).all()
    ):
        raise ValueError("Use finite local directions of shape (1..1024,3)")
    norms = np.linalg.norm(directions, axis=1)
    if (norms < 1e-6).any() or not np.isfinite(norms).all():
        raise ValueError("Directions must have finite nonzero lengths")
    up = obs[:, 6:9].copy()
    length = np.linalg.norm(up, axis=1)
    if (length < 1e-6).any() or not np.isfinite(length).all():
        raise ValueError("Local up must have a finite nonzero length")
    up /= length[:, None]
    forward = obs[:, 9:12].copy()
    forward -= up * (forward * up).sum(axis=1)[:, None]
    if not np.isfinite(np.linalg.norm(forward, axis=1)).all():
        raise ValueError("Facing has an invalid length")
    fallback = np.eye(3, dtype=np.float32)[np.argmin(abs(up), axis=1)]
    fallback -= up * (fallback * up).sum(axis=1)[:, None]
    forward = np.where(
        (np.linalg.norm(forward, axis=1) < 1e-6)[:, None], fallback, forward
    )
    forward /= np.linalg.norm(forward, axis=1)[:, None]
    right = np.cross(up, forward)
    basis = np.stack([right, up, forward], axis=1)
    world = np.einsum("kj,njd->nkd", directions / norms[:, None], basis)
    rays = np.empty((len(obs), len(directions), 6), dtype=np.float32)
    rays[:, :, :3] = obs[:, None, :3] * 50
    rays[:, :, 3:] = world
    return rays
