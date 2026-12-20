"""Graph Neural Networks, Object-Token Attention, and E(3)-Equivariant GNNs for 3D RL.

Provides three structured representation policies over 3D scene entity graphs extracted
directly from Orbit's native observation vector and body-frame LiDAR rays:

1. `EntityGNNPolicy`: Message-Passing Graph Neural Network (MPNN) over 3D object nodes
   (player, goal, nearby entities, and 3D LiDAR obstacle hits) and pairwise relational edges.
2. `EntityAttentionPolicy`: Multi-Head Self-Attention (Object-Token Transformer) with a
   learnable readout token over the 3D scene entities.
3. `EGNNPolicy`: Geometric Deep Learning E(3)-Equivariant Graph Neural Network
   (Satorras et al., ICML 2021) with invariant distance-based message passing, equivariant
   3D coordinate updates, invariant value/action-type readout, and equivariant 3D steering.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _ortho(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


def _default_lidar_dirs(num_rays: int) -> np.ndarray:
    """Return canonical unit ray directions matching Orbit's body-frame LiDAR layout."""
    dirs = []
    for k in range(min(8, num_rays)):
        yaw = k * math.pi / 4.0
        dirs.append([math.sin(yaw), 0.0, math.cos(yaw)])
    rem = num_rays - len(dirs)
    if rem > 0:
        pitch = math.radians(45.0)
        n45 = min(8, rem)
        for k in range(n45):
            yaw = k * (2.0 * math.pi / n45)
            dirs.append([math.cos(pitch) * math.sin(yaw), -math.sin(pitch), math.cos(pitch) * math.cos(yaw)])
    rem = num_rays - len(dirs)
    if rem > 0:
        pitch = math.radians(70.0)
        for k in range(rem):
            yaw = k * (2.0 * math.pi / rem)
            dirs.append([math.cos(pitch) * math.sin(yaw), -math.sin(pitch), math.cos(pitch) * math.cos(yaw)])
    return np.asarray(dirs, dtype=np.float32)


# Entity types: 0=player, 1=goal, 2=collectible/mechanism, 3=enemy/hazard, 4=lidar_surface
NUM_ENTITY_TYPES = 5
NODE_SCALAR_DIM = NUM_ENTITY_TYPES + 6  # one-hot type (5) + 6 invariant scalar descriptors


def extract_entity_graph(
    obs: torch.Tensor,
    rays: torch.Tensor | None = None,
    ray_dirs: torch.Tensor | None = None,
    max_ray_dist: float = 12.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a 3D entity graph `(coords, scalars, raw_state)` from native Orbit observations.

    Parameters
    ----------
    obs : Tensor [B, D]
        Native 64D observation vector (or concatenated obs+rays).
    rays : Tensor [B, R], optional
        Normalized [0, 1] or meter LiDAR distances. If None and D > 64, extracted from `obs[:, 64:]`.
    ray_dirs : Tensor [R, 3], optional
        Unit 3D directions for each LiDAR ray in ego coordinates.

    Returns
    -------
    coords : Tensor [B, N, 3]
        3D ego-centric coordinates (meters, scaled by 1/10) for N=14 entities:
        node 0 = player (origin), node 1 = goal, nodes 2..5 = 4 nearest scene entities,
        nodes 6..13 = 8 horizontal 3D LiDAR surface points.
    scalars : Tensor [B, N, NODE_SCALAR_DIM]
        Strictly SE(3)-invariant scalar node attributes (entity type one-hot + speeds/flags/distances).
    ego_frame : Tensor [B, 3, 3]
        Orthonormal player tangent basis `[right, up, forward]` for projecting equivariant 3D vectors.
    """
    if obs.ndim == 1:
        obs = obs.unsqueeze(0)
    bsz = obs.shape[0]
    device, dtype = obs.device, obs.dtype
    raw = obs[:, :64]

    if rays is None:
        if obs.shape[1] > 64:
            rays = obs[:, 64 : min(obs.shape[1], 84)]
        else:
            rays = torch.ones((bsz, 8), device=device, dtype=dtype)

    num_rays = rays.shape[1]
    if ray_dirs is None:
        ray_dirs = torch.as_tensor(_default_lidar_dirs(num_rays), device=device, dtype=dtype)
    else:
        ray_dirs = ray_dirs.to(device=device, dtype=dtype)

    # Player kinematic invariants
    vel = raw[:, 3:6] * 20.0
    up = F.normalize(raw[:, 6:9] + torch.tensor([0.0, 1e-6, 0.0], device=device, dtype=dtype), dim=-1)
    fwd = raw[:, 9:12]
    fwd = fwd - (fwd * up).sum(dim=-1, keepdim=True) * up
    fwd = F.normalize(fwd + torch.tensor([0.0, 0.0, -1e-6], device=device, dtype=dtype), dim=-1)
    right = F.normalize(torch.cross(up, fwd, dim=-1), dim=-1)
    ego_frame = torch.stack((right, up, fwd), dim=-1)  # [B, 3, 3]

    speed = torch.linalg.vector_norm(vel, dim=-1) / 20.0
    v_up = (vel * up).sum(dim=-1) / 20.0
    v_fwd = (vel * fwd).sum(dim=-1) / 20.0
    grounded = raw[:, 12]
    health = raw[:, 13]
    goal_vec = raw[:, 18:21] * 50.0  # meters
    goal_dist = torch.linalg.vector_norm(goal_vec, dim=-1) / 50.0

    # Assemble N = 14 nodes: 1 player + 1 goal + 4 scene slots + 8 horizontal LiDAR hits
    n_nodes = 14
    coords = torch.zeros((bsz, n_nodes, 3), device=device, dtype=dtype)
    scalars = torch.zeros((bsz, n_nodes, NODE_SCALAR_DIM), device=device, dtype=dtype)

    # Node 0: Player at ego origin
    scalars[:, 0, 0] = 1.0
    scalars[:, 0, 5] = speed
    scalars[:, 0, 6] = v_up
    scalars[:, 0, 7] = v_fwd
    scalars[:, 0, 8] = grounded
    scalars[:, 0, 9] = health
    scalars[:, 0, 10] = goal_dist

    # Node 1: Goal star
    coords[:, 1] = goal_vec / 10.0
    scalars[:, 1, 1] = 1.0
    scalars[:, 1, 5] = goal_dist
    scalars[:, 1, 6] = (goal_vec * up).sum(dim=-1) / 50.0
    scalars[:, 1, 7] = (goal_vec * fwd).sum(dim=-1) / 50.0

    # Nodes 2..5: Nearby entities from native obs slots (24:36 collectibles/mechs, 36:48 enemies/hazards)
    for k in range(4):
        base = 24 + k * 3
        if base + 3 <= raw.shape[1]:
            rel = raw[:, base : base + 3] * 10.0  # relative offset
        else:
            rel = torch.zeros((bsz, 3), device=device, dtype=dtype)
        dist = torch.linalg.vector_norm(rel, dim=-1)
        present = (dist > 1e-4).to(dtype)
        coords[:, 2 + k] = rel / 10.0
        type_idx = 2 if k < 2 else 3
        scalars[:, 2 + k, type_idx] = present
        scalars[:, 2 + k, 5] = dist / 10.0
        scalars[:, 2 + k, 6] = present

    # Nodes 6..13: First 8 directional LiDAR surface points rotated into world/ego frame
    n_lidar = min(8, num_rays)
    r_slice = rays[:, :n_lidar].clamp(0.0, 1.0)
    d_slice = ray_dirs[:n_lidar]  # [8, 3]
    # Rotate body-frame ray directions into world orientation via ego_frame so graph is world-consistent
    world_dirs = torch.einsum("bij,kj->bki", ego_frame, d_slice)  # [B, n_lidar, 3]
    hit_pts = world_dirs * (r_slice.unsqueeze(-1) * max_ray_dist / 10.0)
    coords[:, 6 : 6 + n_lidar] = hit_pts
    scalars[:, 6 : 6 + n_lidar, 4] = 1.0
    scalars[:, 6 : 6 + n_lidar, 5] = r_slice
    scalars[:, 6 : 6 + n_lidar, 6] = (r_slice < 0.99).to(dtype)

    return coords, scalars, ego_frame


class _MPNNLayer(nn.Module):
    """Relational message-passing layer using relative 3D vectors and node states."""

    def __init__(self, hidden: int):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            _ortho(nn.Linear(2 * hidden + 4, hidden)),
            nn.SiLU(),
            _ortho(nn.Linear(hidden, hidden)),
            nn.SiLU(),
        )
        self.node_mlp = nn.Sequential(
            _ortho(nn.Linear(2 * hidden, hidden)),
            nn.SiLU(),
            _ortho(nn.Linear(hidden, hidden)),
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        bsz, n, dim = h.shape
        hi = h.unsqueeze(2).expand(bsz, n, n, dim)
        hj = h.unsqueeze(1).expand(bsz, n, n, dim)
        rel = x.unsqueeze(1) - x.unsqueeze(2)  # [B, N, N, 3]
        dist = torch.linalg.vector_norm(rel, dim=-1, keepdim=True)
        m = self.edge_mlp(torch.cat((hi, hj, rel, dist), dim=-1))
        agg = m.mean(dim=2)
        return self.norm(h + self.node_mlp(torch.cat((h, agg), dim=-1)))


class EntityGNNPolicy(nn.Module):
    """Message-Passing Graph Neural Network policy over 3D scene object graphs."""

    def __init__(self, num_actions: int, hidden: int = 128, num_layers: int = 2):
        super().__init__()
        self.num_actions = num_actions
        self.node_in = nn.Sequential(
            _ortho(nn.Linear(NODE_SCALAR_DIM + 3, hidden)),
            nn.SiLU(),
            nn.LayerNorm(hidden),
        )
        self.layers = nn.ModuleList([_MPNNLayer(hidden) for _ in range(num_layers)])
        self.head = nn.Sequential(
            _ortho(nn.Linear(2 * hidden, hidden)),
            nn.SiLU(),
        )
        self.actor = _ortho(nn.Linear(hidden, num_actions), gain=0.01)
        self.critic = _ortho(nn.Linear(hidden, 1), gain=1.0)

    def forward(self, obs: torch.Tensor, rays: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        coords, scalars, _ = extract_entity_graph(obs, rays)
        h = self.node_in(torch.cat((scalars, coords), dim=-1))
        for layer in self.layers:
            h = layer(h, coords)
        pooled = torch.cat((h[:, 0], h.mean(dim=1)), dim=-1)
        z = self.head(pooled)
        return self.actor(z), self.critic(z).squeeze(-1)


class EntityAttentionPolicy(nn.Module):
    """Object-Token Multi-Head Self-Attention (Set Transformer) policy."""

    def __init__(self, num_actions: int, hidden: int = 128, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.num_actions = num_actions
        self.token_in = nn.Sequential(
            _ortho(nn.Linear(NODE_SCALAR_DIM + 3, hidden)),
            nn.SiLU(),
            nn.LayerNorm(hidden),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=num_heads,
            dim_feedforward=hidden * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden)
        self.actor = _ortho(nn.Linear(hidden, num_actions), gain=0.01)
        self.critic = _ortho(nn.Linear(hidden, 1), gain=1.0)

    def forward(self, obs: torch.Tensor, rays: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        coords, scalars, _ = extract_entity_graph(obs, rays)
        tokens = self.token_in(torch.cat((scalars, coords), dim=-1))
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        seq = self.encoder(torch.cat((cls, tokens), dim=1))
        z = self.norm(seq[:, 0])
        return self.actor(z), self.critic(z).squeeze(-1)


class _EGNNLayer(nn.Module):
    """E(3)-Equivariant Graph Convolutional Layer (Satorras et al., ICML 2021).

    Messages depend strictly on `(h_i, h_j, ||x_i - x_j||^2)`, ensuring exact
    SE(3) invariance for node embeddings `h` and exact SE(3) equivariance for
    3D coordinates `x`: `EGNN(R x + t, h) = (R x' + t, h')`.
    """

    def __init__(self, hidden: int, coord_clamp: float = 10.0):
        super().__init__()
        self.coord_clamp = coord_clamp
        self.edge_mlp = nn.Sequential(
            _ortho(nn.Linear(2 * hidden + 1, hidden)),
            nn.SiLU(),
            _ortho(nn.Linear(hidden, hidden)),
            nn.SiLU(),
        )
        self.coord_mlp = nn.Sequential(
            _ortho(nn.Linear(hidden, hidden)),
            nn.SiLU(),
            _ortho(nn.Linear(hidden, 1), gain=0.01),
        )
        self.node_mlp = nn.Sequential(
            _ortho(nn.Linear(2 * hidden, hidden)),
            nn.SiLU(),
            _ortho(nn.Linear(hidden, hidden)),
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n, dim = h.shape
        hi = h.unsqueeze(2).expand(bsz, n, n, dim)
        hj = h.unsqueeze(1).expand(bsz, n, n, dim)
        diff = x.unsqueeze(2) - x.unsqueeze(1)  # [B, N, N, 3] = x_i - x_j
        radial = (diff * diff).sum(dim=-1, keepdim=True)  # E(3)-invariant squared distance
        m = self.edge_mlp(torch.cat((hi, hj, radial), dim=-1))

        # Equivariant coordinate update (masked self-loop)
        eye = torch.eye(n, device=h.device, dtype=h.dtype).view(1, n, n, 1)
        weights = torch.tanh(self.coord_mlp(m)) * (1.0 - eye)
        dx = (diff * weights).mean(dim=2).clamp(-self.coord_clamp, self.coord_clamp)
        x_next = x + dx

        # Invariant node feature update
        agg = (m * (1.0 - eye)).mean(dim=2)
        h_next = self.norm(h + self.node_mlp(torch.cat((h, agg), dim=-1)))
        return h_next, x_next


class EGNNPolicy(nn.Module):
    """E(3)-Equivariant Geometric Deep Learning policy for 3D platforming.

    Produces:
    - SE(3)-invariant discrete action logits and state value `V(s)`,
    - An SE(3)-equivariant 3D steering vector `steer_world = x_0^(L) - x_0^(0)` whose
      projection onto the player's local tangent basis `(right, up, forward)` provides
      rotation-invariant directional features for steering logits.
    """

    def __init__(self, num_actions: int, hidden: int = 128, num_layers: int = 2):
        super().__init__()
        self.num_actions = num_actions
        self.node_in = nn.Sequential(
            _ortho(nn.Linear(NODE_SCALAR_DIM, hidden)),
            nn.SiLU(),
            nn.LayerNorm(hidden),
        )
        self.layers = nn.ModuleList([_EGNNLayer(hidden) for _ in range(num_layers)])
        self.head = nn.Sequential(
            _ortho(nn.Linear(2 * hidden + 3, hidden)),
            nn.SiLU(),
        )
        self.actor = _ortho(nn.Linear(hidden, num_actions), gain=0.01)
        self.critic = _ortho(nn.Linear(hidden, 1), gain=1.0)

    def forward_graph(
        self,
        coords: torch.Tensor,
        scalars: torch.Tensor,
        ego_frame: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run E(3)-equivariant message passing directly on a 3D graph.

        Returns `(logits, value, steer_world)` where `steer_world` is strictly
        SO(3)-equivariant (`steer_world(R x + t) = R steer_world(x)`) and
        `(logits, value)` are strictly SE(3)-invariant when `ego_frame` co-rotates.
        """
        h = self.node_in(scalars)
        x = coords
        for layer in self.layers:
            h, x = layer(h, x)
        steer_world = x[:, 0] - coords[:, 0]  # [B, 3], SO(3)-equivariant 3D vector
        # Project equivariant steering vector onto co-rotating ego tangent basis -> invariant scalars!
        steer_local = torch.einsum("bij,bi->bj", ego_frame, steer_world)  # [B, 3]
        pooled = torch.cat((h[:, 0], h.mean(dim=1), steer_local), dim=-1)
        z = self.head(pooled)
        return self.actor(z), self.critic(z).squeeze(-1), steer_world

    def forward(self, obs: torch.Tensor, rays: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        coords, scalars, ego_frame = extract_entity_graph(obs, rays)
        logits, value, _ = self.forward_graph(coords, scalars, ego_frame)
        return logits, value
