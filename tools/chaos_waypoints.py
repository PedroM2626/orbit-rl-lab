"""The next spot to walk to on the way to a far target, over the floor that is still there.

Nodes are the centres of the collapsing tiles and points on the floor that stays, linked
when a jump could span them. For each environment a shortest-path field to its target is
solved on the GPU, leaving out tiles it has already stepped on. This reads only the game's
state (the same floor maps the policy sees); no route is given.
"""

import numpy as np
import torch

REACH = 12.0  # meters a running long jump can span


def walking(distance):
    """Meters, with the part beyond 5 m counted four times: it needs a jump."""
    return distance + 3.0 * (distance - 5.0).clamp(min=0.0)


class Waypoints:
    def __init__(self, tracker, coins):
        device = tracker.device
        g = tracker.g
        xs = np.linspace(tracker.xmin, tracker.xmax, g)
        zs = np.linspace(tracker.zmin, tracker.zmax, g)
        floor = (tracker.perm_safe_static > 0) & ~(tracker.lethal_static > 0)
        spots: dict = {}
        for gz, gx in np.argwhere(floor):
            x, z = xs[gx], zs[gz]
            cell = (int(x // 3.0), int(z // 3.0))
            middle = ((cell[0] + 0.5) * 3.0, (cell[1] + 0.5) * 3.0)
            offset = (x - middle[0]) ** 2 + (z - middle[1]) ** 2
            if cell not in spots or offset < spots[cell][0]:
                spots[cell] = (offset, x, z)
        flat = np.array([(x, z) for _, x, z in spots.values()] + list(tracker.col_tile_centers), np.float32)
        tile = np.array([-1] * len(spots) + list(range(len(tracker.col_tile_centers))))
        # Height of a spot: that of the coin nearest to it.
        near = np.linalg.norm(flat[:, None] - coins[None][:, :, [0, 2]], axis=2).argmin(1)
        points = np.stack([flat[:, 0], coins[near, 1], flat[:, 1]], 1).astype(np.float32)
        self.points = torch.as_tensor(points, device=device)
        self.tile = torch.as_tensor(tile, dtype=torch.long, device=device)
        span = torch.cdist(self.points[:, [0, 2]], self.points[:, [0, 2]])
        self.links = walking(span).masked_fill(span > REACH, float("inf"))

    def open_nodes(self, triggered):
        """Which nodes still hold, for the tracker rows `triggered` (m, tiles)."""
        permanent = self.tile < 0
        return permanent[None] | (triggered[:, self.tile.clamp(min=0)] < 0)

    def field(self, targets, open_nodes, rounds: int = 40):
        """Walking cost from every node to each environment's target (m, 3)."""
        span = torch.cdist(targets[:, [0, 2]], self.points[:, [0, 2]])
        cost = walking(span).masked_fill((span > REACH) | ~open_nodes, float("inf"))
        for start in range(0, len(targets), 256):
            part = cost[start : start + 256]
            usable = open_nodes[start : start + 256]
            for round_number in range(rounds):
                through = (self.links[None] + part[:, None, :]).amin(2).masked_fill(~usable, float("inf"))
                better = torch.minimum(part, through)
                if round_number % 5 == 4 and torch.equal(better, part):
                    break
                part = better
            cost[start : start + 256] = part
        return cost

    def next(self, positions, targets, cost, direct: float = 9.0):
        """For each environment the spot to walk to now, and whether it is a stop short of
        the target (no, when the target is near or no way over the floor is known)."""
        span = torch.cdist(positions[:, [0, 2]], self.points[:, [0, 2]])
        score = (walking(span) + cost).masked_fill((span < 3.5) | (span > 10.0), float("inf"))
        best, which = score.min(1)
        far = (targets - positions)[:, [0, 2]].norm(dim=1) > direct
        stop = far & torch.isfinite(best)
        return torch.where(stop[:, None], self.points[which], targets), stop
