"""Opt-in Torch CUDA triangle rasterization with bounded pairwise work buffers.

Scene extraction, lighting, camera setup and near clipping remain on the host.
This is a reference GPU backend, not an assertion of faster batched rendering.
"""

import math

import numpy as np
import torch

from .pixels import PixelRenderer, SKY


class TorchRasterizer:
    def __init__(self, device="cuda", max_pairs=1 << 20, triangle_chunk=128):
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Use CPU for reference tests or CUDA for GPU rendering")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA rasterization needs a CUDA-capable PyTorch installation"
            )
        if max_pairs < 1 or triangle_chunk < 1:
            raise ValueError("Raster work budgets must be positive")
        self.max_pairs, self.triangle_chunk = int(max_pairs), int(triangle_chunk)

    @torch.no_grad()
    def render(self, triangles, colors, width, height, focal, far):
        triangles, colors = np.asarray(triangles), np.asarray(colors)
        if (
            triangles.ndim != 3
            or triangles.shape[1:] != (3, 3)
            or colors.shape != (len(triangles), 3)
            or not np.isfinite(triangles).all()
            or not np.isfinite(colors).all()
        ):
            raise ValueError(
                "Expected finite (triangles,3,3) positions and (triangles,3) colors"
            )
        if (
            width < 1
            or height < 1
            or width * height > self.max_pairs
            or not math.isfinite(focal)
            or focal <= 0
            or not math.isfinite(far)
            or far <= 0
        ):
            raise ValueError("Invalid raster dimensions, camera or work budget")
        # Keep input order so exactly equal depths select the first triangle,
        # including across chunks. Clip only the triangles crossing the near plane.
        visible = triangles[:, :, 2] > 0.15
        parts, shades = [], []
        for tri, color, mask in zip(triangles, colors, visible):
            if not mask.any():
                continue
            clipped = [tri] if mask.all() else PixelRenderer._clip_near(tri, 0.15)
            parts.extend(clipped)
            shades.extend([color] * len(clipped))
        sky = torch.as_tensor(SKY, dtype=torch.float32, device=self.device)
        image = sky.expand(height * width, 3).clone()
        if not parts:
            return (
                (image.reshape(height, width, 3) * 255)
                .clamp(0, 255)
                .to(torch.uint8)
                .cpu()
                .numpy()
            )
        triangles = torch.as_tensor(
            np.asarray(parts), dtype=torch.float32, device=self.device
        )
        colors = torch.as_tensor(
            np.asarray(shades), dtype=torch.float32, device=self.device
        )
        py, px = torch.meshgrid(
            torch.arange(height, device=self.device),
            torch.arange(width, device=self.device),
            indexing="ij",
        )
        px, py = px.flatten() + 0.5, py.flatten() + 0.5
        buffer = torch.full((width * height,), float("inf"), device=self.device)
        chunk = min(self.triangle_chunk, max(1, self.max_pairs // (width * height)))
        for start in range(0, len(triangles), chunk):
            tri = triangles[start : start + chunk]
            z = tri[:, :, 2]
            sx = tri[:, :, 0] / z * focal * (height / 2) + width / 2
            sy = height / 2 - tri[:, :, 1] / z * focal * (height / 2)
            denom = (sy[:, 1] - sy[:, 2]) * (sx[:, 0] - sx[:, 2]) + (
                sx[:, 2] - sx[:, 1]
            ) * (sy[:, 0] - sy[:, 2])
            nondegenerate = denom.abs() >= 1e-9
            denom = torch.where(nondegenerate, denom, torch.ones_like(denom))[:, None]
            w0 = (
                (sy[:, 1] - sy[:, 2])[:, None] * (px - sx[:, 2, None])
                + (sx[:, 2] - sx[:, 1])[:, None] * (py - sy[:, 2, None])
            ) / denom
            w1 = (
                (sy[:, 2] - sy[:, 0])[:, None] * (px - sx[:, 2, None])
                + (sx[:, 0] - sx[:, 2])[:, None] * (py - sy[:, 2, None])
            ) / denom
            w2 = 1 - w0 - w1
            depth = (
                w0 / z[:, 0, None] + w1 / z[:, 1, None] + w2 / z[:, 2, None]
            ).reciprocal()
            valid = (
                (w0 >= 0)
                & (w1 >= 0)
                & (w2 >= 0)
                & nondegenerate[:, None]
                & torch.isfinite(depth)
                & (depth > 0)
            )
            depth = torch.where(valid, depth, float("inf"))
            nearest, index = depth.min(dim=0)
            update = nearest < buffer
            # Avoid inf*0 in background pixels before the masked selection.
            fog = torch.where(update, nearest / far, 0).clamp(0, 1)[:, None]
            blended = colors[start + index] * (1 - fog) + sky * fog
            image = torch.where(update[:, None], blended, image)
            buffer = torch.minimum(buffer, nearest)
        return (
            (image.reshape(height, width, 3) * 255)
            .clamp(0, 255)
            .to(torch.uint8)
            .cpu()
            .numpy()
        )
