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

    @torch.no_grad()
    def render_batch(self, scenes, colors, width, height, focal, far, *, return_tensor=False):
        """Rasterize ragged camera-space scenes together, keeping per-frame order.

        The triangle/pixel work budget includes the camera dimension. Host near
        clipping and scene preparation remain necessary. ``return_tensor`` keeps
        uint8 NHWC output on this rasterizer's device, avoiding CPU readback.
        """
        if (width < 1 or height < 1 or width * height > self.max_pairs
            or not math.isfinite(focal) or focal <= 0
            or not math.isfinite(far) or far <= 0):
            raise ValueError("Invalid raster dimensions, camera or work budget")
        scenes, colors = list(scenes), list(colors)
        if len(scenes) != len(colors):
            raise ValueError("Each scene needs its own triangle colors")
        prepared = []
        for scene, shades in zip(scenes, colors):
            scene, shades = np.asarray(scene), np.asarray(shades)
            if (scene.ndim != 3 or scene.shape[1:] != (3, 3)
                or shades.shape != (len(scene), 3)
                or not np.isfinite(scene).all() or not np.isfinite(shades).all()):
                raise ValueError("Expected finite (triangles,3,3) positions and (triangles,3) colors")
            parts, clipped_colors = [], []
            for triangle, color in zip(scene, shades):
                visible = triangle[:, 2] > 0.15
                clipped = [triangle] if visible.all() else PixelRenderer._clip_near(triangle, 0.15)
                parts.extend(clipped)
                clipped_colors.extend([color] * len(clipped))
            prepared.append((parts, clipped_colors))
        pixels = width * height
        frame_chunk = max(1, self.max_pairs // pixels)
        output = []
        sky = torch.as_tensor(SKY, dtype=torch.float32, device=self.device)
        py, px = torch.meshgrid(torch.arange(height, device=self.device), torch.arange(width, device=self.device), indexing="ij")
        px, py = px.flatten() + 0.5, py.flatten() + 0.5
        for first in range(0, len(prepared), frame_chunk):
            group = prepared[first:first + frame_chunk]
            count, longest = len(group), max(len(parts) for parts, _ in group)
            image = sky.expand(count, pixels, 3).clone()
            if longest:
                # Degenerate padding at positive depth never wins a pixel.
                geometry = np.zeros((count, longest, 3, 3), dtype=np.float32)
                geometry[:, :, :, 2] = 1
                shades = np.zeros((count, longest, 3), dtype=np.float32)
                for index, (parts, values) in enumerate(group):
                    if parts:
                        geometry[index, :len(parts)] = parts
                        shades[index, :len(parts)] = values
                geometry = torch.as_tensor(geometry, device=self.device)
                shades = torch.as_tensor(shades, device=self.device)
                depth_buffer = torch.full((count, pixels), float("inf"), device=self.device)
                chunk = min(self.triangle_chunk, max(1, self.max_pairs // (count * pixels)))
                for start in range(0, longest, chunk):
                    triangles = geometry[:, start:start + chunk]
                    z = triangles[:, :, :, 2]
                    sx = triangles[:, :, :, 0] / z * focal * (height / 2) + width / 2
                    sy = height / 2 - triangles[:, :, :, 1] / z * focal * (height / 2)
                    denominator = (sy[:, :, 1] - sy[:, :, 2]) * (sx[:, :, 0] - sx[:, :, 2]) + (sx[:, :, 2] - sx[:, :, 1]) * (sy[:, :, 0] - sy[:, :, 2])
                    valid_area = denominator.abs() >= 1e-9
                    denominator = torch.where(valid_area, denominator, torch.ones_like(denominator))[:, :, None]
                    w0 = ((sy[:, :, 1] - sy[:, :, 2])[:, :, None] * (px - sx[:, :, 2, None]) + (sx[:, :, 2] - sx[:, :, 1])[:, :, None] * (py - sy[:, :, 2, None])) / denominator
                    w1 = ((sy[:, :, 2] - sy[:, :, 0])[:, :, None] * (px - sx[:, :, 2, None]) + (sx[:, :, 0] - sx[:, :, 2])[:, :, None] * (py - sy[:, :, 2, None])) / denominator
                    w2 = 1 - w0 - w1
                    depth = (w0 / z[:, :, 0, None] + w1 / z[:, :, 1, None] + w2 / z[:, :, 2, None]).reciprocal()
                    valid = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & valid_area[:, :, None] & torch.isfinite(depth) & (depth > 0)
                    depth = torch.where(valid, depth, float("inf"))
                    nearest, index = depth.min(dim=1)
                    update = nearest < depth_buffer
                    fog = torch.where(update, nearest / far, 0).clamp(0, 1)[:, :, None]
                    selected = shades[torch.arange(count, device=self.device)[:, None], start + index]
                    image = torch.where(update[:, :, None], selected * (1 - fog) + sky * fog, image)
                    depth_buffer = torch.minimum(depth_buffer, nearest)
            output.append((image.reshape(count, height, width, 3) * 255).clamp(0, 255).to(torch.uint8))
        result = torch.cat(output) if output else torch.empty((0, height, width, 3), dtype=torch.uint8, device=self.device)
        return result if return_tensor else result.cpu().numpy()
