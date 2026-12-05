"""Fast native-scene-to-CUDA triangle rasterizer (`mrl_scene` + PyTorch CUDA).

Replaces the per-frame JSON snapshot + Python scene construction + dense `(B, T, H*W)`
sweep in `PixelRenderer(backend="cuda")` with:
1. Parallel native scene extraction via `mrl_scene` (frustum-culled, near-clipped,
   lit camera-space triangles straight into reusable contiguous buffers).
2. Size-binned bounding-box triangle rasterization on CUDA using a single 64-bit
   packed `(depth_bits << 32) | tri_idx` `scatter_reduce_("amin")` per bin.

The image matches `BatchEnv.render` (CPU `src/raster.rs`) up to floating-point edge
ties (< 1% pixels differ by > 2/255 across scenes).
"""

from __future__ import annotations

import ctypes as ct
import math

import numpy as np


SKY_RGB = (0.42, 0.60, 0.86)
SKY_U8 = (107, 153, 219)
# Positive IEEE-754 f32 +inf (0x7F800000) << 32: fits in signed int64 and exceeds all finite depths > 0.
SENTINEL_KEY = 0x7F800000 << 32


class GpuRasterizer:
    """Size-binned CUDA depth-buffer rasterizer for near-clipped camera-space triangles."""

    def __init__(self, device=None):
        import torch

        if device is None:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is required for GpuRasterizer")
            device = torch.device("cuda")
        self.device = torch.device(device)
        self._sky = torch.tensor(SKY_RGB, dtype=torch.float32, device=self.device)
        self._sky_u8 = torch.tensor(SKY_U8, dtype=torch.uint8, device=self.device)
        self._luma = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32, device=self.device)
        self._grid_cache = {}
        self._bin_offsets = {}

    def _offsets(self, side: int):
        cached = self._bin_offsets.get(side)
        if cached is None:
            import torch

            rng = torch.arange(side, dtype=torch.int64, device=self.device)
            dy, dx = torch.meshgrid(rng, rng, indexing="ij")
            cached = (dx.reshape(-1), dy.reshape(-1))
            self._bin_offsets[side] = cached
        return cached

    def _rasterize_bin(
        self,
        env_id,
        tri_id,
        sx,
        sy,
        inv_z,
        denom,
        x0,
        y0,
        x1,
        y1,
        side: int,
        width: int,
        height: int,
        key_buf,
    ):
        """Rasterize a subset of triangles whose bbox fits in `side x side` pixels."""
        import torch

        if env_id.numel() == 0:
            return
        dx, dy = self._offsets(side)  # (S*S,)
        # Expand (M, 1) + (1, S*S) -> (M, S*S) without host-device syncs
        raw_px = x0.unsqueeze(1) + dx.unsqueeze(0)
        raw_py = y0.unsqueeze(1) + dy.unsqueeze(0)
        in_box = (raw_px <= x1.unsqueeze(1)) & (raw_py <= y1.unsqueeze(1))
        px = raw_px.clamp(max=width - 1)
        py = raw_py.clamp(max=height - 1)

        fx = px.float() + 0.5
        fy = py.float() + 0.5
        x0_s, x1_s, x2_s = sx[:, 0:1], sx[:, 1:2], sx[:, 2:3]
        y0_s, y1_s, y2_s = sy[:, 0:1], sy[:, 1:2], sy[:, 2:3]
        inv_d = (1.0 / denom).unsqueeze(1)

        w0 = ((y1_s - y2_s) * (fx - x2_s) + (x2_s - x1_s) * (fy - y2_s)) * inv_d
        w1 = ((y2_s - y0_s) * (fx - x2_s) + (x0_s - x2_s) * (fy - y2_s)) * inv_d
        w2 = 1.0 - w0 - w1
        inside = in_box & (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)

        iz = w0 * inv_z[:, 0:1] + w1 * inv_z[:, 1:2] + w2 * inv_z[:, 2:3]
        depth = 1.0 / iz
        valid = inside & torch.isfinite(depth) & (depth > 0.0)

        # Compact only active fragments before scatter_reduce_ to avoid atomic contention on key_buf
        if not valid.any():
            return
        flat_pix = (env_id.unsqueeze(1) * (height * width) + py * width + px)[valid]
        depth_bits = depth[valid].view(torch.int32).to(torch.int64)
        tri_v = tri_id.unsqueeze(1).expand_as(valid)[valid]
        key_buf.scatter_reduce_(0, flat_pix, (depth_bits << 32) | tri_v, reduce="amin", include_self=True)

    def _rasterize_large(
        self,
        env_id,
        tri_id,
        sx,
        sy,
        inv_z,
        denom,
        x0,
        y0,
        x1,
        y1,
        width: int,
        height: int,
        key_buf,
    ):
        """Rasterize large triangles (> 32 px wide/tall) using full-frame tiled chunks."""
        import torch

        count = int(env_id.numel())
        if count == 0:
            return
        cache_key = (height, width)
        grid = self._grid_cache.get(cache_key)
        if grid is None:
            gy = torch.arange(height, dtype=torch.float32, device=self.device) + 0.5
            gx = torch.arange(width, dtype=torch.float32, device=self.device) + 0.5
            py, px = torch.meshgrid(gy, gx, indexing="ij")
            pix_idx = torch.arange(height * width, dtype=torch.int64, device=self.device)
            grid = (px.reshape(1, -1), py.reshape(1, -1), pix_idx)
            self._grid_cache[cache_key] = grid
        fx, fy, pix_idx = grid
        hw = height * width
        # Chunk large triangles to bound peak VRAM (~16M elements per chunk)
        chunk = max(1, (16 * 1024 * 1024) // max(hw, 1))
        for start in range(0, count, chunk):
            end = min(start + chunk, count)
            sx_c, sy_c = sx[start:end], sy[start:end]
            inv_z_c = inv_z[start:end]
            inv_d = (1.0 / denom[start:end]).unsqueeze(1)
            env_c = env_id[start:end]
            tri_c = tri_id[start:end]

            x0_s, x1_s, x2_s = sx_c[:, 0:1], sx_c[:, 1:2], sx_c[:, 2:3]
            y0_s, y1_s, y2_s = sy_c[:, 0:1], sy_c[:, 1:2], sy_c[:, 2:3]
            w0 = ((y1_s - y2_s) * (fx - x2_s) + (x2_s - x1_s) * (fy - y2_s)) * inv_d
            w1 = ((y2_s - y0_s) * (fx - x2_s) + (x0_s - x2_s) * (fy - y2_s)) * inv_d
            w2 = 1.0 - w0 - w1
            inside = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)
            iz = w0 * inv_z_c[:, 0:1] + w1 * inv_z_c[:, 1:2] + w2 * inv_z_c[:, 2:3]
            depth = 1.0 / iz
            valid = inside & torch.isfinite(depth) & (depth > 0.0)
            rows, cols = torch.nonzero(valid, as_tuple=True)
            if rows.numel() == 0:
                continue
            flat_pix = env_c[rows] * hw + pix_idx[cols]
            depth_bits = depth[rows, cols].view(torch.int32).to(torch.int64)
            packed = (depth_bits << 32) | tri_c[rows]
            key_buf.scatter_reduce_(0, flat_pix, packed, reduce="amin", include_self=True)

    def render_scene_tensors(
        self,
        counts,
        triangles,
        colors,
        width: int,
        height: int,
        focal: float,
        far: float,
        channels: int = 3,
    ):
        """Rasterize padded `(N, C_cap, 3, 3)` camera-space triangles on CUDA.

        Returns uint8 tensor `(N, channels, height, width)` on `self.device`.
        """
        import torch

        n = int(counts.shape[0])
        hw = height * width
        if triangles.shape[1] == 0:
            return self._sky_frame(n, channels, height, width)

        cap = int(triangles.shape[1])
        # Build flat list of active triangles across the batch: (M, 3, 3) & (M, 3)
        slot = torch.arange(cap, dtype=torch.int64, device=self.device).unsqueeze(0)
        active = slot < counts.unsqueeze(1)
        if not active.any():
            return self._sky_frame(n, channels, height, width)

        env_id, local_id = torch.nonzero(active, as_tuple=True)
        tris = triangles[env_id, local_id]  # (M, 3, 3)
        cols = colors[env_id, local_id]  # (M, 3)
        m = int(tris.shape[0])
        tri_id = torch.arange(m, dtype=torch.int64, device=self.device)

        z = tris[:, :, 2]
        inv_z = 1.0 / z
        scale = focal * (height * 0.5)
        sx = (tris[:, :, 0] * inv_z) * scale + (width * 0.5)
        sy = (height * 0.5) - (tris[:, :, 1] * inv_z) * scale

        denom = (sy[:, 1] - sy[:, 2]) * (sx[:, 0] - sx[:, 2]) + (sx[:, 2] - sx[:, 1]) * (
            sy[:, 0] - sy[:, 2]
        )
        x0 = torch.floor(sx.min(dim=1).values).clamp(min=0.0).to(torch.int64)
        x1 = torch.ceil(sx.max(dim=1).values).clamp(max=float(width - 1)).to(torch.int64)
        y0 = torch.floor(sy.min(dim=1).values).clamp(min=0.0).to(torch.int64)
        y1 = torch.ceil(sy.max(dim=1).values).clamp(max=float(height - 1)).to(torch.int64)

        keep = (denom.abs() >= 1e-9) & (x0 <= x1) & (y0 <= y1)
        if not keep.any():
            return self._sky_frame(n, channels, height, width)

        env_id = env_id[keep]
        tri_id = tri_id[keep]
        sx = sx[keep]
        sy = sy[keep]
        inv_z = inv_z[keep]
        denom = denom[keep]
        x0, x1, y0, y1 = x0[keep], x1[keep], y0[keep], y1[keep]

        bw = x1 - x0 + 1
        bh = y1 - y0 + 1
        span = torch.maximum(bw, bh)

        key_buf = torch.full((n * hw,), SENTINEL_KEY, dtype=torch.int64, device=self.device)

        # Size-binned rasterization: avoids dense (M, H*W) work for small triangles
        prev = 0
        for limit in (4, 12, 24, 36):
            mask = (span > prev) & (span <= limit)
            if mask.any():
                self._rasterize_bin(
                    env_id[mask],
                    tri_id[mask],
                    sx[mask],
                    sy[mask],
                    inv_z[mask],
                    denom[mask],
                    x0[mask],
                    y0[mask],
                    x1[mask],
                    y1[mask],
                    limit,
                    width,
                    height,
                    key_buf,
                )
            prev = limit

        large = span > prev
        if large.any():
            self._rasterize_large(
                env_id[large],
                tri_id[large],
                sx[large],
                sy[large],
                inv_z[large],
                denom[large],
                x0[large],
                y0[large],
                x1[large],
                y1[large],
                width,
                height,
                key_buf,
            )

        hit = key_buf < SENTINEL_KEY
        hit_tri = torch.where(hit, key_buf & 0xFFFFFFFF, 0)
        hit_depth = (key_buf >> 32).to(torch.int32).view(torch.float32)
        fog = (hit_depth / far).clamp(0.0, 1.0).unsqueeze(1)
        lit = cols[hit_tri] * (1.0 - fog) + self._sky.unsqueeze(0) * fog
        rgb_lit = (lit * 255.0).clamp(0.0, 255.0).to(torch.uint8)
        rgb = torch.where(hit.unsqueeze(1), rgb_lit, self._sky_u8.unsqueeze(0))

        rgb = rgb.view(n, height, width, 3)
        if channels == 1:
            gray = (rgb.float() * self._luma).sum(dim=-1, keepdim=True).round().clamp(0.0, 255.0).to(torch.uint8)
            return gray.permute(0, 3, 1, 2).contiguous()
        return rgb.permute(0, 3, 1, 2).contiguous()

    def _sky_frame(self, n: int, channels: int, height: int, width: int):
        import torch

        if channels == 1:
            val = int(round(0.299 * SKY_U8[0] + 0.587 * SKY_U8[1] + 0.114 * SKY_U8[2]))
            return torch.full((n, 1, height, width), val, dtype=torch.uint8, device=self.device)
        return self._sky_u8.view(1, 3, 1, 1).expand(n, 3, height, width).contiguous()


class GpuBatchRenderer:
    """Native `mrl_scene` export + CUDA `GpuRasterizer` for a `BatchEnv`."""

    def __init__(
        self,
        env,
        size: int | tuple[int, int] = 64,
        channels: int = 1,
        device=None,
        *,
        fov: float = 75.0,
        distance: float = 5.0,
        lift: float = 2.2,
        far: float = 60.0,
        initial_capacity: int = 512,
    ):
        if not hasattr(env._lib, "mrl_scene"):
            raise RuntimeError("Rebuild the native library: mrl_scene is missing")
        if channels not in (1, 3):
            raise ValueError("channels must be 1 (grayscale) or 3 (RGB)")
        if isinstance(size, int):
            self.height = self.width = int(size)
        else:
            self.height, self.width = int(size[0]), int(size[1])
        self.env = env
        self.channels = int(channels)
        self.fov = float(fov)
        self.distance = float(distance)
        self.lift = float(lift)
        self.far = float(far)
        self.focal = 1.0 / math.tan(math.radians(self.fov) * 0.5)
        self.rasterizer = GpuRasterizer(device=device)
        self.capacity = 0
        self._counts_host = None
        self._tris_host = None
        self._cols_host = None
        self._allocate(max(64, int(initial_capacity)))

    def _allocate(self, capacity: int):
        import torch

        self.capacity = int(capacity)
        pin = self.rasterizer.device.type == "cuda"
        self._counts_host = torch.empty((self.env.num_envs,), dtype=torch.int32, pin_memory=pin)
        self._tris_host = torch.empty((self.env.num_envs, self.capacity, 3, 3), dtype=torch.float32, pin_memory=pin)
        self._cols_host = torch.empty((self.env.num_envs, self.capacity, 3), dtype=torch.float32, pin_memory=pin)

    def extract_scene(self):
        """Call native `mrl_scene`, auto-growing buffers if any env exceeds capacity."""
        self.env._ensure_open()
        counts_np = self._counts_host.numpy().view(np.uint32)
        while True:
            rc = self.env._lib.mrl_scene(
                self.env._handle,
                self.width,
                self.height,
                self.fov,
                self.distance,
                self.lift,
                self.far,
                self.capacity,
                counts_np,
                ct.c_void_p(self._tris_host.data_ptr()),
                ct.c_void_p(self._cols_host.data_ptr()),
            )
            if rc == 0:
                return int(counts_np.max()) if counts_np.size else 0
            if rc == 2:
                needed = int(counts_np.max())
                self._allocate(max(needed + 64, int(needed * 1.25)))
                counts_np = self._counts_host.numpy().view(np.uint32)
                continue
            raise RuntimeError(self.env._error())

    def render(self):
        """Return uint8 frames `(num_envs, channels, height, width)` on CUDA."""
        max_count = self.extract_scene()
        device = self.rasterizer.device
        non_blocking = device.type == "cuda"
        counts_gpu = self._counts_host.to(device, non_blocking=non_blocking).to(dtype=__import__("torch").int64)
        if max_count == 0:
            return self.rasterizer._sky_frame(self.env.num_envs, self.channels, self.height, self.width)
        # Transfer only the active slice [:, :max_count] to minimize PCIe traffic
        tris_gpu = self._tris_host[:, :max_count].contiguous().to(device, non_blocking=non_blocking)
        cols_gpu = self._cols_host[:, :max_count].contiguous().to(device, non_blocking=non_blocking)
        return self.rasterizer.render_scene_tensors(
            counts_gpu,
            tris_gpu,
            cols_gpu,
            self.width,
            self.height,
            self.focal,
            self.far,
            channels=self.channels,
        )
